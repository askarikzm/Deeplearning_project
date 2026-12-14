import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,"/root/fyp/src"); from common import *
from transformers import AutoTokenizer
ap=argparse.ArgumentParser(); ap.add_argument("--mode",required=True); ap.add_argument("--epochs",type=int,default=30); ap.add_argument("--bs",type=int,default=32)
ap.add_argument("--lr_head",type=float,default=1e-3); ap.add_argument("--lr_cnn",type=float,default=3e-4); ap.add_argument("--lr_lora",type=float,default=5e-4); ap.add_argument("--scale",type=float,default=1.0)
ap.add_argument("--cnn",default="resnet18"); ap.add_argument("--txt",default="distilbert"); ap.add_argument("--patience",type=int,default=8); ap.add_argument("--seed",type=int,default=0); ap.add_argument("--name",default=None)
ap.add_argument("--eval_test",action="store_true",help="load saved weights for --name and score test (no training)")
a=ap.parse_args(); name=a.name or a.mode
torch.manual_seed(a.seed); np.random.seed(a.seed)
m,imgs,apis=load_data(); tok=AutoTokenizer.from_pretrained(tok_name(a.txt))
ui=a.mode in("img","concat","fusion"); ua=a.mode in("api","concat","fusion")
idx={s:np.where(m["split_A"]==s)[0] for s in["train","val","test"]}
col=make_collate(tok)
def dl(s,train): return torch.utils.data.DataLoader(DS(idx[s],m,imgs,apis,train,ui,ua,seed=a.seed),batch_size=a.bs,shuffle=train,collate_fn=col,num_workers=4)
model=(FusionNet(a.cnn,a.txt) if a.mode=="fusion" else Net(a.mode,a.cnn,a.txt)).to(DEV)
cnn_ids={id(p) for p in model.cnn.parameters()} if ui else set(); bert_p=[p for p in model.bert.parameters() if p.requires_grad] if ua else []; bert_ids={id(p) for p in bert_p}
head_p=[p for p in model.parameters() if p.requires_grad and id(p) not in cnn_ids and id(p) not in bert_ids]
sc=a.scale; groups=[{"params":head_p,"lr":a.lr_head*sc}]
if ui: groups.append({"params":list(model.cnn.parameters()),"lr":a.lr_cnn*sc})
if ua: groups.append({"params":bert_p,"lr":a.lr_lora*sc})
cfg=vars(a)|{"n_train":len(idx["train"]),"n_val":len(idx["val"]),"n_test":len(idx["test"]),"maxlen":MAXLEN,"split":"split_A","trainable_params":sum(p.numel() for p in model.parameters() if p.requires_grad)}
def final_eval(best_ep,train_time,vram):
    dte,dva=dl("test",False),dl("val",False)
    lt,yt,jt=predict(model,dte); pt=lt.argmax(1).numpy(); lv,yv,jv=predict(model,dva); pv=lv.argmax(1).numpy(); nov=m["test_novel_api"].values[jt]
    res={"name":name,"mode":a.mode,"cnn":a.cnn,"txt":a.txt,"scale":a.scale,"best_epoch":best_ep,"val_macroF1":float(mf1(yv,pv)),"test_macroF1":float(mf1(yt,pt)),"test_macroF1_ci95":boot_ci(yt,pt),"test_acc":float(accuracy_score(yt,pt)),
     "test_novel_api_n":int(nov.sum()),"test_novel_api_macroF1":float(mf1(yt[nov],pt[nov])),"test_novel_api_acc":float(accuracy_score(yt[nov],pt[nov])),"train_time_s":train_time,"peak_vram_GB":vram,"trainable_params":cfg["trainable_params"],"seed":a.seed}
    np.savez(f"{ROOT}/results/{name}_testpreds.npz",test_logits=lt.numpy(),test_y=yt,test_j=jt)
    return res
if a.eval_test:
    prev=json.load(open(f"{ROOT}/results/{name}.json")); model.load_state_dict(torch.load(f"{ROOT}/weights/{name}.pt"))
    res=final_eval(prev["res"]["best_epoch"],prev["res"]["train_time_s"],prev["res"]["peak_vram_GB"]); prev["test_res"]=res
    json.dump(prev,open(f"{ROOT}/results/{name}.json","w"),indent=1); print("TEST_RESULT",json.dumps(res)); sys.exit()
dtr,dva=dl("train",True),dl("val",False)
opt=torch.optim.AdamW(groups,weight_decay=1e-2); sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[g["lr"] for g in groups],total_steps=a.epochs*len(dtr),pct_start=0.15)
ytr=m["y"].values[idx["train"]]; cnt=np.bincount(ytr,minlength=25); w=torch.tensor((cnt.sum()/(25*np.maximum(cnt,1)))**0.5,dtype=torch.float32,device=DEV)
log=open(f"{ROOT}/logs/{name}.log","w")
def P(*s):
    t=" ".join(str(x) for x in s); print(t,flush=True); log.write(t+"\n"); log.flush()
P("CONFIG",json.dumps(cfg)); torch.cuda.reset_peak_memory_stats(); t0=time.time(); best=-1;best_state=None;bad=0;best_ep=0
for ep in range(a.epochs):
    model.train(); tl=0;n=0
    for b in dtr:
        b=to_dev(b)
        with torch.autocast("cuda",dtype=torch.bfloat16): lg=model(b)
        loss=F.cross_entropy(lg.float(),b["y"],weight=w,label_smoothing=0.05)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step(); tl+=loss.item()*len(b["y"]); n+=len(b["y"])
    lv,yv,_=predict(model,dva); pv=lv.argmax(1).numpy(); f=mf1(yv,pv)
    P(f"ep{ep+1} loss {tl/n:.4f} val_macroF1 {f:.4f} val_acc {accuracy_score(yv,pv):.4f}")
    if f>best: best=f;best_ep=ep+1;bad=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    else:
        bad+=1
        if bad>=a.patience: P("early stop"); break
train_time=time.time()-t0; vram=torch.cuda.max_memory_allocated()/1e9
model.load_state_dict(best_state); lv,yv,_=predict(model,dva); pv=lv.argmax(1).numpy()
res={"name":name,"mode":a.mode,"cnn":a.cnn,"txt":a.txt,"scale":a.scale,"best_epoch":best_ep,"val_macroF1":float(mf1(yv,pv)),"val_acc":float(accuracy_score(yv,pv)),"train_time_s":train_time,"peak_vram_GB":vram,"trainable_params":cfg["trainable_params"],"seed":a.seed}
P("VAL_RESULT",json.dumps(res)); json.dump({"cfg":cfg,"res":res},open(f"{ROOT}/results/{name}.json","w"),indent=1); torch.save(model.state_dict(),f"{ROOT}/weights/{name}.pt")
