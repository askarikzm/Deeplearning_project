"""Phase 5 light tests on the 12 SELECTED models (weights fixed; nothing is retrained or tuned):
 (a) robustness: test with 100% / 50% of imports removed (image unchanged), (b) inference VRAM + speed."""
import sys, json, time, numpy as np, torch
sys.path.insert(0,"/root/fyp/src"); from common import *
from transformers import AutoTokenizer
m,imgs,apis=load_data(); sel=json.load(open(f"{ROOT}/configs/selected_models.json"))
idx=np.where(m["split_A"]=="test")[0]; rng=np.random.RandomState(0)
def thin(a,keep): 
    if keep>=1: return a
    return [s for s in a if rng.rand()<keep]
variants={"full":apis,"half_imports":[thin(a,0.5) for a in apis],"no_imports":[[] for _ in apis]}
out={}
for key,name in sel.items():
    p,mode=key.split("_"); d=json.load(open(f"{ROOT}/results/{name}.json")); cfg=d["cfg"]; cnn,txt=cfg["cnn"],cfg["txt"]
    model=(FusionNet(cnn,txt) if mode=="fusion" else Net(mode,cnn,txt)).to(DEV); model.load_state_dict(torch.load(f"{ROOT}/weights/{name}.pt")); model.eval()
    tok=AutoTokenizer.from_pretrained(tok_name(txt)); col=make_collate(tok); ui=mode in("img","concat","fusion"); ua=mode in("api","concat","fusion")
    r={"model":mode,"pipeline":p,"name":name}
    for vn,va in variants.items():
        ds=DS(idx,m,imgs,va,False,ui,ua); dl=torch.utils.data.DataLoader(ds,batch_size=32,collate_fn=col)
        lg,y,_=predict(model,dl); pr=lg.argmax(1).numpy(); r[vn]={"macroF1":float(mf1(y,pr)),"acc":float(accuracy_score(y,pr))}
    # speed + inference VRAM on real test batches (model forward only; tokenisation done beforehand)
    ds=DS(idx,m,imgs,apis,False,ui,ua); col_b=col([ds[i] for i in range(32)]); b32=to_dev(col_b); b1=to_dev(col([ds[0]]))
    def run(b,n):
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
            for _ in range(5): model(b)
            torch.cuda.synchronize(); ts=[]
            for _ in range(n): t=time.perf_counter(); model(b); torch.cuda.synchronize(); ts.append(time.perf_counter()-t)
        return ts
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t1=run(b1,100); r["latency_bs1_ms_median"]=1000*float(np.median(t1)); r["latency_bs1_ms_p95"]=1000*float(np.percentile(t1,95))
    t32=run(b32,30); r["throughput_bs32_samples_per_s"]=32/float(np.median(t32)); r["inference_peak_VRAM_GB"]=torch.cuda.max_memory_allocated()/1e9
    r["params_total_M"]=sum(p_.numel() for p_ in model.parameters())/1e6; r["trainable_params_M"]=cfg["trainable_params"]/1e6
    r["train_peak_VRAM_GB"]=d["res"]["peak_vram_GB"]; r["train_time_s"]=d["res"]["train_time_s"]
    out[key]=r; print(key,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k in("latency_bs1_ms_median","throughput_bs32_samples_per_s","inference_peak_VRAM_GB")},"full",round(r["full"]["macroF1"],3),"half",round(r["half_imports"]["macroF1"],3),"none",round(r["no_imports"]["macroF1"],3),flush=True)
    del model; torch.cuda.empty_cache()
json.dump(out,open(f"{ROOT}/results/phase5_all.json","w"),indent=1)
for p in ["p1","p2","p3"]: json.dump({k:v for k,v in out.items() if k.startswith(p+"_")},open(f"{ROOT}/results/phase5_{p}.json","w"),indent=1)
print("GPU:",torch.cuda.get_device_name(0),"| seed 0 | bf16 autocast | inference timings are model forward only (no tokenisation / data loading)")
