import json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score
ROOT="/root/fyp"; DEV="cuda"
MAXLEN=384
def load_data():
    m=pd.read_csv(f"{ROOT}/splits/meta.csv"); imgs=np.load(f"{ROOT}/images/bytes224.npy"); apis=json.load(open(f"{ROOT}/apis/apis.json"))
    return m,imgs,apis
def api_text(a, drop=0.0, rng=None):
    toks=[]
    for s in a:
        if drop and rng.rand()<drop: continue
        d,f=s.split("!",1); toks.append(d.replace(".dll","")+" "+f.lower())
    return " ".join(toks) if toks else "none"
class DS(torch.utils.data.Dataset):
    def __init__(s,idx,m,imgs,apis,train,use_img=True,use_api=True,no_imports=False,seed=0):
        s.idx=idx;s.m=m;s.imgs=imgs;s.apis=apis;s.train=train;s.ui=use_img;s.ua=use_api;s.ni=no_imports;s.rng=np.random.RandomState(seed)
        s.y=m["y"].values
    def __len__(s): return len(s.idx)
    def __getitem__(s,i):
        j=s.idx[i]; out={"y":int(s.y[j]),"j":int(j)}
        if s.ui:
            x=torch.from_numpy(s.imgs[j]).float()/255.
            if s.train:  # train-only augmentation: random shift (roll+pad-free), mild noise, random erasing
                dx,dy=s.rng.randint(-16,17,2); x=torch.roll(x,(int(dy),int(dx)),(0,1))
                if s.rng.rand()<.5: x=(x+0.02*torch.randn_like(x)).clamp(0,1)
                if s.rng.rand()<.5:
                    h,w=s.rng.randint(20,60,2); y0,x0=s.rng.randint(0,224-h),s.rng.randint(0,224-w); x[y0:y0+h,x0:x0+w]=0
            out["img"]=((x-0.5)/0.5)[None]
        if s.ua:
            a=[] if s.ni else s.apis[j]
            out["txt"]=api_text(a, drop=0.15 if s.train else 0.0, rng=s.rng)
        return out
def make_collate(tok):
    def c(b):
        o={"y":torch.tensor([x["y"] for x in b]),"j":torch.tensor([x["j"] for x in b])}
        if "img" in b[0]: o["img"]=torch.stack([x["img"] for x in b])
        if "txt" in b[0]:
            t=tok([x["txt"] for x in b],truncation=True,max_length=MAXLEN,padding=True,return_tensors="pt"); o["ids"]=t["input_ids"]; o["mask"]=t["attention_mask"]
        return o
    return c
def make_resnet():
    import torchvision
    r=torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    w=r.conv1.weight.data.sum(1,keepdim=True); r.conv1=nn.Conv2d(1,64,7,2,3,bias=False); r.conv1.weight.data=w  # 1-channel input
    r.fc=nn.Identity(); return r  # 512-d
def make_distilbert_lora(r=16):
    from transformers import AutoModel
    from peft import LoraConfig,get_peft_model
    bm=AutoModel.from_pretrained("distilbert-base-uncased")
    return get_peft_model(bm,LoraConfig(r=r,lora_alpha=32,lora_dropout=0.1,target_modules=["q_lin","v_lin"])) # 768-d hidden
class Net(nn.Module):
    def __init__(s,mode,nc=25):
        super().__init__(); s.mode=mode
        if mode in("img","concat"): s.cnn=make_resnet()
        if mode in("api","concat"): s.bert=make_distilbert_lora()
        d={"img":512,"api":768,"concat":1280}[mode]
        s.head=nn.Sequential(nn.Dropout(0.3),nn.Linear(d,256),nn.GELU(),nn.Dropout(0.3),nn.Linear(256,nc))
    def feats(s,b):
        f=[]
        if s.mode in("img","concat"): f.append(s.cnn(b["img"]))
        if s.mode in("api","concat"):
            h=s.bert(input_ids=b["ids"],attention_mask=b["mask"]).last_hidden_state; mk=b["mask"].unsqueeze(-1).to(h.dtype)
            f.append((h*mk).sum(1)/mk.sum(1))  # mean pool
        return torch.cat(f,1)
    def forward(s,b): return s.head(s.feats(b))
def to_dev(b): return {k:v.to(DEV) for k,v in b.items() if torch.is_tensor(v)}
@torch.no_grad()
def predict(model,dl):
    model.eval(); L=[];Y=[];J=[]
    for b in dl:
        b=to_dev(b)
        with torch.autocast("cuda",dtype=torch.bfloat16): lg=model(b)
        L.append(lg.float().cpu());Y.append(b["y"].cpu());J.append(b["j"].cpu())
    return torch.cat(L),torch.cat(Y).numpy(),torch.cat(J).numpy()
def mf1(y,p): return f1_score(y,p,average="macro",labels=list(range(25)),zero_division=0)
def boot_ci(y,p,n=1000,seed=0):
    r=np.random.RandomState(seed); v=[mf1(y[i],p[i]) for i in (r.randint(0,len(y),len(y)) for _ in range(n))]; return float(np.percentile(v,2.5)),float(np.percentile(v,97.5))

class CrossBlock(nn.Module):
    def __init__(s,d,h,p=0.1):
        super().__init__()
        s.a2i=nn.MultiheadAttention(d,h,dropout=p,batch_first=True); s.i2a=nn.MultiheadAttention(d,h,dropout=p,batch_first=True)
        s.na=nn.LayerNorm(d); s.ni=nn.LayerNorm(d); s.fa=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(p),nn.Linear(2*d,d)); s.fi=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(p),nn.Linear(2*d,d))
        s.nfa=nn.LayerNorm(d); s.nfi=nn.LayerNorm(d)
    def forward(s,a,i,pad):  # a: API tokens (B,La,d), i: image tokens (B,49,d), pad: True where API token is padding
        a2=s.na(a+s.a2i(a,i,i,need_weights=False)[0])               # API queries attend to image patches
        i2=s.ni(i+s.i2a(i,a,a,key_padding_mask=pad,need_weights=False)[0])  # image patches attend to API tokens (uses pre-update a)
        return s.nfa(a2+s.fa(a2)), s.nfi(i2+s.fi(i2))
class FusionNet(nn.Module):
    def __init__(s,nc=25,d=256,heads=4,layers=2):
        super().__init__(); r=make_resnet()
        s.cnn=nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool,r.layer1,r.layer2,r.layer3,r.layer4); s.bert=make_distilbert_lora()
        s.pi=nn.Linear(512,d); s.pa=nn.Linear(768,d); s.pos=nn.Parameter(torch.zeros(1,49,d)); s.blocks=nn.ModuleList([CrossBlock(d,heads) for _ in range(layers)])
        s.head=nn.Sequential(nn.Dropout(0.3),nn.Linear(2*d,256),nn.GELU(),nn.Dropout(0.3),nn.Linear(256,nc))
    def forward(s,b):
        i=s.cnn(b["img"]).flatten(2).transpose(1,2); i=s.pi(i)+s.pos
        a=s.pa(s.bert(input_ids=b["ids"],attention_mask=b["mask"]).last_hidden_state); pad=(b["mask"]==0)
        for blk in s.blocks: a,i=blk(a,i,pad)
        mk=b["mask"].unsqueeze(-1).to(a.dtype); pa=(a*mk).sum(1)/mk.sum(1)
        return s.head(torch.cat([pa,i.mean(1)],1))
