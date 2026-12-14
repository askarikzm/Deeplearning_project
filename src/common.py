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

import torchvision
CNNS={"resnet18":512,"efficientnet_b0":1280,"mobilenet_v3_large":960}
TXTS={"distilbert":("distilbert-base-uncased",["q_lin","v_lin"],768),"minilm":("microsoft/MiniLM-L12-H384-uncased",["query","value"],384),"tinybert":("huawei-noah/TinyBERT_General_4L_312D",["query","value"],312)}
def _first_conv_to_1ch(conv):
    new=nn.Conv2d(1,conv.out_channels,conv.kernel_size,conv.stride,conv.padding,bias=conv.bias is not None); new.weight.data=conv.weight.data.sum(1,keepdim=True)
    if conv.bias is not None: new.bias.data=conv.bias.data
    return new
def make_cnn(name):  # returns trunk -> (B,C,7,7) for 224x224 input, ImageNet-pretrained, 1-channel input
    tv=torchvision.models
    if name=="resnet18":
        r=tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1); r.conv1=_first_conv_to_1ch(r.conv1)
        return nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool,r.layer1,r.layer2,r.layer3,r.layer4)
    if name=="efficientnet_b0":
        f=tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1).features; f[0][0]=_first_conv_to_1ch(f[0][0]); return f
    if name=="mobilenet_v3_large":
        f=tv.mobilenet_v3_large(weights=tv.MobileNet_V3_Large_Weights.IMAGENET1K_V1).features; f[0][0]=_first_conv_to_1ch(f[0][0]); return f
    raise ValueError(name)
def make_txt(name,r=16):
    from transformers import AutoModel
    from peft import LoraConfig,get_peft_model
    hf,tg,_=TXTS[name]; bm=AutoModel.from_pretrained(hf)
    return get_peft_model(bm,LoraConfig(r=r,lora_alpha=32,lora_dropout=0.1,target_modules=tg))
def tok_name(txt): return TXTS[txt][0]
class Net(nn.Module):
    def __init__(s,mode,cnn="resnet18",txt="distilbert",nc=25):
        super().__init__(); s.mode=mode; d=0
        if mode in("img","concat"): s.cnn=nn.Sequential(make_cnn(cnn),nn.AdaptiveAvgPool2d(1),nn.Flatten()); d+=CNNS[cnn]
        if mode in("api","concat"): s.bert=make_txt(txt); d+=TXTS[txt][2]
        s.head=nn.Sequential(nn.Dropout(0.3),nn.Linear(d,256),nn.GELU(),nn.Dropout(0.3),nn.Linear(256,nc))
    def forward(s,b):
        f=[]
        if s.mode in("img","concat"): f.append(s.cnn(b["img"]))
        if s.mode in("api","concat"):
            h=s.bert(input_ids=b["ids"],attention_mask=b["mask"]).last_hidden_state; mk=b["mask"].unsqueeze(-1).to(h.dtype); f.append((h*mk).sum(1)/mk.sum(1))
        return s.head(torch.cat(f,1))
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
    def forward(s,a,i,pad):
        a2=s.na(a+s.a2i(a,i,i,need_weights=False)[0]); i2=s.ni(i+s.i2a(i,a,a,key_padding_mask=pad,need_weights=False)[0])
        return s.nfa(a2+s.fa(a2)), s.nfi(i2+s.fi(i2))
class FusionNet(nn.Module):
    def __init__(s,cnn="resnet18",txt="distilbert",nc=25,d=256,heads=4,layers=2):
        super().__init__(); s.cnn=make_cnn(cnn); s.bert=make_txt(txt)
        s.pi=nn.Linear(CNNS[cnn],d); s.pa=nn.Linear(TXTS[txt][2],d); s.pos=nn.Parameter(torch.zeros(1,49,d)); s.blocks=nn.ModuleList([CrossBlock(d,heads) for _ in range(layers)])
        s.head=nn.Sequential(nn.Dropout(0.3),nn.Linear(2*d,256),nn.GELU(),nn.Dropout(0.3),nn.Linear(256,nc))
    def forward(s,b):
        i=s.pi(s.cnn(b["img"]).flatten(2).transpose(1,2))+s.pos
        a=s.pa(s.bert(input_ids=b["ids"],attention_mask=b["mask"]).last_hidden_state); pad=(b["mask"]==0)
        for blk in s.blocks: a,i=blk(a,i,pad)
        mk=b["mask"].unsqueeze(-1).to(a.dtype); return s.head(torch.cat([(a*mk).sum(1)/mk.sum(1),i.mean(1)],1))
