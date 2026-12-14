import sys, json, numpy as np, torch
sys.path.insert(0,"/root/fyp/src"); from common import *
from transformers import AutoTokenizer
m,imgs,apis=load_data(); S=json.load(open("/root/fyp/configs/selected_models.json")); idx=np.where(m["split_A"]=="test")[0]
for key in ["p1_api","p2_fusion","p3_concat"]:
    p,mode=key.split("_"); cfg=json.load(open(f"/root/fyp/results/{S[key]}.json"))["cfg"]
    model=(FusionNet(cfg["cnn"],cfg["txt"]) if mode=="fusion" else Net(mode,cfg["cnn"],cfg["txt"])).to(DEV)
    r=model.load_state_dict(torch.load(f"/root/fyp/weights/final/{key}.pt"),strict=False); assert not r.unexpected_keys
    tok=AutoTokenizer.from_pretrained(tok_name(cfg["txt"])); ds=DS(idx,m,imgs,apis,False,mode!="api",mode!="img")
    lg,y,_=predict(model,torch.utils.data.DataLoader(ds,batch_size=32,collate_fn=make_collate(tok))); print(key,"slim-weights test macroF1",round(mf1(y,lg.argmax(1).numpy()),3),"expected",round(json.load(open(f"/root/fyp/results/{S[key]}.json"))["test_res"]["test_macroF1"],3),"missing_keys_all_frozen_text:",all("bert" in k for k in r.missing_keys))
