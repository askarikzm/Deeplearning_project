"""After the val-only search: pick best lr scale per (pipeline, model) by val macro F1 (ties -> smaller scale), then score TEST once for each selected model."""
import json, glob, subprocess, sys
ROOT="/root/fyp"; PIPES={"p1":("resnet18","distilbert"),"p2":("efficientnet_b0","minilm"),"p3":("mobilenet_v3_large","tinybert")}
sel={}
for p,(cnn,txt) in PIPES.items():
    for mode in ["img","api","concat","fusion"]:
        c=[json.load(open(f))["res"] for f in glob.glob(f"{ROOT}/results/{p}_{mode}_s*.json") if "testpreds" not in f]
        assert len(c)==3,(p,mode,len(c))
        b=sorted(c,key=lambda r:(-r["val_macroF1"],r["scale"]))[0]; sel[f"{p}_{mode}"]=b["name"]
        bs=32 if mode=="img" else 16
        print("selected",b["name"],round(b["val_macroF1"],4),flush=True)
        subprocess.run([sys.executable,"-I",f"{ROOT}/src/train.py","--mode",mode,"--cnn",cnn,"--txt",txt,"--scale",str(b["scale"]),"--bs",str(bs),"--name",b["name"],"--eval_test"],check=True,cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
json.dump(sel,open(f"{ROOT}/configs/selected_models.json","w"),indent=1)
