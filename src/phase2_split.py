"""Within-family chronological split (A, primary) + grouped variant (G) where samples with identical
API sets (same family) never straddle splits. Also flags test samples whose API set never appears in train."""
import json, hashlib, numpy as np, pandas as pd
ROOT="/root/fyp"; SEED=0
m=pd.read_csv(f"{ROOT}/splits/meta.csv"); apis=json.load(open(f"{ROOT}/apis/apis.json"))
m["api_sig"]=[hashlib.sha1("\n".join(sorted(set(a))).encode()).hexdigest()[:16] for a in apis]
rng=np.random.RandomState(SEED); m["tb"]=rng.rand(len(m))
m["split_A"]=""; m["split_G"]=""
def cut(n): return int(round(.70*n)), int(round(.85*n))
for fam,g in m.groupby("fam"):
    g=g.sort_values(["appeared","tb"]); n=len(g); a,b=cut(n)
    lab=np.array(["train"]*a+["val"]*(b-a)+["test"]*(n-b)); m.loc[g.index,"split_A"]=lab
    # grouped: order api-set groups by earliest date, assign whole groups until count thresholds
    grp=g.groupby("api_sig").agg(first=("appeared","min"),tb=("tb","min"),n=("api_sig","size")).sort_values(["first","tb"])
    run=0; asg={}
    for sig,r in grp.iterrows():
        s="train" if run<a else ("val" if run<b else "test"); asg[sig]=s; run+=r.n
    m.loc[g.index,"split_G"]=g["api_sig"].map(asg)
tr_sigs=m[m.split_A=="train"].groupby("fam")["api_sig"].agg(set).to_dict()
m["test_novel_api"]=[(r.split_A=="test") and (r.api_sig not in tr_sigs[r.fam]) for r in m.itertuples()]
m=m.drop(columns=["tb","split","api_sig"] if "split" in m else ["tb","api_sig"])
m.to_csv(f"{ROOT}/splits/meta.csv",index=False)
out={"seed":SEED}
for c in ["split_A","split_G"]:
    ct=pd.crosstab(m["fam"],m[c]); ct.to_csv(f"{ROOT}/splits/family_counts_{c}.csv")
    out[c]={"sizes":m[c].value_counts().to_dict(),"fams_missing_train":ct[ct["train"]==0].index.tolist(),"fams_missing_val":ct[ct["val"]==0].index.tolist(),"fams_missing_test":ct[ct["test"]==0].index.tolist(),"min_test":int(ct["test"].min()),"min_val":int(ct["val"].min())}
    for s in ["train","val","test"]: out[c][f"dates_{s}"]=[m[m[c]==s]["appeared"].min(),m[m[c]==s]["appeared"].max()]
out["A_test_total"]=int((m.split_A=="test").sum()); out["A_test_novel_api"]=int(m.test_novel_api.sum())
# leakage check on A: test samples sharing an API set with a train sample of same family
out["A_test_pct_api_seen_in_train"]=round(100*(1-m.test_novel_api.sum()/out["A_test_total"]),1)
json.dump(out,open(f"{ROOT}/configs/phase2_split.json","w"),indent=1); print(json.dumps(out,indent=1))
print(pd.crosstab(m["fam"],m["split_A"]).assign(novel_test=m[m.test_novel_api].groupby("fam").size()).fillna(0).astype(int).to_string())
