"""Phase 2: static-only build of byte images + imported-API lists from the SAME file,
dedupe, top-25 families, chronological split. Files are only read as bytes / parsed by pefile. Nothing is executed."""
import json, hashlib, collections, sys, os
import numpy as np, pandas as pd, pefile
from PIL import Image
from multiprocessing import Pool
ROOT="/root/fyp"; SEED=0
META=f"{ROOT}/raw/MOTIF/dataset/motif_dataset.jsonl"; SAMP=f"{ROOT}/raw/samples/MOTIF_defanged"
def width_for(n):  # Nataraj et al. width table by file size (KB)
    kb=n/1024
    for lim,w in [(10,32),(30,64),(60,128),(100,256),(200,384),(500,512),(1000,768)]:
        if kb<lim: return w
    return 1024
def process(md5):
    p=f"{SAMP}/MOTIF_{md5}"
    b=open(p,"rb").read()
    w=width_for(len(b)); h=-(-len(b)//w)
    a=np.zeros(w*h,np.uint8); a[:len(b)]=np.frombuffer(b,np.uint8)
    img=np.asarray(Image.fromarray(a.reshape(h,w),"L").resize((224,224),Image.BILINEAR),dtype=np.uint8)
    apis=[]; err=""
    try:
        pe=pefile.PE(data=b,fast_load=True)
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        for ent in getattr(pe,"DIRECTORY_ENTRY_IMPORT",[]):
            dll=ent.dll.decode("latin1").lower()
            for imp in ent.imports:
                nm=imp.name.decode("latin1") if imp.name else f"ord{imp.ordinal}"
                apis.append(f"{dll}!{nm}")
        pe.close()
    except Exception as e: err=type(e).__name__
    return md5,hashlib.sha256(b).hexdigest(),hashlib.md5(img.tobytes()).hexdigest(),img,apis,err
if __name__=="__main__":
    meta=[]
    for l in open(META):
        d=json.loads(l); meta.append(dict(md5=d["md5"],label=d["label"],family=d["reported_family"],appeared=d["appeared"],report_date=d["report_date"]))
    m=pd.DataFrame(meta)
    # canonical family name per label = most common reported name
    names=m.groupby("label")["family"].agg(lambda s:s.value_counts().index[0]); m["fam"]=m["label"].map(names)
    top=m["fam"].value_counts().head(25).index.tolist()
    m=m[m["fam"].isin(top)].reset_index(drop=True)
    print("top25 families",len(top),"samples",len(m),flush=True)
    with Pool(12) as p: res=p.map(process,m["md5"].tolist(),chunksize=8)
    m["file_sha256"]=[r[1] for r in res]; m["img_hash"]=[r[2] for r in res]
    m["n_api"]=[len(r[4]) for r in res]; m["pe_err"]=[r[5] for r in res]
    imgs=np.stack([r[3] for r in res]); apis=[r[4] for r in res]
    log={"start":len(m)}
    keep=np.ones(len(m),bool)
    keep&=(m["pe_err"]=="").values; log["dropped_pefile_error"]=int((~keep).sum())
    k2=keep&(m["n_api"]>0).values; log["dropped_no_imports"]=int((keep&~k2).sum()); keep=k2
    dup=m.duplicated("file_sha256",keep="first").values; log["dropped_dup_file_hash"]=int((keep&dup).sum()); keep&=~dup
    dup=m.duplicated("img_hash",keep="first").values; log["dropped_dup_image"]=int((keep&dup).sum()); keep&=~dup
    sig=[hash(tuple(sorted(set(a)))) for a in apis]; m["api_sig"]=sig
    nd=int((keep&m.duplicated(["fam","api_sig"],keep=False).values).sum()); log["info_same_family_identical_api_set_kept"]=nd  # reported, NOT removed
    idx=np.where(keep)[0]; m=m.iloc[idx].reset_index(drop=True); imgs=imgs[idx]; apis=[apis[i] for i in idx]
    log["kept"]=len(m)
    # drop families that vanish after cleaning is NOT done silently: report counts
    # chronological split: sort by appeared (YYYY-MM), tie-break by seeded random; 70/15/15 by time
    rng=np.random.RandomState(SEED); m["tb"]=rng.rand(len(m)); order=np.lexsort((m["tb"].values,m["appeared"].values))
    n=len(m); n_tr=int(.70*n); n_va=int(.15*n)
    split=np.empty(n,object); split[order[:n_tr]]="train"; split[order[n_tr:n_tr+n_va]]="val"; split[order[n_tr+n_va:]]="test"
    m["split"]=split
    fam2id={f:i for i,f in enumerate(sorted(top))}; m["y"]=m["fam"].map(fam2id)
    m.drop(columns=["tb"]).to_csv(f"{ROOT}/splits/meta.csv",index=False)
    np.save(f"{ROOT}/images/bytes224.npy",imgs)
    json.dump(apis,open(f"{ROOT}/apis/apis.json","w"))
    json.dump(fam2id,open(f"{ROOT}/splits/fam2id.json","w"),indent=1)
    cut={s:[m[m.split==s]["appeared"].min(),m[m.split==s]["appeared"].max()] for s in ["train","val","test"]}
    log["split_date_ranges"]=cut; log["split_sizes"]=m["split"].value_counts().to_dict(); log["seed"]=SEED
    ct=pd.crosstab(m["fam"],m["split"]); ct.to_csv(f"{ROOT}/splits/family_split_counts.csv")
    log["families_missing_from_train"]=ct[ct.get("train",0)==0].index.tolist(); log["families_missing_from_test"]=ct[ct.get("test",0)==0].index.tolist()
    log["api_len_median"]=float(np.median([len(a) for a in apis])); log["api_len_max"]=int(max(len(a) for a in apis))
    json.dump(log,open(f"{ROOT}/configs/phase2_log.json","w"),indent=1,default=str)
    print(json.dumps(log,indent=1,default=str)); print(ct.to_string())
