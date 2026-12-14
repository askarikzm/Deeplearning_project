import json,glob
for f in sorted(glob.glob("/root/fyp/results/p*_s*.json")):
    if "testpreds" in f: continue
    d=json.load(open(f)); r=d["res"]; c=d["cfg"]
    n=sum(1 for l in open(f"/root/fyp/logs/{r["name"]}.log") if l.startswith("ep"))
    print(r["name"],"best",r["best_epoch"],"ran",n,"max",c["epochs"],"STOPPED_AT_CAP" if n>=c["epochs"] else "early", "sel" if "test_res" in d else "")
