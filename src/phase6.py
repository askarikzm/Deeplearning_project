"""Phase 6: final tables, confusion matrices (aggregate counts only), weights manifest, slim weights (trainable params only)."""
import json, hashlib, os, sys, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
ROOT = "/root/fyp"; F = f"{ROOT}/results/final"; os.makedirs(F, exist_ok=True)
S = json.load(open(f"{ROOT}/configs/selected_models.json")); P5 = json.load(open(f"{ROOT}/results/phase5_all.json"))
f2i = json.load(open(f"{ROOT}/splits/fam2id.json")); i2f = {v: k for k, v in f2i.items()}
NAMES = {"p1": "P1 ResNet18+DistilBERT", "p2": "P2 EfficientNet-B0+MiniLM", "p3": "P3 MobileNetV3+TinyBERT"}
MN = {"img": "Image", "api": "API", "concat": "Concat", "fusion": "Fusion"}
rows = []
for k, n in S.items():
    p, mode = k.split("_"); d = json.load(open(f"{ROOT}/results/{n}.json")); t = d["test_res"]; q = P5[k]
    rows.append(dict(key=k, pipeline=NAMES[p], model=MN[mode], lr_scale=t["scale"], best_epoch=t["best_epoch"], val_macroF1=t["val_macroF1"],
        test_macroF1=t["test_macroF1"], ci95_lo=t["test_macroF1_ci95"][0], ci95_hi=t["test_macroF1_ci95"][1], test_acc=t["test_acc"],
        novel_macroF1=t["test_novel_api_macroF1"], novel_acc=t["test_novel_api_acc"], F1_half_imports=q["half_imports"]["macroF1"], F1_no_imports=q["no_imports"]["macroF1"],
        latency_bs1_ms=q["latency_bs1_ms_median"], throughput_bs32_per_s=q["throughput_bs32_samples_per_s"], infer_VRAM_GB=q["inference_peak_VRAM_GB"],
        train_VRAM_GB=q["train_peak_VRAM_GB"], trainable_params_M=q["trainable_params_M"], total_params_M=q["params_total_M"], train_time_s=q["train_time_s"], weights=f"{n}.pt"))
T = pd.DataFrame(rows); T.round(4).to_csv(f"{F}/final_table.csv", index=False)
with open(f"{F}/final_table.md", "w") as f:
    f.write("| Pipeline | Model | Test macro F1 (95% CI) | Acc | Novel-API F1 | F1 half imports | F1 no imports | Latency bs1 (ms) | Infer VRAM (GB) | Trainable (M) |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['pipeline']} | {r['model']} | {r['test_macroF1']:.3f} ({r['ci95_lo']:.3f}-{r['ci95_hi']:.3f}) | {r['test_acc']:.3f} | {r['novel_macroF1']:.3f} | {r['F1_half_imports']:.3f} | {r['F1_no_imports']:.3f} | {r['latency_bs1_ms']:.1f} | {r['infer_VRAM_GB']:.2f} | {r['trainable_params_M']:.2f} |\n")

def cm_png(key, fn, title):
    z = np.load(f"{ROOT}/results/{S[key]}_testpreds.npz"); y, pr = z["test_y"], z["test_logits"].argmax(1); cm = confusion_matrix(y, pr, labels=range(25))
    fig, ax = plt.subplots(figsize=(8.5, 7.5)); im = ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(25)); ax.set_yticks(range(25))
    ax.set_xticklabels([i2f[i] for i in range(25)], rotation=90, fontsize=6); ax.set_yticklabels([i2f[i] for i in range(25)], fontsize=6)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title); plt.colorbar(im); plt.tight_layout(); plt.savefig(f"{F}/{fn}", dpi=130); plt.close()
    return pd.DataFrame({"family": [i2f[i] for i in range(25)], "n_test": np.bincount(y, minlength=25), "F1": f1_score(y, pr, average=None, labels=range(25), zero_division=0).round(3)})
for p in ["p1", "p2", "p3"]: cm_png(f"{p}_fusion", f"confusion_{p}_fusion.png", f"{NAMES[p]} fusion: test confusion matrix")
b = T.loc[T.test_macroF1.idxmax()]; pf = cm_png(b.key, "confusion_best_model.png", f"Highest test macro F1: {b.pipeline} {b.model}"); pf.to_csv(f"{F}/per_family_F1_best.csv", index=False)
json.dump({"highest_test_macroF1": f"{b.pipeline} {b.model}", "key": b.key, "note": "identified after the fact for reporting; model selection used validation only"}, open(f"{F}/best.json", "w"))
# slim weights: only parameters that were trained (CNN, LoRA adapters, heads, fusion blocks). Frozen pretrained text weights are re-downloaded from their original hubs.
os.makedirs(f"{ROOT}/weights/final", exist_ok=True); man = []
for k, n in S.items():
    sd = torch.load(f"{ROOT}/weights/{n}.pt", map_location="cpu"); keep = {a: v for a, v in sd.items() if not ("bert" in a and "lora_" not in a)}
    out = f"{ROOT}/weights/final/{k}.pt"; torch.save(keep, out)
    man.append({"key": k, "file": f"{k}.pt", "MB": round(os.path.getsize(out) / 1e6, 1), "full_MB": round(os.path.getsize(f"{ROOT}/weights/{n}.pt") / 1e6, 1), "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(), "source_run": n})
json.dump(man, open(f"{F}/weights_manifest.json", "w"), indent=1)
print(T.round(3).drop(columns=["weights", "key"]).to_string()); print(); print(pd.DataFrame(man)[["key", "MB", "full_MB"]].to_string(index=False)); print("highest:", b.key, round(b.test_macroF1, 3)); print(pf.sort_values("F1").head(6).to_string(index=False))
