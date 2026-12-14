"""Generate one CRISP-DM notebook per pipeline (p1, p2, p3). Notebooks show aggregate statistics only:
no malware bytes, no byte images, no per-sample hashes."""
import nbformat as nbf, sys
ROOT = "/root/fyp"
PIPES = {
    "p1": ("ResNet18", "resnet18", "DistilBERT", "distilbert"),
    "p2": ("EfficientNet-B0", "efficientnet_b0", "MiniLM-L12", "minilm"),
    "p3": ("MobileNetV3-Large", "mobilenet_v3_large", "TinyBERT-4L", "tinybert"),
}

def build(p):
    cnn_n, cnn, txt_n, txt = PIPES[p]
    md = lambda s: nbf.v4.new_markdown_cell(s.strip())
    code = lambda s: nbf.v4.new_code_cell(s.strip())
    c = []
    c.append(md(f"""
# Static multi-modal malware family classification — Pipeline {p.upper()}
**{cnn_n} (byte image) + {txt_n} with LoRA (imported APIs), fused with cross-attention**
Final-year project · CRISP-DM · MOTIF dataset · top 25 families · macro F1 · 1 seed (seed 0)

> Safety: every sample was treated as live malware and **never executed**. Files were only read as bytes and parsed with `pefile`.
> This notebook contains aggregate statistics only. No samples, byte images or per-sample hashes are shown.
"""))
    c.append(code(f"""
import json, os, glob, re, numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = "{ROOT}"; P = "{p}"; CNN = "{cnn}"; TXT = "{txt}"
plt.rcParams.update({{"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False}})
meta = pd.read_csv(f"{{ROOT}}/splits/meta.csv"); apis = json.load(open(f"{{ROOT}}/apis/apis.json"))
meta["n_api"] = [len(a) for a in apis]; fam2id = json.load(open(f"{{ROOT}}/splits/fam2id.json")); id2fam = {{v: k for k, v in fam2id.items()}}
print(meta.shape, "samples;", meta.fam.nunique(), "families")
"""))
    # 1 Business understanding
    c.append(md(f"""
## 1. Business understanding
**Problem.** Analysts receive large numbers of unknown Windows executables and need to know which malware *family* each belongs to. Family labels drive triage, attribution and response.

**Idea.** Look at each file from two angles *without running it*:
1. **Byte image** — the raw bytes rendered as a 224×224 grayscale picture (captures packing, section layout, embedded data).
2. **Imported APIs** — the Windows functions the file asks for (captures capability: networking, crypto, file and process control).

Both views are built from the **same PE file**, then combined. The question is whether *fusing* them beats either view alone and beats simple concatenation.

**Success criteria.** Macro F1 over 25 families (every family counts equally). Reported on a held-out test set with a bootstrap 95% interval. Secondary: macro F1 on test samples whose import set never appears in training (a harder, less leaky check), VRAM and speed.

**Constraints and rules.** Static analysis only · no sample, image or dataset leaves the pod or goes to Git/Hugging Face · no tuning on the test set · one seed · pretrained (transfer-learning) backbones.

**Pipeline {p.upper()} backbones.** CNN = {cnn_n} (ImageNet-pretrained, fully fine-tuned). Text encoder = {txt_n} (pretrained, frozen, LoRA rank 16 adapters). The other two pipelines swap in different lightweight backbones.
"""))
    # 2 Data understanding
    c.append(md("""
## 2. Data understanding
**Source: MOTIF** (Booz Allen, 3,095 disarmed PE files, 454 families, labelled from public threat reports). The BODMAS binaries were not available (the public folder holds only feature vectors), so MOTIF was used as the fallback. We use the 25 largest families.
"""))
    c.append(code("""
fc = meta.fam.value_counts()
ax = fc.plot.barh(figsize=(7, 6), color="#3b6ea5"); ax.invert_yaxis(); ax.set_xlabel("samples"); ax.set_title("Samples per family (after cleaning)")
plt.show(); print(fc.describe().round(1).to_string()); print("imbalance ratio largest/smallest:", round(fc.max() / fc.min(), 1))
"""))
    c.append(md("**Reading:** the classes are imbalanced (icedid is much larger than the rest), so accuracy would flatter the big family. Macro F1 and class weights address this."))
    c.append(code("""
meta["year"] = meta.appeared.str[:4].astype(int)
ct = pd.crosstab(meta.fam, meta.year)
fig, ax = plt.subplots(figsize=(9, 6)); im = ax.imshow(ct.values, aspect="auto", cmap="Blues")
ax.set_yticks(range(len(ct))); ax.set_yticklabels(ct.index, fontsize=7); ax.set_xticks(range(len(ct.columns))); ax.set_xticklabels(ct.columns, rotation=60, fontsize=7)
plt.colorbar(im, label="samples"); ax.set_title("When each family's samples first appeared"); plt.show()
"""))
    c.append(md("**Reading:** families are *bursty* in time. A single global date cut would leave many families entirely on one side, so we split by date **within each family** (section 3)."))
    c.append(code("""
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(meta.n_api, bins=40, color="#3b6ea5"); ax[0].set_title("Imported APIs per file"); ax[0].set_xlabel("count")
sizes = []
for m5 in meta.md5:
    sizes.append(os.stat(f"{ROOT}/raw/samples/MOTIF_defanged/MOTIF_{m5}").st_size / 1024)   # metadata only: file size, file is not opened
ax[1].hist(np.log10(sizes), bins=40, color="#c0504d"); ax[1].set_title("File size (log10 KB)"); plt.tight_layout(); plt.show()
print(pd.Series(meta.n_api).describe().round(1).to_string())
"""))
    c.append(code("""
from collections import Counter
dll = Counter(); fn = Counter()
for a in apis:
    for s in set(a): dll[s.split("!")[0]] += 1; fn[s] += 1
top = pd.DataFrame(dll.most_common(12), columns=["dll", "files_importing"]); top["share_%"] = (100 * top.files_importing / len(apis)).round(1); print(top.to_string(index=False))
print(); print(pd.DataFrame(fn.most_common(12), columns=["api", "files_importing"]).to_string(index=False))
"""))
    c.append(md("**Reading:** most files import the same core libraries (kernel32, user32, advapi32), so the *discriminative* signal is in the rarer APIs and their combination, not in the top of this list."))
    c.append(code("""
import hashlib
sig = [hashlib.sha1("\\n".join(sorted(set(a))).encode()).hexdigest() for a in apis]; meta["sig"] = sig
dup = meta.duplicated(["fam", "sig"], keep=False)
print(f"{dup.mean()*100:.1f}% of samples share an identical import set with another sample of the same family")
print(f"{meta.groupby('fam').sig.nunique().sum()} distinct (family, import-set) groups for {len(meta)} samples")
print("distinct import sets shared across different families:", int((meta.groupby('sig').fam.nunique() > 1).sum()))
"""))
    c.append(md("**Data-quality finding (important):** a large share of samples are *near-duplicates* in the API view (same import set, same family, not byte-identical). This inflates any score on a random or naive split, so we also report a **novel-API test subset**."))
    # 3 Data preparation
    c.append(md(f"""
## 3. Data preparation
1. **Same file, two inputs.** Byte image: file bytes → width chosen from file size (Nataraj table) → resized to 224×224 grayscale. APIs: `pefile` import directory → `dll!function` list. Both come from the same file.
2. **Cleaning.** Dropped files with no imports and duplicate images (exact byte-identical files: none).
3. **Split by date within each family** (earliest 70% train, next 15% val, newest 15% test), so every family appears in every split and test samples are always newer than that family's training samples.
4. **Text for the {txt_n} encoder.** Each import becomes `"dll function"` in lower case, truncated to 384 tokens.
5. **Augmentation (training set only).** Images: random shift, light noise, random erasing. APIs: 15% of imports randomly dropped per epoch. Class-weighted loss (square-root inverse frequency) and label smoothing 0.05.
"""))
    c.append(code("""
log = json.load(open(f"{ROOT}/configs/phase2_log.json")); sp = json.load(open(f"{ROOT}/configs/phase2_split.json"))
print({k: log[k] for k in ["start", "dropped_pefile_error", "dropped_no_imports", "dropped_dup_file_hash", "dropped_dup_image", "kept"]})
print("split sizes:", sp["split_A"]["sizes"], "| test samples with a novel import set:", sp["A_test_novel_api"], "of", sp["A_test_total"])
cs = pd.crosstab(meta.fam, meta.split_A)[["train", "val", "test"]]; ax = cs.plot.barh(stacked=True, figsize=(7, 6), color=["#3b6ea5", "#e0a030", "#c0504d"]); ax.invert_yaxis(); ax.set_title("Within-family date split"); plt.show()
"""))
    c.append(code(f"""
from transformers import AutoTokenizer
import sys; sys.path.insert(0, f"{{ROOT}}/src"); from common import TXTS, api_text
tok = AutoTokenizer.from_pretrained(TXTS[TXT][0])
lens = [len(tok(api_text(a))["input_ids"]) for a in apis]
print(f"{{TXT}} tokens per file: median {{int(np.median(lens))}}, 95th pct {{int(np.percentile(lens, 95))}}, max {{max(lens)}}; truncated at 384: {{100*np.mean(np.array(lens) > 384):.1f}}%")
"""))
    # 4 Modeling
    c.append(md(f"""
## 4. Modeling
Four models share the same backbones, data, split and training budget, so the comparison is fair.

| Model | Inputs | Architecture |
|---|---|---|
| Image | byte image | {cnn_n} (ImageNet-pretrained) → pooled features → MLP head |
| API | import list | {txt_n} (pretrained, frozen) + LoRA r=16 on attention q/v → mean pool → MLP head |
| Concatenation | both | pooled CNN features ⊕ pooled text features → MLP head |
| **Cross-attention fusion** | both | CNN gives 49 patch tokens, text encoder gives API tokens, both projected to 256-d. Two bidirectional cross-attention blocks (API→image and image→API, 4 heads, residual + LayerNorm + FFN). The two mean-pooled streams are concatenated → MLP head |

**Transfer learning:** CNNs use ImageNet weights (first conv adapted to 1 channel by summing the pretrained filters); text encoders use their pretrained language-model weights. Only LoRA adapters, the heads and the fusion blocks train from scratch.

**Training:** AdamW, one-cycle LR, bf16, early stopping on **validation** macro F1 (patience 12, up to 80 epochs, 100 for the image model; a first run capped at 30/40 epochs was still improving for many models, so the budget was raised for all models equally). The only tuned knob is a learning-rate scale (0.3×, 1×, 3×), chosen **on validation only**, identically for all four models. The test set is scored once, for the selected model of each type.
"""))
    c.append(code("""
rows = []
for f in sorted(glob.glob(f"{ROOT}/results/{P}_*_s*.json")):
    if f.endswith("_testpreds.json"): continue
    d = json.load(open(f)); r = d["res"]; rows.append({"model": r["mode"], "lr_scale": r["scale"], "best_epoch": r["best_epoch"], "val_macroF1": round(r["val_macroF1"], 4), "params(M)": round(r["trainable_params"]/1e6, 2), "time_s": round(r["train_time_s"]), "peak_VRAM_GB": round(r["peak_vram_GB"], 2), "name": r["name"], "selected": "test_res" in d})
S = pd.DataFrame(rows)
print(S.drop(columns="name").sort_values(["model", "lr_scale"]).to_string(index=False)); sel = S[S.selected]
"""))
    c.append(code("""
fig, axs = plt.subplots(1, 4, figsize=(15, 3.2), sharey=True)
for ax, mode in zip(axs, ["img", "api", "concat", "fusion"]):
    for _, r in S[(S.model == mode)].iterrows():
        ep, v = [], []
        for l in open(f"{ROOT}/logs/{r['name']}.log"):
            mm = re.match(r"ep(\\d+) loss \\S+ val_macroF1 (\\S+)", l)
            if mm: ep.append(int(mm[1])); v.append(float(mm[2]))
        ax.plot(ep, v, label=f"x{r['lr_scale']}" + (" *" if r["selected"] else ""), lw=2 if r["selected"] else 1)
    ax.set_title(mode); ax.set_xlabel("epoch"); ax.legend(fontsize=7)
axs[0].set_ylabel("validation macro F1"); plt.suptitle("Validation curves (* = selected scale)"); plt.tight_layout(); plt.show()
"""))
    # 5 Evaluation
    c.append(md("## 5. Evaluation\nTest set (157 samples, 25 families). Macro F1 with a 1,000-sample bootstrap 95% interval. **Novel-API** = the 96 test samples whose import set never appears in that family's training data."))
    c.append(code("""
T = []
for _, r in sel.iterrows():
    t = json.load(open(f"{ROOT}/results/{r['name']}.json"))["test_res"]
    T.append({"model": t["mode"], "lr_scale": t["scale"], "val_F1": round(t["val_macroF1"], 3), "test_macroF1": round(t["test_macroF1"], 3),
              "95% CI": f"{t['test_macroF1_ci95'][0]:.3f}-{t['test_macroF1_ci95'][1]:.3f}", "test_acc": round(t["test_acc"], 3), "novelAPI_macroF1": round(t["test_novel_api_macroF1"], 3), "novelAPI_acc": round(t["test_novel_api_acc"], 3)})
R = pd.DataFrame(T).set_index("model").loc[["img", "api", "concat", "fusion"]]; print(R.to_string())
ax = R[["test_macroF1", "novelAPI_macroF1"]].plot.bar(figsize=(7, 3.5), color=["#3b6ea5", "#c0504d"], rot=0); ax.set_ylabel("macro F1"); ax.set_title("Pipeline " + P.upper() + ": test macro F1"); plt.show()
"""))
    c.append(md("**How to read the table.** Overlapping confidence intervals mean the difference is not established with 157 test samples and one seed. Treat gaps smaller than the interval width as *suggestive*, not proven."))
    c.append(code("""
from sklearn.metrics import confusion_matrix, f1_score
nm = sel[sel.model == "fusion"].name.iloc[0]; z = np.load(f"{ROOT}/results/{nm}_testpreds.npz"); y, p = z["test_y"], z["test_logits"].argmax(1)
cm = confusion_matrix(y, p, labels=range(25)); fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(25)); ax.set_xticklabels([id2fam[i] for i in range(25)], rotation=90, fontsize=6); ax.set_yticks(range(25)); ax.set_yticklabels([id2fam[i] for i in range(25)], fontsize=6)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Fusion: confusion matrix (test)"); plt.colorbar(im); plt.tight_layout(); plt.show()
"""))
    c.append(code("""
best_base = R.loc[["img", "api", "concat"], "test_macroF1"].idxmax(); nb = sel[sel.model == best_base].name.iloc[0]; zb = np.load(f"{ROOT}/results/{nb}_testpreds.npz")
f_fu = f1_score(y, p, average=None, labels=range(25), zero_division=0); f_ba = f1_score(zb["test_y"], zb["test_logits"].argmax(1), average=None, labels=range(25), zero_division=0)
D = pd.DataFrame({"family": [id2fam[i] for i in range(25)], "n_test": np.bincount(y, minlength=25), "F1_fusion": f_fu.round(2), f"F1_{best_base}": f_ba.round(2)}); D["delta"] = (D.F1_fusion - D[f"F1_{best_base}"]).round(2)
print(D.sort_values("delta").to_string(index=False))
pairs = Counter((id2fam[a], id2fam[b]) for a, b in zip(y, p) if a != b); print("\\nMost common fusion confusions (true -> predicted):", pairs.most_common(8))
"""))
    c.append(md("**Error analysis.** Per-family F1 shows *where* fusion helps or hurts. With only 4–21 test samples per family, a one-sample change moves a family's F1 a lot, so read the per-family table as a diagnosis tool, not as a ranking."))
    # 6 Deployment
    c.append(md("""
## 6. Deployment readiness, limitations and next steps
"""))
    c.append(code("""
E = []
for _, r in sel.iterrows(): E.append({"model": r["model"], "trainable_params(M)": r["params(M)"], "train_time_s": r["time_s"], "peak_train_VRAM_GB": r["peak_VRAM_GB"]})
print(pd.DataFrame(E).set_index("model").loc[["img", "api", "concat", "fusion"]].to_string())
p5 = f"{ROOT}/results/phase5_{P}.json"
if os.path.exists(p5): print(json.dumps(json.load(open(p5)), indent=1))
else: print("(Phase 5 light tests — imports removed, VRAM, speed — not run yet for this pipeline.)")
"""))
    c.append(md("""
**Limitations (honest list)**
- **Small test set** (157 samples, 4–21 per family) and **one seed**: results are noisy; intervals are bootstrap over test samples only, not over training randomness.
- **Near-duplicate import sets** inflate headline scores; the novel-API subset is the more realistic figure.
- **Split is chronological per family**, not globally: the model is never tested on a wholly unseen *future* family or time period.
- **MOTIF samples are disarmed** and labels come from threat reports (family aliases merged by MOTIF's label IDs), so label noise is possible.
- **Lightweight encoders are not generative LLMs.** They are small pretrained transformers adapted with LoRA.
- Imports can be hidden by packers or dynamic resolution, so the API view is weak for those samples; the byte image is the fallback.

**Next steps:** multiple seeds, a globally temporal evaluation on a larger dataset (e.g. BODMAS binaries if access is granted), and a robustness study with stripped or obfuscated imports.

**Reproducibility:** code in `src/`, configs and package versions in `configs/`, logs in `logs/`, seed 0. Data and weights stay on the pod and are not redistributed.
"""))
    nb = nbf.v4.new_notebook(); nb["cells"] = c
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb

if __name__ == "__main__":
    for p in PIPES:
        nbf.write(build(p), f"{ROOT}/notebooks/{p}_crispdm.ipynb")
        print("wrote", p)
