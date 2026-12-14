# Deeplearning_project: static multi-modal malware family classification

Final-year project. Classifies PE malware into 25 families from two static views of the same file: a **byte image** (CNN) and **imported APIs** (small pretrained text encoder + LoRA), compared as image-only, API-only, concatenation and **cross-attention fusion**, in three lightweight backbone pairings. Dataset: MOTIF (BODMAS binaries were not available).

**Read first:** [`REPORT.md`](REPORT.md) (results, findings, limitations). Model weights: [`MODEL_CARD.md`](MODEL_CARD.md).

## Layout
- `src/` pipeline code: `phase2_build.py` (byte images + `pefile` imports, dedupe), `phase2_split.py` (within-family date split), `common.py` / `train.py` (models and training), `run_search.sh` (validation-only learning-rate search), `select_and_test.py`, `phase5.py` (imports-removed, VRAM, speed), `phase6.py` (tables, confusion matrices, slim weights), `make_notebooks.py`
- `notebooks/` one executed CRISP-DM notebook per pipeline (EDA, preparation, modeling, evaluation). Aggregate statistics only.
- `results/` final tables, per-run configs/metrics, Phase 5 results; `figures/` confusion matrices; `logs/` training logs; `configs/` package versions, seeds, split and selection settings.

## Safety and data rules
All samples are treated as live malware and are **never executed**; files are only read as bytes and parsed statically. This repository contains **no samples, byte images, per-sample hashes or dataset files**, and no weights (see the model card). MOTIF and BODMAS must be obtained from their own sources under their own terms.

## Reproduce (on a machine that has MOTIF)
`pip install -r configs/requirements.lock.txt`, then run the scripts in `src/` in the phase order above. Paths assume `/root/fyp`; edit `ROOT` at the top of each script. Seed 0.

## Citations
MOTIF: Joyce, Amlani, Nicholas, Raff, AICS@AAAI-22, arXiv:2111.15031. BODMAS (not used): Yang et al., DLS 2021.
