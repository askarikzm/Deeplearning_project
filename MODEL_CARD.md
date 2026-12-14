---
library_name: pytorch
tags: [malware-classification, static-analysis, multimodal, lora, research]
---
# Static multi-modal malware family classifiers (FYP, MOTIF, top 25 families)

Research weights for a university final-year project. Twelve models (3 backbone pairings x 4 model types: image, API, concatenation, cross-attention fusion) that classify a Windows PE file into one of 25 malware families from two static views of the same file: a 224x224 byte image and the list of imported APIs. **Samples are never executed.**

## Files
`p{1,2,3}_{img,api,concat,fusion}.pt` hold only the **trained** parameters (CNN, LoRA adapters, heads, fusion blocks), 0.7-56 MB each. The frozen pretrained text encoders are not included; they download from their original hubs when you build the model (see `src/common.py`: `distilbert-base-uncased`, `microsoft/MiniLM-L12-H384-uncased`, `huawei-noah/TinyBERT_General_4L_312D`). Load with `model.load_state_dict(torch.load(path), strict=False)`; the only missing keys are the frozen text-encoder weights. Checksums are in `weights_manifest.json`. The slim weights were verified to reproduce the reported test scores.

## Results (MOTIF test split, 157 samples, 25 families, seed 0; macro F1 with 95% bootstrap CI)
| Pipeline | Image | API | Concat | Fusion |
|---|---|---|---|---|
| P1 ResNet18 + DistilBERT | 0.723 (0.63-0.77) | 0.790 (0.70-0.83) | 0.786 (0.69-0.83) | 0.770 (0.68-0.81) |
| P2 EfficientNet-B0 + MiniLM | 0.761 (0.66-0.81) | 0.775 (0.69-0.82) | 0.731 (0.64-0.78) | 0.753 (0.66-0.80) |
| P3 MobileNetV3 + TinyBERT | 0.683 (0.59-0.73) | 0.677 (0.58-0.72) | 0.775 (0.69-0.82) | 0.739 (0.64-0.79) |

Fusion did **not** clearly beat simpler models; confidence intervals overlap. On the 96 test samples whose import set is unseen in training, macro F1 is only 0.30-0.42. API-only models drop to about chance when imports are removed. See `REPORT.md`.

## Training data
MOTIF (Joyce et al., AAAI-22 AICS workshop, arXiv:2111.15031), disarmed PE files, top 25 families, 1,053 samples after cleaning, split by date within each family (736 / 160 / 157). MOTIF is under the Booz Allen Public License v1.0; check its terms before reuse. **No data, samples or byte images are included here.**

## Intended use and limits
Research and teaching only. Not a production detector: small training set, one seed, near-duplicate import sets across samples, labels from threat reports, and no test on unseen future families. Packed or obfuscated files with hidden imports will be classified poorly by the API view. Do not use these weights to make security decisions.
