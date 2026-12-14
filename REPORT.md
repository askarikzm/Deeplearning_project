# Static multi-modal malware family classification: short report

Reduced run, one seed (0). All numbers come from `results/final/final_table.csv` and the per-run files in `results/runs/`.

## What was done
Each Windows PE file is turned into two inputs, **both built from the same file and never executed** (bytes are only read, imports are parsed with `pefile`):
1. a 224x224 grayscale **byte image**, and
2. its list of **imported APIs** (`dll!function`).

Four model types were compared in three backbone pairings:

| Pipeline | CNN (ImageNet-pretrained) | Text encoder (pretrained, frozen, LoRA r=16) |
|---|---|---|
| P1 | ResNet18 | DistilBERT |
| P2 | EfficientNet-B0 | MiniLM-L12 |
| P3 | MobileNetV3-Large | TinyBERT-4L |

Models: image only, API only, feature concatenation, and bidirectional **cross-attention fusion** (CNN patch tokens and text tokens attend to each other, 2 blocks, 4 heads, 256-d).

## Data (important deviations from the original plan)
- **BODMAS was not usable.** The shared folder holds only the public feature vectors and metadata (`bodmas.npz`, two CSVs). The BODMAS binaries are released only on request to the authors, so image and API inputs could not be built. As instructed, **MOTIF** was used instead (3,095 disarmed PE files, 454 families; Booz Allen Public License).
- Top 25 families by MOTIF label ID: 1,068 files. Dropped 11 with no imports and 4 duplicate images, leaving **1,053** samples.
- **Split by date within each family** (earliest 70% train, next 15% validation, newest 15% test): 736 / 160 / 157 samples. A single global date cut left 16 of 25 families with no test samples, so macro F1 would not have been defined.
- **Near-duplicates:** 607 of 1,053 samples share an exact import set with another sample of the same family. Only 61 of the 157 test samples share an import set with a training sample of their family. The other 96 are the **novel-API subset**, the more realistic figure.

## Method
Macro F1 over 25 families. AdamW, one-cycle LR, bf16, class-weighted loss, label smoothing 0.05. Augmentation on the training set only (image shift/noise/erasing; 15% of imports dropped). Early stopping on **validation** macro F1. The only tuned setting is a learning-rate scale (0.3x, 1x, 3x), chosen **on validation, identically for all four model types**, then test scored once per selected model. Up to 80 epochs (100 for image models) with patience 12; all selected runs stopped early, so more epochs would not help.

## Results (test set, 157 samples, 95% bootstrap CI)

| Pipeline | Model | Test macro F1 (95% CI) | Acc | Novel-API F1 | F1, half imports | F1, no imports |
|---|---|---|---|---|---|---|
| P1 | Image | 0.723 (0.629-0.767) | 0.701 | 0.361 | 0.723 | 0.723 |
| P1 | API | **0.790** (0.699-0.828) | 0.783 | 0.424 | 0.682 | 0.005 |
| P1 | Concat | 0.786 (0.691-0.830) | 0.726 | 0.391 | 0.736 | 0.597 |
| P1 | Fusion | 0.770 (0.676-0.812) | 0.739 | 0.403 | 0.775 | 0.651 |
| P2 | Image | 0.761 (0.664-0.808) | 0.745 | 0.366 | 0.761 | 0.761 |
| P2 | API | 0.775 (0.687-0.815) | 0.771 | 0.389 | 0.531 | 0.002 |
| P2 | Concat | 0.731 (0.641-0.779) | 0.739 | 0.360 | 0.731 | 0.731 |
| P2 | Fusion | 0.753 (0.658-0.801) | 0.745 | 0.388 | 0.745 | 0.513 |
| P3 | Image | 0.683 (0.590-0.728) | 0.682 | 0.316 | 0.683 | 0.683 |
| P3 | API | 0.677 (0.580-0.721) | 0.675 | 0.297 | 0.527 | 0.002 |
| P3 | Concat | 0.775 (0.688-0.819) | 0.790 | 0.394 | 0.751 | 0.724 |
| P3 | Fusion | 0.739 (0.641-0.785) | 0.726 | 0.378 | 0.737 | 0.674 |

Confusion matrices: `figures/confusion_p{1,2,3}_fusion.png` and `figures/confusion_best_model.png` (P1 API, highest test macro F1, identified after the fact for reporting only; selection used validation only). Per-family F1 for that model: `results/final/per_family_F1_best.csv`. In that model trickbot and redaman (6 test samples each) have F1 = 0.

## Findings
1. **Cross-attention fusion did not clearly beat the simpler models.** It was the best model in none of the pipelines on test macro F1, and within 0.02-0.04 of the best model in each. Every confidence interval overlaps, so differences between models are not statistically established with 157 test samples and one seed.
2. **Imports matter most, and two-input models degrade gracefully.** API-only models fall to about chance (macro F1 0.00) when imports are removed. Models that also see the byte image keep 0.51-0.73. P1 fusion held up better than P1 concat (0.651 vs 0.597), but P3 concat held up better than P3 fusion (0.724 vs 0.674), so there is no consistent robustness advantage for fusion.
3. **P2 concatenation ignores the API input** (identical F1 at every removal level), so it behaved as an image-only model.
4. **Headline scores are inflated by near-duplicate import sets.** On the novel-API subset macro F1 falls to 0.30-0.42.
5. **Efficiency:** every model trains in under 3 minutes and uses at most 2.2 GB of VRAM in training and 0.74 GB in inference on an RTX PRO 4500. Batch-1 latency (model forward only, bf16) is 0.9-7.2 ms; fusion costs about 1.1-1.3x the latency of concatenation.

## Limitations and honest caveats
- One seed and a small test set (4-21 samples per family): results are noisy. Intervals bootstrap the test set only, not training randomness.
- The split is chronological **within each family**; it does not test unseen future families or a globally later time period.
- MOTIF samples are disarmed and labels come from threat reports (aliases merged by MOTIF's label IDs), so label noise is possible.
- The "LLM" encoders are small pretrained transformers (DistilBERT, MiniLM, TinyBERT) adapted with LoRA, not generative LLMs.
- **Test-set exposure:** a first run capped at 30/40 epochs had its test results seen before the epoch budget was raised. The raise was decided from the epoch-cap check (many runs still improving), not from test scores, and the reported numbers come from the second run. Treat any small gain from the second run with caution. Selection of every model used validation only.
- Phase 3 baseline runs (single learning rate, test scored at once) are archived and not used for the conclusions.
- Tiny numerical differences (about 0.005 macro F1) can appear between runs of the same weights because of batching and bf16 rounding.

## Reproducibility
Code in `src/`; package versions in `configs/requirements.lock.txt`; splits, selection and Phase 5 configs in `configs/` and `results/`; per-run configs, seeds and logs in `results/runs/` and `logs/`. Trained weights are described in `MODEL_CARD.md` and `results/final/weights_manifest.json`; weights, data, samples and byte images are **not** in this repository.

## Citations
- MOTIF: Joyce, Amlani, Nicholas, Raff. "MOTIF: A Large Malware Reference Dataset with Ground Truth Family Labels." AICS workshop at AAAI-22 (2022). arXiv:2111.15031. https://github.com/boozallen/MOTIF
- BODMAS (referenced but not used, binaries unavailable): Yang et al. "BODMAS: An Open Dataset for Learning based Temporal Analysis of PE Malware." 4th Deep Learning and Security Workshop (2021).
