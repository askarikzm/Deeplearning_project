| Pipeline | Model | Test macro F1 (95% CI) | Acc | Novel-API F1 | F1 half imports | F1 no imports | Latency bs1 (ms) | Infer VRAM (GB) | Trainable (M) |
|---|---|---|---|---|---|---|---|---|---|
| P1 ResNet18+DistilBERT | Image | 0.723 (0.629-0.767) | 0.701 | 0.361 | 0.723 | 0.723 | 0.9 | 0.19 | 11.31 |
| P1 ResNet18+DistilBERT | API | 0.790 (0.699-0.828) | 0.783 | 0.424 | 0.682 | 0.005 | 1.9 | 0.54 | 0.50 |
| P1 ResNet18+DistilBERT | Concat | 0.786 (0.691-0.830) | 0.726 | 0.391 | 0.736 | 0.597 | 2.8 | 0.62 | 11.80 |
| P1 ResNet18+DistilBERT | Fusion | 0.770 (0.676-0.812) | 0.739 | 0.403 | 0.775 | 0.651 | 3.7 | 0.63 | 14.05 |
| P2 EfficientNet-B0+MiniLM | Image | 0.761 (0.664-0.808) | 0.745 | 0.366 | 0.761 | 0.761 | 2.4 | 0.21 | 4.34 |
| P2 EfficientNet-B0+MiniLM | API | 0.775 (0.687-0.815) | 0.771 | 0.389 | 0.531 | 0.002 | 4.0 | 0.28 | 0.40 |
| P2 EfficientNet-B0+MiniLM | Concat | 0.731 (0.641-0.779) | 0.739 | 0.360 | 0.731 | 0.731 | 6.5 | 0.35 | 4.73 |
| P2 EfficientNet-B0+MiniLM | Fusion | 0.753 (0.658-0.801) | 0.745 | 0.388 | 0.745 | 0.513 | 7.2 | 0.36 | 6.99 |
| P3 MobileNetV3+TinyBERT | Image | 0.683 (0.590-0.728) | 0.682 | 0.316 | 0.683 | 0.683 | 1.9 | 0.16 | 3.22 |
| P3 MobileNetV3+TinyBERT | API | 0.677 (0.580-0.721) | 0.675 | 0.297 | 0.527 | 0.002 | 1.6 | 0.70 | 0.17 |
| P3 MobileNetV3+TinyBERT | Concat | 0.775 (0.688-0.819) | 0.790 | 0.394 | 0.751 | 0.724 | 3.7 | 0.72 | 3.38 |
| P3 MobileNetV3+TinyBERT | Fusion | 0.739 (0.641-0.785) | 0.726 | 0.378 | 0.737 | 0.674 | 4.5 | 0.74 | 5.64 |
