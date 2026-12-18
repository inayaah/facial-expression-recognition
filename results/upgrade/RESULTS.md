| Model | PrivateTest accuracy | Macro-F1 | Model file | Smaller than original | Time per face* |
|---|---|---|---|---|---|
| Original: HOG + RBF-SVM (course project) | 62.66% | 0.596 | 131.9 MB | 1× | 14.11 ms |
| HOG + LBP + RBF-SVM | 63.40% | 0.606 | 184.7 MB | 1× | 17.34 ms |
| HOG + PCA-128 + RBF-SVM | 62.39% | 0.594 | 19.3 MB | 7× | 3.16 ms |
| HOG + LBP + linear SVM | 55.68% | 0.518 | 72 KB | 1,839× | 2.60 ms |
| HOG + linear SVM | 53.05% | 0.482 | 52 KB | 2,557× | 0.77 ms |
| Tiny CNN, float32 (3 seeds) | 71.35% ± 0.71 | 0.689 ± 0.008 | 253 KB | 521× | 0.85 ms |
| Tiny CNN, int8 (3 seeds) | 71.20% ± 0.70 | 0.687 ± 0.009 | 75 KB | 1,767× | 0.53 ms |
| Tiny CNN v2 + flip-TTA, float32 (3 seeds) | 74.83% ± 0.14 | 0.727 ± 0.001 | 555 KB | 238× | 3.12 ms |
| Tiny CNN v2 + flip-TTA, int8 (3 seeds) | 74.76% ± 0.22 | 0.725 ± 0.002 | 152 KB | 870× | 1.35 ms |
| Tiny CNN v3 (FER+ labels) + flip-TTA, float32 (3 seeds) | 68.34% ± 0.43 | 0.637 ± 0.005 | 555 KB | 238× | 3.12 ms |
| Tiny CNN v3 (FER+ labels) + flip-TTA, int8 (3 seeds) | 68.76% ± 0.17 | 0.643 ± 0.002 | 152 KB | 870× | 1.35 ms |

*Median time to classify one pre-cropped 48×48 face (features + model), single CPU thread, 200 runs, on the author's laptop. Face detection is not included.
All settings were chosen on PublicTest; PrivateTest was used once per model. CNN rows are the mean ± standard deviation of 3 training seeds (42, 7, 123).
v2 rows average each face with its mirror image (flip-TTA), so their time covers 2 forward passes. CNN times were re-measured one model at a time (upgrade/retime_cnn.py). v3 is the same network as v2, so it takes the same time.

## FER+ labels (10 annotators per face)

PrivateTest faces whose FER+ majority vote is angry, happy, sad or neutral (2,815 faces, ties removed).

| Model | Trained on | Accuracy, original labels | Accuracy, FER+ labels | Macro-F1, FER+ labels |
|---|---|---|---|---|
| Tiny CNN v2, float32 | original labels | 74.83% ± 0.14 | 74.01% ± 0.57 | 0.715 ± 0.007 |
| Tiny CNN v3, float32 | FER+ votes | 68.34% ± 0.43 | 85.60% ± 0.13 | 0.818 ± 0.003 |
| Tiny CNN v3, int8 | FER+ votes | 68.76% ± 0.17 | 85.53% ± 0.26 | 0.817 ± 0.002 |

On PrivateTest the original label and the FER+ majority agree on only 75.2% of faces, which limits how well any model can score on both.
