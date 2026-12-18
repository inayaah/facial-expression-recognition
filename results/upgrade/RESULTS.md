| Model | PrivateTest accuracy | Macro-F1 | Model file | Smaller than original | Time per face* |
|---|---|---|---|---|---|
| Original: HOG + RBF-SVM (course project) | 62.66% | 0.596 | 131.9 MB | 1× | 14.11 ms |
| HOG + LBP + RBF-SVM | 63.40% | 0.606 | 184.7 MB | 1× | 17.34 ms |
| HOG + PCA-128 + RBF-SVM | 62.39% | 0.594 | 19.3 MB | 7× | 3.16 ms |
| HOG + LBP + linear SVM | 55.68% | 0.518 | 72 KB | 1,839× | 2.60 ms |
| HOG + linear SVM | 53.05% | 0.482 | 52 KB | 2,557× | 0.77 ms |
| Tiny CNN, float32 (3 seeds) | 71.35% ± 0.71 | 0.689 ± 0.008 | 253 KB | 521× | 1.03 ms |
| Tiny CNN, int8 (3 seeds) | 71.20% ± 0.70 | 0.687 ± 0.009 | 75 KB | 1,767× | 0.62 ms |

*Median time to classify one pre-cropped 48×48 face (features + model), single CPU thread, 200 runs, on the author's laptop. Face detection is not included.
All settings were chosen on PublicTest; PrivateTest was used once per model. CNN rows are the mean ± standard deviation of 3 training seeds (42, 7, 123).
