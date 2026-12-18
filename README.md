# Facial Expression Recognition: from a 132 MB SVM to a real-time 152 KB int8 CNN

Recognises the **visible facial expression** in a photo as **angry, happy, sad or neutral**, trained on [FER-2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge) (48×48 grayscale faces, official Training / PublicTest / PrivateTest split).

The project has three parts:

1. **Original system (Sep 2026):** HOG features + RBF-SVM with a Gradio web app for uploaded or webcam photos. **62.66 %** accuracy on PrivateTest.
2. **Edge-AI upgrade (Dec 2026):** the original model is accurate enough but **132 MB**, far too large for an embedded device. Six alternatives were compared under the same protocol. A **tiny CNN quantized to 8-bit** reaches **71.2 %** with a **75 KB** model, **1,767× smaller** and about **27× faster**.
3. **Stronger model + live webcam (Dec 2026):** a slightly wider CNN (v2) with stronger augmentation and mirror-image averaging reaches **74.8 %** (+12.1 points over the original) with a **152 KB** int8 model, and a live webcam app labels every face in real time.

<p align="center"><img src="results/upgrade/accuracy_vs_size.png" alt="Accuracy versus model size" width="680" /></p>

> **Scope.** The system classifies the expression visible in a single image. It does not measure a person's actual emotions, mood or personality.

<p align="center"><img src="docs/figures/demo.gif" alt="Demo: the live app labelling four AI-generated faces" width="400" /></p>

*Demo of the live webcam app's pipeline (face detection, v2 int8 model, smoothing) on four **AI-generated faces (no real person)**, used instead of a real webcam recording for privacy. Results are shown as they came: all four are correct. Happy (93 %) and sad (81 %) are confident; neutral (52 %) and angry (54 %, with sad close at 41 %) are closer calls, matching the confusions seen on the test set.*

## Results

All settings were chosen on **PublicTest**; **PrivateTest** was used once per final model.

| Model | PrivateTest accuracy | Macro-F1 | Model file | Smaller than original | Time per face* |
|---|---|---|---|---|---|
| **Original:** HOG + RBF-SVM (C = 2) | 62.66 % | 0.596 | 131.9 MB | 1× | 14.1 ms |
| HOG + LBP + RBF-SVM | 63.40 % | 0.606 | 184.7 MB | — | 17.3 ms |
| HOG + PCA-128 + RBF-SVM | 62.39 % | 0.594 | 19.3 MB | 7× | 3.2 ms |
| HOG + LBP + linear SVM | 55.68 % | 0.518 | 72 KB | 1,839× | 2.6 ms |
| HOG + linear SVM | 53.05 % | 0.482 | 52 KB | 2,557× | 0.8 ms |
| Tiny CNN, float32 | 71.35 % ± 0.71 | 0.689 ± 0.008 | 253 KB | 521× | 0.9 ms |
| Tiny CNN, int8 | 71.20 % ± 0.70 | 0.687 ± 0.009 | **75 KB** | **1,767×** | **0.5 ms** |
| **Tiny CNN v2 + flip-TTA, float32** | **74.83 % ± 0.14** | **0.727 ± 0.001** | 555 KB | 238× | 3.1 ms |
| **Tiny CNN v2 + flip-TTA, int8** | **74.76 % ± 0.22** | **0.725 ± 0.002** | **152 KB** | **870×** | **1.4 ms** |

\* Median time to classify one pre-cropped 48×48 face (features + model) on one CPU thread of an Intel Core i5-14450HX laptop, 200 runs. Face detection is not included. CNN rows are the mean ± standard deviation over 3 training seeds (42, 7, 123); CNN times were measured one model at a time. v2 classifies each face and its mirror image (flip-TTA), so its time covers 2 forward passes. Full numbers are in [`results/upgrade/`](results/upgrade).

**What the comparison shows**

- **Classical features plateau at about 62–63 %.** Adding LBP texture to HOG helps by 0.7 points but makes the SVM larger, since it stores more support vectors.
- **Shrinking an SVM costs accuracy.** The RBF-SVM keeps 18,186 of the 21,005 training faces as support vectors, which explains its size. PCA cuts the file 7× without losing accuracy, but it is still 19 MB. Linear SVMs are tiny but drop to 53–56 %.
- **A small learned model wins on every axis.** A 60,660-parameter CNN is about 8.5 points more accurate than the original and fits in well under 1 MB, the typical flash size of a microcontroller.
- **8-bit quantization is almost free here.** Post-training static int8 quantization shrinks the CNN 3.4–3.7× and costs less than 0.2 points of accuracy.
- **Better training buys more than a bigger model.** v2 has about 2× the parameters of v1, but most of the 3.5-point gain comes from training: without mirror averaging, v2 int8 still scores 73.6 %. Sad remains the hardest class (F1 0.61, up from 0.50 in the original); happy reaches 0.90.

## Part 1: original system (HOG + SVM)

| Stage | What it does |
|---|---|
| `src/load_fer2013.py` | keeps the 4 classes, keeps the official split, saves sample images |
| `src/train.py` | HOG (8×8 cells, 2×2 blocks, 9 bins → 900 features) → standardisation → RBF-SVM; C tuned on PublicTest; sigmoid calibration for confidence scores |
| `src/train_clahe.py` | the same with CLAHE contrast enhancement (comparison setting: 61.93 %, so not adopted) |
| `src/evaluate.py` | PrivateTest accuracy, macro-F1, per-class report, confusion matrix |
| `src/app.py` | Gradio app: upload or webcam photo → Haar face detection → crop → 48×48 → prediction with confidence and processing time |

The pipeline was re-run from scratch in December 2026 and **reproduced the original numbers exactly** (PublicTest 62.97 %, PrivateTest 62.66 %, macro-F1 0.596; see [`results/original/`](results/original)).

| Per-class F1 | Confusion matrix |
|---|---|
| <img src="docs/figures/fig_per_class_f1.png" width="380" /> | <img src="results/original/confusion_matrix.png" width="340" /> |

Happy is the easiest class (F1 0.78). Sad, angry and neutral are often confused with each other.

<img src="docs/figures/app_screenshot_anonymised.png" alt="Gradio app (face pixelated for privacy)" width="420" />

*The Gradio app. The test photo is pixelated here for privacy.*

## Part 2: edge-AI upgrade

| Script | What it does |
|---|---|
| `upgrade/common.py` | shared data loading, features (HOG, uniform LBP), metrics, size and latency measurement |
| `upgrade/classical.py` | the original baseline, linear SVMs (with and without horizontal-flip augmentation), PCA + RBF-SVM, HOG + LBP + RBF-SVM |
| `upgrade/tiny_cnn.py` | tiny CNN training and post-training static int8 quantization |
| `upgrade/make_report.py` | builds the results table and the accuracy-vs-size chart |

**Tiny CNN:** 4 blocks of 3×3 convolution + batch norm + ReLU (16-32-64-64 channels), max pooling, global average pooling and one linear layer, for **60,660 parameters**. It is trained for 30 epochs with AdamW, a one-cycle learning rate and random flips and shifts; the epoch with the best PublicTest accuracy is kept. It is then quantized to int8 (PyTorch eager mode, `fbgemm`, calibrated on 1,000 training images). The trained models are in [`models/upgrade/`](models/upgrade).

## Part 3: stronger model (v2) and live webcam

| Script | What it does |
|---|---|
| `upgrade/tiny_cnn_v2.py` | v2 training (3 seeds via `SEED`) and int8 quantization |
| `upgrade/retime_cnn.py` | re-measures every CNN's latency one model at a time |
| `src/live_webcam.py` | real-time webcam app |

**Tiny CNN v2:** the same 4-block design, wider (24-48-96-96 channels, **135,916 parameters**). Training is longer (60 epochs) with stronger augmentation: flips, small rotations (±10°) and shifts, brightness and contrast changes, and random erasing of a patch. It also uses label smoothing (0.1). At test time each face is classified together with its mirror image and the two predictions are averaged (flip-TTA). As before, the epoch was chosen on PublicTest and PrivateTest was used once per seed.

**Live webcam app:** detects every face in each frame (OpenCV Haar cascade), crops it, and classifies it with the v2 int8 model. Each face gets a coloured box, a label and probability bars. Predictions are smoothed over recent frames so the label does not flicker, and low-confidence faces are shown as *uncertain*. On the laptop above, one 640×480 frame (detection + classification) takes about 9 ms with two faces in view, so the webcam's frame rate is the limit. Nothing is recorded or saved.

```bash
python src/live_webcam.py                    # webcam 0, v2 int8 model; press q to quit
python src/live_webcam.py --camera 1         # another camera
python src/live_webcam.py --image photo.jpg  # one still image instead of the webcam
python src/live_webcam.py --model models/upgrade/tiny_cnn_int8.pt --arch v1
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# 1. Data: put the Kaggle file at data/fer2013.csv, or build it from a public mirror:
python scripts/get_data.py

# 2. Original system
python src/load_fer2013.py
python src/train.py                     # about 1 hour on a laptop CPU; creates the 132 MB model
python src/evaluate.py
python src/app.py                       # http://127.0.0.1:7860

# 3. Upgrade (needs PyTorch: pip install -r requirements-upgrade.txt)
python upgrade/classical.py
python upgrade/tiny_cnn.py              # set SEED=7 or SEED=123 for the other runs
python upgrade/tiny_cnn_v2.py           # about 75 minutes per seed on a laptop CPU
python upgrade/make_report.py
python src/live_webcam.py
```

The dataset and the large SVM models are not included in this repository; the scripts above recreate them. FER-2013 is subject to its [competition rules](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/rules).

## Limitations

- FER-2013 faces are pre-cropped and centred. Live photos are framed differently, so accuracy on webcam images can be lower than the test-set numbers. The webcam app has not been evaluated on a labelled live dataset.
- The Haar face detector misses strongly turned or tilted faces.
- The int8 timings come from a laptop CPU. Running the model on a microcontroller (for example with CMSIS-NN or TensorFlow Lite Micro) is the natural next step but has not been done yet.
- Four classes only (angry, happy, sad, neutral), as in the original project.

## Report

📄 [Full report of the original system (PDF, 30 pages)](docs/report.pdf): data, method, experiments, error analysis and the problems encountered. The report describes the September version; the upgrade above is newer.

## Licence

The code is released under the [MIT License](LICENSE). The report (`docs/report.pdf`) is © 2026 Pinky Jannatul Ferdous, all rights reserved, shared for reading only. The FER-2013 dataset is not part of this repository.

*Originally developed as a course project in the Intelligent Signal Processing course at Nanchang University (Sep 2026) and extended after the course in Dec 2026.*
