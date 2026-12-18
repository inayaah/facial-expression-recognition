# Facial Expression Recognition: from a 132 MB SVM to a real-time 152 KB int8 CNN

Recognises the **visible facial expression** in a photo as **angry, happy, sad or neutral**, trained on [FER-2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge) (48×48 grayscale faces, official Training / PublicTest / PrivateTest split).

The project has four parts:

1. **Original system (Sep 2026):** HOG features + RBF-SVM with a Gradio web app for uploaded or webcam photos. **62.66 %** accuracy on PrivateTest.
2. **Edge-AI upgrade (Dec 2026):** the original model is accurate enough but **132 MB**, far too large for an embedded device. Six alternatives were compared under the same protocol. A **tiny CNN quantized to 8-bit** reaches **71.2 %** with a **75 KB** model, **1,767× smaller** and about **27× faster**.
3. **Stronger model + live webcam (Dec 2026):** a slightly wider CNN (v2) with stronger augmentation and mirror-image averaging reaches **74.8 %** (+12.1 points over the original) with a **152 KB** int8 model, and a live webcam app labels every face in real time.
4. **Cleaner labels (Dec 2026):** the same network trained on [FER+](https://github.com/microsoft/FERPlus), where 10 people voted on every face (v3). Measured against those votes it reaches **85.6 %** (v2: 74.0 %), but against the original single labels it drops to 68.8 %, because the two label sets agree on only 75 % of test faces. The live app now uses v3.

<p align="center"><img src="results/upgrade/accuracy_vs_size.png" alt="Accuracy versus model size" width="680" /></p>

> **Scope.** The system classifies the expression visible in a single image. It does not measure a person's actual emotions, mood or personality.

<p align="center"><img src="docs/figures/demo.gif" alt="Demo: the live app labelling four AI-generated faces" width="400" /></p>

*Demo of the live webcam app's pipeline (face detection, v3 int8 model, smoothing) on four **AI-generated faces (no real person)**, used instead of a real webcam recording for privacy. Results are shown as they came: all four are correct. Happy (95 %), neutral (88 %) and angry (68 %) are clear; sad (53 %) is the closest call, with neutral second. With v2 the same photos gave happy 93 %, neutral 53 %, sad 74 % and angry 64 %.*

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
| Tiny CNN v3 (FER+ labels) + flip-TTA, float32 | 68.34 % ± 0.43 | 0.637 ± 0.005 | 555 KB | 238× | 3.1 ms |
| Tiny CNN v3 (FER+ labels) + flip-TTA, int8 | 68.76 % ± 0.17 | 0.643 ± 0.002 | 152 KB | 870× | 1.4 ms |

\* Median time to classify one pre-cropped 48×48 face (features + model) on one CPU thread of an Intel Core i5-14450HX laptop, 200 runs. Face detection is not included. CNN rows are the mean ± standard deviation over 3 training seeds (42, 7, 123); CNN times were measured one model at a time. v2 classifies each face and its mirror image (flip-TTA), so its time covers 2 forward passes. v3 is the same network as v2 and takes the same time. This table scores every model against the original FER-2013 labels; v3 was trained on different labels, so see [Part 4](#part-4-cleaner-labels-fer-v3) for its comparison on the FER+ labels. Full numbers are in [`results/upgrade/`](results/upgrade).

**What the comparison shows**

- **Classical features plateau at about 62–63 %.** Adding LBP texture to HOG helps by 0.7 points but makes the SVM larger, since it stores more support vectors.
- **Shrinking an SVM costs accuracy.** The RBF-SVM keeps 18,186 of the 21,005 training faces as support vectors, which explains its size. PCA cuts the file 7× without losing accuracy, but it is still 19 MB. Linear SVMs are tiny but drop to 53–56 %.
- **A small learned model wins on every axis.** A 60,660-parameter CNN is about 8.5 points more accurate than the original and fits in well under 1 MB, the typical flash size of a microcontroller.
- **8-bit quantization is almost free here.** Post-training static int8 quantization shrinks the CNN 3.4–3.7× and costs less than 0.2 points of accuracy.
- **Better training buys more than a bigger model.** v2 has about 2× the parameters of v1, but most of the 3.5-point gain comes from training: without mirror averaging, v2 int8 still scores 73.6 %. Sad remains the hardest class (F1 0.61, up from 0.50 in the original); happy reaches 0.90.
- **Label noise limits the original benchmark.** On PrivateTest, the original label matches the 10-person FER+ majority for only 75.2 % of faces, so 74.8 % is close to what any model can reach on those labels. Trained on the votes, the same network gains 11.6 points on the FER+ labels but loses 6 points on the original ones: it learns what most people see, which often differs from the single original label.

**Scored against the FER+ labels** (majority of 10 votes; the 2,815 PrivateTest faces whose majority is one of the 4 classes, with no tie):

| Model | Trained on | Original labels | FER+ labels | Macro-F1 (FER+) |
|---|---|---|---|---|
| Tiny CNN v2, float32 | original labels | **74.83 % ± 0.14** | 74.01 % ± 0.57 | 0.715 ± 0.007 |
| Tiny CNN v3, float32 | FER+ votes | 68.34 % ± 0.43 | **85.60 % ± 0.13** | **0.818 ± 0.003** |
| Tiny CNN v3, int8 | FER+ votes | 68.76 % ± 0.17 | **85.53 % ± 0.26** | **0.817 ± 0.002** |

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

**Live webcam app:** detects every face in each frame (OpenCV Haar cascade), crops it, and classifies it with an int8 CNN (v3 by default since Part 4; v2 before). Each face gets a coloured box, a label and probability bars. Predictions are smoothed over recent frames so the label does not flicker, and low-confidence faces are shown as *uncertain*. On the laptop above, one 640×480 frame (detection + classification) takes about 9 ms with two faces in view, so the webcam's frame rate is the limit. Nothing is recorded or saved.

**Pipeline for each webcam frame:**

```mermaid
flowchart LR
    A["Webcam frame<br/>640×480"] --> B["Grayscale"]
    B --> C["Face detection<br/>Haar cascade,<br/>half resolution"]
    C --> D["Square crop<br/>+10 % margin,<br/>resize to 48×48"]
    D --> E["int8 CNN, 152 KB<br/>face + mirror image<br/>(flip-TTA)"]
    E --> F["Smoothing<br/>per face over frames<br/>(EMA, α = 0.35)"]
    F --> G{"Top probability<br/>≥ 0.45?"}
    G -- yes --> H["Label + box<br/>+ probability bars"]
    G -- no --> I["Shown as<br/>uncertain"]
```

```bash
python src/live_webcam.py                    # webcam 0, v3 int8 model; press q to quit
python src/live_webcam.py --camera 1         # another camera
python src/live_webcam.py --image photo.jpg  # one still image instead of the webcam
python src/live_webcam.py --model models/upgrade/tiny_cnn_v2_int8.pt   # v2 instead
python src/live_webcam.py --model models/upgrade/tiny_cnn_int8.pt --arch v1
```

## Part 4: cleaner labels (FER+, v3)

| Script | What it does |
|---|---|
| `scripts/get_data.py --ferplus` | downloads the FER+ label file (1.6 MB) and checks its SHA-256 |
| `upgrade/tiny_cnn_v3_ferplus.py` | v3 training (3 seeds via `SEED`), int8 quantization, and scoring of v2 and v3 on both label sets |

FER-2013 was labelled by one person per face, and many labels are doubtful. [FER+](https://github.com/microsoft/FERPlus) (Barsoum et al., ICMI 2016, Microsoft, MIT licence) asked **10 people** to label every FER-2013 image again. The images and the split stay the same; only the labels change.

**Data rules (fixed before training):** a face is kept if angry, happy, sad or neutral gets more votes than every other FER+ category (surprise, disgust, fear, contempt, unknown, not a face). This keeps 23,295 training faces (the original 4-class set had 21,005). For training, the target is the vote share, so 7 sad and 3 neutral votes become 70 % sad and 30 % neutral. For testing, the label is the majority vote, and faces where two of the 4 classes tie are left out.

**v3** is the v2 network and training recipe unchanged, trained on these vote shares. The epoch was chosen on FER+ PublicTest, and PrivateTest was used once per seed, scored against both label sets.

**Results:**

- **Against the FER+ labels, v3 scores 85.5 % (int8), against 74.0 % for v2.** Every class improves: neutral F1 rises from 0.70 to 0.87, angry from 0.70 to 0.82, sad from 0.55 to 0.64 and happy from 0.91 to 0.94.
- **Against the original labels, v3 scores 68.8 %, against 74.8 % for v2.** The two label sets agree on only 75.2 % of test faces, so a model cannot match both. Against the original labels, sad F1 falls from 0.61 to 0.42 and angry and neutral fall too, while happy stays at 0.91.
- **Same size and speed:** v3 is still 152 KB in int8 and takes about 1.4 ms per face, and quantization again costs less than 0.1 points.

Because the FER+ labels come from 10 people instead of one, the live app now uses v3. On the demo faces it is much more confident on neutral and angry, and less confident on sad. The v2 model is still included.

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
python scripts/get_data.py --ferplus    # FER+ labels for v3
python upgrade/tiny_cnn_v3_ferplus.py   # needs the v2 model of the same seed
python upgrade/make_report.py
python src/live_webcam.py
```

The dataset and the large SVM models are not included in this repository; the scripts above recreate them. FER-2013 is subject to its [competition rules](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/rules).

## Limitations

- FER-2013 faces are pre-cropped and centred. Live photos are framed differently, so accuracy on webcam images can be lower than the test-set numbers. The webcam app has not been evaluated on a labelled live dataset.
- The Haar face detector misses strongly turned or tilted faces.
- The int8 timings come from a laptop CPU. Running the model on a microcontroller (for example with CMSIS-NN or TensorFlow Lite Micro) is the natural next step but has not been done yet.
- Four classes only (angry, happy, sad, neutral), as in the original project.
- The FER+ comparison leaves out faces whose majority vote is another emotion or a tie (774 of 3,589 PrivateTest faces), so it covers clearer faces than the full test set.

## Report

📄 [Full report of the original system (PDF, 30 pages)](docs/report.pdf): data, method, experiments, error analysis and the problems encountered. The report describes the September version; the upgrade above is newer.

## Licence

The code is released under the [MIT License](LICENSE). The report (`docs/report.pdf`) is © 2026 Pinky Jannatul Ferdous, all rights reserved, shared for reading only. The FER-2013 dataset and the FER+ label file are not part of this repository; `scripts/get_data.py` downloads them. FER+ labels: © Microsoft, MIT licence ([microsoft/FERPlus](https://github.com/microsoft/FERPlus)); E. Barsoum, C. Zhang, C. Canton Ferrer and Z. Zhang, "Training deep networks for facial expression recognition with crowd-sourced label distribution", ICMI 2016.

*Originally developed as a course project in the Intelligent Signal Processing course at Nanchang University (Sep 2026) and extended after the course in Dec 2026.*
