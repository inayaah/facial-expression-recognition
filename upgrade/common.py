"""
Shared helpers for the edge-AI upgrade experiments.

Protocol (same as the original course project):
- fit on Training, choose every setting on PublicTest,
- evaluate each final model exactly once on PrivateTest.

Model size = size of the saved model file(s) on disk.
Latency    = median time to classify ONE pre-cropped 48x48 face
             (feature extraction + prediction), single thread, 200 runs.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "fer2013_filtered.csv"
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "results" / "upgrade"
MODELS = ROOT / "models" / "upgrade"
for d in (CACHE, OUT, MODELS):
    d.mkdir(parents=True, exist_ok=True)

LABELS = [0, 3, 4, 6]                      # original FER-2013 codes
NAMES = ["angry", "happy", "sad", "neutral"]
HOG_PARAMS = dict(pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9)
SEED = 42


def load_images():
    """Return dict split -> (images uint8 [N,48,48], labels 0..3)."""
    cache = CACHE / "images.npz"
    if cache.exists():
        z = np.load(cache)
        return {s: (z[f"{s}_x"], z[f"{s}_y"]) for s in ("Training", "PublicTest", "PrivateTest")}
    df = pd.read_csv(DATA_CSV)
    out, arrays = {}, {}
    for s in ("Training", "PublicTest", "PrivateTest"):
        sub = df[df["Usage"] == s]
        x = np.stack([np.array(p.split(), dtype=np.uint8).reshape(48, 48) for p in sub["pixels"]])
        y = np.array([LABELS.index(e) for e in sub["emotion"]], dtype=np.int64)
        out[s] = (x, y)
        arrays[f"{s}_x"], arrays[f"{s}_y"] = x, y
    np.savez_compressed(cache, **arrays)
    return out


def hog_feat(img_u8):
    return hog(img_u8.astype(np.float32) / 255.0, **HOG_PARAMS)


def lbp_feat(img_u8, grid=6):
    """Uniform LBP (P=8, R=1) histograms on a grid x grid layout -> grid*grid*10 dims."""
    lbp = local_binary_pattern(img_u8, P=8, R=1, method="uniform")
    step = 48 // grid
    hists = []
    for i in range(grid):
        for j in range(grid):
            cell = lbp[i * step:(i + 1) * step, j * step:(j + 1) * step]
            h, _ = np.histogram(cell, bins=10, range=(0, 10))
            hists.append(h / cell.size)
    return np.concatenate(hists)


def features(images, kind):
    if kind == "hog":
        return np.stack([hog_feat(im) for im in images])
    if kind == "hog+lbp":
        return np.stack([np.concatenate([hog_feat(im), lbp_feat(im)]) for im in images])
    raise ValueError(kind)


def cached_features(split, images, kind, flipped=False):
    name = f"{split}_{kind.replace('+', '_')}{'_flip' if flipped else ''}.npy"
    path = CACHE / name
    if path.exists():
        return np.load(path)
    imgs = images[:, :, ::-1] if flipped else images
    f = features(imgs, kind).astype(np.float32)
    np.save(path, f)
    return f


def scores(y_true, y_pred):
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro")),
        per_class_f1={n: float(v) for n, v in zip(NAMES, f1_score(y_true, y_pred, average=None))},
    )


def file_size(*paths):
    return int(sum(os.path.getsize(p) for p in paths))


def median_latency_ms(predict_one, images, n=200):
    """predict_one(img_u8) -> label. Median wall time over n single-image calls."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(images), size=n, replace=False)
    for i in idx[:10]:                                       # warm-up
        predict_one(images[i])
    times = []
    for i in idx:
        t = time.perf_counter()
        predict_one(images[i])
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def save_result(name, result):
    # one file per experiment, so parallel runs never overwrite each other
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"[saved] {name}: acc={result['private']['accuracy']:.4f} "
          f"macroF1={result['private']['macro_f1']:.4f} "
          f"size={result['size_bytes']/1e6:.3f} MB latency={result['latency_ms']:.2f} ms")
