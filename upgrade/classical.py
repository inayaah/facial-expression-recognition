"""
Classical (non-deep) experiments for the edge-AI upgrade.

  baseline      original course model: HOG + RBF-SVM (C=2), calibrated
  linear_hog    HOG + linear SVM (+ horizontal-flip augmentation)
  linear_hoglbp HOG + LBP + linear SVM (+ flip)
  pca_rbf       HOG -> PCA (64/128 dims) -> RBF-SVM
  rbf_hoglbp    HOG + LBP -> RBF-SVM

Every choice (C, PCA size, flip on/off) is made on PublicTest only.
PrivateTest is used once per experiment, for the reported numbers.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from common import (MODELS, ROOT, SEED, cached_features, features, file_size,
                    load_images, median_latency_ms, save_result, scores)


def data(kind, flip):
    imgs = load_images()
    Xtr = cached_features("Training", imgs["Training"][0], kind)
    ytr = imgs["Training"][1]
    if flip:
        Xtr = np.vstack([Xtr, cached_features("Training", imgs["Training"][0], kind, flipped=True)])
        ytr = np.concatenate([ytr, ytr])
    Xpub = cached_features("PublicTest", imgs["PublicTest"][0], kind)
    Xpri = cached_features("PrivateTest", imgs["PrivateTest"][0], kind)
    return imgs, Xtr, ytr, Xpub, imgs["PublicTest"][1], Xpri, imgs["PrivateTest"][1]


def finish(name, desc, model_path, pipeline, kind, imgs, Xpri, ypri, tuning, train_s):
    pred = pipeline_predict(pipeline, Xpri)
    def one(img):
        return pipeline_predict(pipeline, features(img[None], kind))[0]
    result = dict(
        description=desc,
        tuning_on_publictest=tuning,
        private=scores(ypri, pred),
        size_bytes=file_size(model_path),
        latency_ms=median_latency_ms(one, imgs["PrivateTest"][0]),
        train_seconds=round(train_s, 1),
    )
    save_result(name, result)


def pipeline_predict(p, X):
    X = p["scaler"].transform(X)
    if p.get("pca") is not None:
        X = p["pca"].transform(X)
    return p["clf"].predict(X)


def run_linear(name, kind):
    best = None
    tuning = []
    for flip in (False, True):
        imgs, Xtr, ytr, Xpub, ypub, Xpri, ypri = data(kind, flip)
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xpub_s = scaler.transform(Xtr), scaler.transform(Xpub)
        for C in (0.001, 0.003, 0.01, 0.03, 0.1):
            t = time.time()
            clf = LinearSVC(C=C, dual=False, max_iter=5000, random_state=SEED).fit(Xtr_s, ytr)
            acc = float((clf.predict(Xpub_s) == ypub).mean())
            tuning.append(dict(flip=flip, C=C, public_acc=round(acc, 4)))
            print(f"  {name} flip={flip} C={C}: public {acc:.4f}")
            if best is None or acc > best[0]:
                best = (acc, flip, C, scaler, clf, time.time() - t)
    acc, flip, C, scaler, clf, train_s = best
    imgs, _, _, _, _, Xpri, ypri = data(kind, flip)
    pipe = dict(scaler=scaler, pca=None, clf=clf)
    path = MODELS / f"{name}.joblib"
    joblib.dump(pipe, path)
    desc = f"{kind.upper()} + linear SVM (C={C}, flip augmentation={'on' if flip else 'off'})"
    finish(name, desc, path, pipe, kind, imgs, Xpri, ypri, tuning, train_s)


def run_rbf(name, kind, pca_dims=(None,), Cs=(2, 5)):
    imgs, Xtr, ytr, Xpub, ypub, Xpri, ypri = data(kind, flip=False)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xpub_s = scaler.transform(Xtr), scaler.transform(Xpub)
    best, tuning = None, []
    for k in pca_dims:
        pca = PCA(n_components=k, random_state=SEED).fit(Xtr_s) if k else None
        A = pca.transform(Xtr_s) if pca else Xtr_s
        B = pca.transform(Xpub_s) if pca else Xpub_s
        for C in Cs:
            t = time.time()
            clf = SVC(kernel="rbf", C=C, gamma="scale").fit(A, ytr)
            acc = float((clf.predict(B) == ypub).mean())
            tuning.append(dict(pca_dims=k, C=C, public_acc=round(acc, 4), n_support=int(clf.n_support_.sum())))
            print(f"  {name} pca={k} C={C}: public {acc:.4f} SVs={clf.n_support_.sum()} ({time.time()-t:.0f}s)")
            if best is None or acc > best[0]:
                best = (acc, k, C, pca, clf, time.time() - t)
    acc, k, C, pca, clf, train_s = best
    pipe = dict(scaler=scaler, pca=pca, clf=clf)
    path = MODELS / f"{name}.joblib"
    joblib.dump(pipe, path)
    desc = f"{kind.upper()}{f' -> PCA {k}' if k else ''} + RBF SVM (C={C}, {int(clf.n_support_.sum())} support vectors)"
    finish(name, desc, path, pipe, kind, imgs, Xpri, ypri, tuning, train_s)


def run_baseline():
    imgs = load_images()
    clf = joblib.load(ROOT / "models" / "svm_model.joblib")
    scaler = joblib.load(ROOT / "models" / "scaler.joblib")
    Xpri = cached_features("PrivateTest", imgs["PrivateTest"][0], "hog")
    labels = np.array([0, 3, 4, 6])
    pred = np.searchsorted(labels, clf.predict(scaler.transform(Xpri)))
    def one(img):
        return clf.predict(scaler.transform(features(img[None], "hog")))[0]
    result = dict(
        description="Original course model: HOG + RBF SVM (C=2, 18,186 support vectors), sigmoid-calibrated",
        tuning_on_publictest="C in {0.5,1,2,5,10} -> 2 (PublicTest 0.6297)",
        private=scores(imgs["PrivateTest"][1], pred),
        size_bytes=file_size(ROOT / "models" / "svm_model.joblib", ROOT / "models" / "scaler.joblib"),
        latency_ms=median_latency_ms(one, imgs["PrivateTest"][0]),
        train_seconds=None,
    )
    save_result("baseline", result)


if __name__ == "__main__":
    which = sys.argv[1:] or ["baseline", "linear_hog", "linear_hoglbp", "pca_rbf", "rbf_hoglbp"]
    for w in which:
        print(f"\n=== {w} ===", flush=True)
        if w == "baseline":
            run_baseline()
        elif w == "linear_hog":
            run_linear(w, "hog")
        elif w == "linear_hoglbp":
            run_linear(w, "hog+lbp")
        elif w == "pca_rbf":
            run_rbf(w, "hog", pca_dims=(64, 128), Cs=(2, 5))
        elif w == "rbf_hoglbp":
            run_rbf(w, "hog+lbp", Cs=(2, 5))
