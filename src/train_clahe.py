"""
train_clahe.py

Second comparison setting: same pipeline as train.py but with CLAHE contrast
enhancement before HOG. Saves to *_clahe.joblib so the main model is untouched.

Original description: final training pipeline: HOG features + RBF-kernel SVM, C tuned on PublicTest,
calibrated with CalibratedClassifierCV (FrozenEstimator), evaluated once on PrivateTest.
"""

import pandas as pd
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
import os

DATA_PATH = "data/fer2013_filtered.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

HOG_PARAMS = dict(
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    orientations=9,
)


def pixels_to_image(pixel_string):
    pixels = np.array(pixel_string.split(), dtype=np.uint8)
    image = pixels.reshape(48, 48)
    return image


def preprocess_image(image):
    # Apply CLAHE contrast enhancement (operates on uint8 0-255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    image = clahe.apply(image)
    # Normalize to 0-1
    image = image.astype(np.float32) / 255.0
    return image


def extract_hog_features(images):
    features = []
    for img in images:
        feat = hog(img, **HOG_PARAMS)
        features.append(feat)
    return np.array(features)


def load_split(df, usage_value, label):
    subset = df[df["Usage"] == usage_value]
    print(f"  {label}: {len(subset)} images -> extracting HOG features...")
    images = [preprocess_image(pixels_to_image(p)) for p in subset["pixels"]]
    X = extract_hog_features(images)
    y = subset["emotion"].values
    return X, y


def main():
    print("Loading filtered dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Building splits and extracting HOG features (this may take a few minutes)...")
    X_train, y_train = load_split(df, "Training", "Training")
    X_public, y_public = load_split(df, "PublicTest", "PublicTest")
    X_private, y_private = load_split(df, "PrivateTest", "PrivateTest")

    print(f"\nFeature vector length: {X_train.shape[1]}")

    # Fit the scaler on Training only, then apply to the other splits
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_public_scaled = scaler.transform(X_public)
    X_private_scaled = scaler.transform(X_private)

    print("\nTuning C on PublicTest split (RBF SVM, full training data):")
    C_values = [0.5, 1, 2, 5, 10]
    best_C = None
    best_acc = -1
    best_base_model = None

    for C in C_values:
        base_clf = SVC(kernel="rbf", C=C, gamma="scale")
        base_clf.fit(X_train_scaled, y_train)
        preds = base_clf.predict(X_public_scaled)
        acc = accuracy_score(y_public, preds)
        print(f"  C={C:<7} -> PublicTest accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_C = C
            best_base_model = base_clf

    print(f"\nBest C: {best_C} (PublicTest accuracy: {best_acc:.4f})")

    # Calibrate the already-fitted SVM (sigmoid) on PublicTest to get predict_proba()
    print("\nCalibrating best base model on PublicTest (FrozenEstimator)...")
    clf = CalibratedClassifierCV(FrozenEstimator(best_base_model), method="sigmoid")
    clf.fit(X_public_scaled, y_public)

    # PrivateTest is used exactly once, for the final number
    final_preds = clf.predict(X_private_scaled)
    final_acc = accuracy_score(y_private, final_preds)
    print(f"Final PrivateTest accuracy (calibrated): {final_acc:.4f}")

    joblib.dump(clf, os.path.join(MODELS_DIR, "svm_model_clahe.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler_clahe.joblib"))
    joblib.dump(HOG_PARAMS, os.path.join(MODELS_DIR, "hog_params_clahe.joblib"))

    print(f"\nSaved model to {MODELS_DIR}/svm_model_clahe.joblib")
    print(f"Saved scaler to {MODELS_DIR}/scaler_clahe.joblib")
    print(f"Saved params to {MODELS_DIR}/hog_params_clahe.joblib")


if __name__ == "__main__":
    main()
