import pandas as pd
import numpy as np
import joblib
import os
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_PATH = "data/fer2013_filtered.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# sklearn sorts the raw labels {0,3,4,6} ascending -> angry, happy, sad, neutral
CLASS_NAMES = ["angry", "happy", "sad", "neutral"]


def pixels_to_image(pixel_string):
    pixels = np.array(pixel_string.split(), dtype=np.uint8)
    return pixels.reshape(48, 48)


def preprocess_image(image):
    image = image.astype(np.float32) / 255.0
    return image


def extract_hog_features(images, hog_params):
    features = []
    for img in images:
        feat = hog(img, **hog_params)
        features.append(feat)
    return np.array(features)


def main():
    print("Loading model, scaler, and HOG params...")
    clf = joblib.load(os.path.join(MODELS_DIR, "svm_model.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    hog_params = joblib.load(os.path.join(MODELS_DIR, "hog_params.joblib"))

    print("Loading PrivateTest data...")
    df = pd.read_csv(DATA_PATH)
    subset = df[df["Usage"] == "PrivateTest"]

    print(f"Extracting HOG features for {len(subset)} PrivateTest images...")
    images = [preprocess_image(pixels_to_image(p)) for p in subset["pixels"]]
    X = extract_hog_features(images, hog_params)
    y_true = subset["emotion"].values

    X_scaled = scaler.transform(X)

    print("Running predictions...")
    y_pred = clf.predict(X_scaled)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\nPrivateTest Accuracy: {acc:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}\n")

    print("Per-class report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(y_true, y_pred)

    with open(os.path.join(RESULTS_DIR, "confusion_matrix.txt"), "w") as f:
        f.write("Confusion Matrix (rows=actual, cols=predicted)\n")
        f.write(f"Classes: {CLASS_NAMES}\n\n")
        f.write(str(cm))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (Accuracy: {acc:.2%})")

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    print(f"\nSaved confusion matrix plot to {RESULTS_DIR}/confusion_matrix.png")
    print(f"Saved confusion matrix text to {RESULTS_DIR}/confusion_matrix.txt")


if __name__ == "__main__":
    main()
