"""
load_fer2013.py

Loads data/fer2013.csv, filters it down to 4 emotion classes
(Angry, Happy, Sad, Neutral), remaps their labels to 0-3, and
saves a few sample images per class to results/ so you can
visually confirm everything worked.

Keeps the original Training / PublicTest / PrivateTest split.
"""

import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

# ---- Config ----
CSV_PATH = Path("data/fer2013.csv")
RESULTS_DIR = Path("results")
SAMPLES_PER_CLASS = 5
IMG_SIZE = 48

# Original FER2013 label -> name
ORIGINAL_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# The 4 classes we want to keep, and their new label (0-3)
KEEP_CLASSES = {
    0: ("Angry", 0),
    3: ("Happy", 1),
    4: ("Sad", 2),
    6: ("Neutral", 3),
}


def load_and_filter(csv_path: Path) -> pd.DataFrame:
    """Load the full fer2013.csv and filter down to 4 classes."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} total rows.")

    # Keep only rows whose original emotion label is one we want
    df = df[df["emotion"].isin(KEEP_CLASSES.keys())].copy()

    # Remap old label -> new label (0-3) and add a readable name column
    df["label"] = df["emotion"].map(lambda e: KEEP_CLASSES[e][1])
    df["emotion_name"] = df["emotion"].map(lambda e: KEEP_CLASSES[e][0])

    print(f"Filtered to {len(df)} rows across 4 classes.")
    print(df.groupby(["Usage", "emotion_name"]).size())

    return df


def pixels_to_image(pixel_string: str) -> Image.Image:
    """Convert a space-separated pixel string into a PIL grayscale image."""
    pixels = np.array(pixel_string.split(), dtype=np.uint8)
    return Image.fromarray(pixels.reshape(IMG_SIZE, IMG_SIZE), mode="L")


def save_sample_images(df: pd.DataFrame, out_dir: Path, n_per_class: int = 5):
    """Save a handful of sample images per class for a visual sanity check."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for _, (name, new_label) in KEEP_CLASSES.items():
        class_df = df[df["label"] == new_label].head(n_per_class)
        for i, (_, row) in enumerate(class_df.iterrows()):
            img = pixels_to_image(row["pixels"])
            out_path = out_dir / f"{name}_{i}.png"
            img.save(out_path)
        print(f"Saved {len(class_df)} sample images for class '{name}'")


def main():
    df = load_and_filter(CSV_PATH)

    # Save the filtered dataset for later stages (training script etc.)
    filtered_path = CSV_PATH.parent / "fer2013_filtered.csv"
    df.to_csv(filtered_path, index=False)
    print(f"Saved filtered dataset to {filtered_path}")

    # Save sample images so you can eyeball that labels/pixels are correct
    save_sample_images(df, RESULTS_DIR, SAMPLES_PER_CLASS)

    print("\nDone. Check the 'results/' folder for sample images per class.")


if __name__ == "__main__":
    main()
