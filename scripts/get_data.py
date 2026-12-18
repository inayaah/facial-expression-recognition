"""
Build data/fer2013.csv (columns: emotion, pixels, Usage) without a Kaggle account.

Downloads the FER-2013 copy on Hugging Face that keeps the official
Training / PublicTest / PrivateTest split
(Aaryan333/fer2013_train_publicTest_privateTest, ~133 MB of parquet files),
checks the files against their published SHA-256 hashes, and writes the
original Kaggle CSV format. Images are stored there as RGB with three equal
channels; they are converted back to 8-bit grayscale without any change.

If you have the original Kaggle file, just put it at data/fer2013.csv instead.

    python scripts/get_data.py            # FER-2013 images and original labels
    python scripts/get_data.py --ferplus  # also the FER+ labels used by v3

--ferplus downloads fer2013new.csv (1.6 MB) from Microsoft's FER+ repository
(github.com/microsoft/FERPlus, MIT licence) to data/ferplus/ and checks its SHA-256.
"""

import hashlib
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE = ("https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest"
        "/resolve/main/data/")
FILES = {
    "Training": ("train-00000-of-00001-5eab84e1c6a2fc27.parquet",
                 "b1c4bee933d41947d7d67648a54f3877de9365703f40117e0d59495c8eb6647a"),
    "PublicTest": ("publicTest-00000-of-00001-f41bb7384b8aad6e.parquet",
                   "e9efe94c45b5af29ec2825abb8f0bf3583450edb915b2c6ab6d5566afbffc5a1"),
    "PrivateTest": ("privateTest-00000-of-00001-4b8a0715cf1b7560.parquet",
                    "e0b74317d8d3defc79961a297a651e23ee8b0785669484a258e7a389be1fcea0"),
}
FERPLUS_URL = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"
FERPLUS_SHA256 = "9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c"
DATA = Path("data")
RAW = DATA / "raw_parquet"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_ferplus():
    path = DATA / "ferplus" / "fer2013new.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Downloading fer2013new.csv (FER+ labels) ...")
        urllib.request.urlretrieve(FERPLUS_URL, path)
    if sha256(path) != FERPLUS_SHA256:
        raise SystemExit(f"Checksum mismatch for {path}; delete it and run again.")
    print(f"FER+ labels ready at {path}")


def main():
    if "--ferplus" in sys.argv:
        get_ferplus()
    if (DATA / "fer2013.csv").exists():
        print(f"{DATA / 'fer2013.csv'} already exists; skipping the image download.")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for usage, (name, digest) in FILES.items():
        path = RAW / name
        if not path.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(BASE + name, path)
        if sha256(path) != digest:
            raise SystemExit(f"Checksum mismatch for {name}; delete it and run again.")
        df = pd.read_parquet(path)
        for label, img in zip(df["label"], df["image"]):
            gray = np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("L"), dtype=np.uint8)
            rows.append((int(label), " ".join(map(str, gray.ravel())), usage))
        print(f"{usage}: {len(df)} images")
    out = pd.DataFrame(rows, columns=["emotion", "pixels", "Usage"])
    out.to_csv(DATA / "fer2013.csv", index=False)
    print(f"Wrote {DATA / 'fer2013.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
