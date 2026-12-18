"""Collect results/upgrade/*.json into a Markdown table and an accuracy-vs-size chart."""

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "results" / "upgrade"
R = {p.stem: json.loads(p.read_text()) for p in OUT.glob("*.json")}

ROWS = [
    ("baseline", "Original: HOG + RBF-SVM (course project)"),
    ("rbf_hoglbp", "HOG + LBP + RBF-SVM"),
    ("pca_rbf", "HOG + PCA-128 + RBF-SVM"),
    ("linear_hoglbp", "HOG + LBP + linear SVM"),
    ("linear_hog", "HOG + linear SVM"),
    ("tiny_cnn_fp32", "Tiny CNN, float32 (3 seeds)"),
    ("tiny_cnn_int8", "Tiny CNN, int8 (3 seeds)"),
    ("tiny_cnn_v2_fp32", "Tiny CNN v2 + flip-TTA, float32 (3 seeds)"),
    ("tiny_cnn_v2_int8", "Tiny CNN v2 + flip-TTA, int8 (3 seeds)"),
]


def agg(key):
    runs = [R[k] for k in (key, f"{key}_seed7", f"{key}_seed123") if k in R]
    acc = [r["private"]["accuracy"] * 100 for r in runs]
    f1 = [r["private"]["macro_f1"] for r in runs]
    return dict(acc=st.mean(acc), acc_sd=st.stdev(acc) if len(acc) > 1 else None,
                f1=st.mean(f1), f1_sd=st.stdev(f1) if len(f1) > 1 else None,
                size=st.mean(r["size_bytes"] for r in runs) / 1e6,
                lat=st.median(r["latency_ms"] for r in runs), n=len(runs))


base = agg("baseline")
lines = ["| Model | PrivateTest accuracy | Macro-F1 | Model file | Smaller than original | Time per face* |",
         "|---|---|---|---|---|---|"]
points = []
for key, label in ROWS:
    a = agg(key)
    acc = f"{a['acc']:.2f}%" + (f" ± {a['acc_sd']:.2f}" if a["acc_sd"] else "")
    f1 = f"{a['f1']:.3f}" + (f" ± {a['f1_sd']:.3f}" if a["f1_sd"] else "")
    size = f"{a['size']*1000:.0f} KB" if a["size"] < 1 else f"{a['size']:.1f} MB"
    ratio = base["size"] / a["size"]
    lines.append(f"| {label} | {acc} | {f1} | {size} | {ratio:,.0f}× | {a['lat']:.2f} ms |")
    points.append((label, a["size"], a["acc"], key))

note = ("\n*Median time to classify one pre-cropped 48×48 face (features + model), "
        "single CPU thread, 200 runs, on the author's laptop. Face detection is not included.\n"
        "All settings were chosen on PublicTest; PrivateTest was used once per model. "
        "CNN rows are the mean ± standard deviation of 3 training seeds (42, 7, 123).\n"
        "v2 rows average each face with its mirror image (flip-TTA), so their time covers 2 forward passes. "
        "CNN times were re-measured one model at a time (upgrade/retime_cnn.py).\n")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
print("\n".join(lines) + note)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for label, size, acc, key in points:
    color = "#d62728" if key.startswith("tiny_cnn") else ("#555555" if key == "baseline" else "#1f77b4")
    ax.scatter(size, acc, s=70, color=color, zorder=3)
    off = {"baseline": (4, -16), "pca_rbf": (-40, 10), "rbf_hoglbp": (-60, 9),
           "tiny_cnn_fp32": (8, -12), "tiny_cnn_int8": (-20, 9),
           "tiny_cnn_v2_fp32": (8, -12), "tiny_cnn_v2_int8": (-20, 9)}.get(key, (6, 4))
    ax.annotate(label.replace(" (3 seeds)", "").replace(" + flip-TTA", "").replace(" (course project)", " (original)").replace("Original: ", ""),
                (size, acc), textcoords="offset points", xytext=off, fontsize=8,
                ha="right" if key == "baseline" else "left")
ax.set_xscale("log")
ax.set_xlabel("Model file size (MB, log scale)")
ax.set_ylabel("PrivateTest accuracy (%)")
ax.set_ylim(51.5, 77.5)
ax.set_title("Accuracy vs model size (4-class FER-2013)")
ax.axvline(1.0, color="#999999", ls="--", lw=1)
ax.text(1.05, ax.get_ylim()[0] + 0.5, "≈1 MB: typical MCU flash", fontsize=8, color="#666666")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "accuracy_vs_size.png", dpi=160)
print("saved", OUT / "accuracy_vs_size.png")
