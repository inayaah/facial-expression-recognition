"""Re-measure CNN latency one model at a time on an otherwise idle machine.

Training runs for different seeds ran in parallel, so the latencies they recorded
were slowed down by each other. This script times every saved CNN again,
sequentially, with one CPU thread, and overwrites `latency_ms` in its result JSON.
v1 is timed as one forward pass; v2 and v3 (same network as v2) as flip-TTA
(one batch of 2), as they are used. Pass model stems to re-time only those,
for example `python retime_cnn.py tiny_cnn_v3`.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import MODELS, OUT, load_images, median_latency_ms  # noqa: E402
from live_webcam import load_model  # noqa: E402


def one_image_fn(model, tta):
    @torch.inference_mode()
    def one(img):
        x = torch.from_numpy(img).float().div(255).view(1, 1, 48, 48)
        if tta:
            x = torch.cat([x, x.flip(-1)])
        return model(x).mean(0).argmax().item()
    return one


def main():
    torch.set_num_threads(1)
    xpri = load_images()["PrivateTest"][0]
    models = (("v1", "tiny_cnn"), ("v2", "tiny_cnn_v2"), ("v2", "tiny_cnn_v3"))
    only = sys.argv[1:]
    for arch, stem in models:
        if only and stem not in only:
            continue
        for kind in ("fp32", "int8"):
            for tag in ("", "_seed7", "_seed123"):
                name = f"{stem}_{kind}{tag}"
                if not (MODELS / f"{name}.pt").exists():
                    continue                     # seed 7/123 models are not in the repository
                model = load_model(MODELS / f"{name}.pt", arch, kind == "int8")
                ms = median_latency_ms(one_image_fn(model, tta=arch == "v2"), xpri)
                path = OUT / f"{name}.json"
                r = json.loads(path.read_text())
                print(f"{name:28s} {r['latency_ms']:.2f} -> {ms:.2f} ms")
                r["latency_ms"] = ms
                path.write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
