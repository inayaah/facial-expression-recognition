"""
v3: the v2 tiny CNN trained on FER+ labels instead of the original FER-2013 labels.

FER+ (Barsoum et al., ICMI 2016, github.com/microsoft/FERPlus, MIT licence) re-labelled
every FER-2013 image with 10 crowd-sourced votes. Same images, same split, better labels.

Data rules (fixed before training, applied to every split):
- keep an image if its top vote among angry/happy/sad/neutral beats every other
  category (surprise, disgust, fear, contempt, unknown, not-a-face);
- training target = the vote distribution over the 4 classes ("probability" mode
  of the FER+ paper), so 7 sad + 3 neutral votes -> 70 % sad, 30 % neutral;
- test label = the majority class; images with a tie between two of the 4 classes
  are left out of PublicTest/PrivateTest.

Protocol: the epoch is chosen on FER+ PublicTest; PrivateTest is used once per model,
scored two ways:
- "private"         : the original FER-2013 4-class PrivateTest labels (same images
                      and labels as v1/v2, so directly comparable);
- "private_ferplus" : the FER+ majority labels.
The v2 model of the same seed is also scored on the FER+ labels for a fair comparison.

    python upgrade/tiny_cnn_v3_ferplus.py       # SEED=7 / SEED=123 for the other runs
Needs data/fer2013.csv and data/ferplus/fer2013new.csv (see scripts/get_data.py).
"""

import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import CACHE, MODELS, OUT, ROOT, file_size, load_images, median_latency_ms, save_result, scores
from tiny_cnn_v2 import TinyCNNv2, augment, one_image_fn, predict, to_tensor

SEED = int(os.environ.get("SEED", 42))
TAG = "" if SEED == 42 else f"_seed{SEED}"
EPOCHS = int(os.environ.get("EPOCHS", 60))
BATCH = 128
torch.manual_seed(SEED)
np.random.seed(SEED)

FER_CSV = ROOT / "data" / "fer2013.csv"
FERPLUS_CSV = ROOT / "data" / "ferplus" / "fer2013new.csv"
VOTE_COLS = ["anger", "happiness", "sadness", "neutral"]          # same order as NAMES
OTHER_COLS = ["surprise", "disgust", "fear", "contempt", "unknown", "NF"]


def load_ferplus():
    """Return split -> (images uint8 [N,48,48], soft targets [N,4], majority labels [N])."""
    cache = CACHE / "ferplus.npz"
    if cache.exists():
        z = np.load(cache)
        return {s: (z[f"{s}_x"], z[f"{s}_p"], z[f"{s}_y"]) for s in ("Training", "PublicTest", "PrivateTest")}
    fer = pd.read_csv(FER_CSV)
    plus = pd.read_csv(FERPLUS_CSV)
    assert len(fer) == len(plus) and (fer["Usage"].values == plus["Usage"].values).all(), "rows do not align"
    votes = plus[VOTE_COLS].values.astype(np.float32)
    keep = votes.max(1) > plus[OTHER_COLS].values.max(1)
    unique = (votes == votes.max(1, keepdims=True)).sum(1) == 1
    out, arrays = {}, {}
    for s in ("Training", "PublicTest", "PrivateTest"):
        m = (plus["Usage"].values == s) & keep & (unique if s != "Training" else True)
        x = np.stack([np.array(p.split(), dtype=np.uint8).reshape(48, 48) for p in fer["pixels"].values[m]])
        p = votes[m] / votes[m].sum(1, keepdims=True)
        y = votes[m].argmax(1).astype(np.int64)
        out[s] = (x, p, y)
        arrays.update({f"{s}_x": x, f"{s}_p": p, f"{s}_y": y})
    np.savez_compressed(cache, **arrays)
    return out


def main():
    plus = load_ferplus()
    xtr, ptr, _ = plus["Training"]
    xpub, _, ypub = plus["PublicTest"]
    xpri_p, _, ypri_p = plus["PrivateTest"]
    xpri_o, ypri_o = load_images()["PrivateTest"]          # original labels, as in v1/v2
    print({s: len(v[0]) for s, v in plus.items()}, flush=True)
    Xtr, Ptr = to_tensor(xtr), torch.from_numpy(ptr)

    model = TinyCNNv2()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    steps = EPOCHS * ((len(Xtr) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)

    best_acc, best_state, best_epoch, history = -1, None, 0, []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(model(augment(Xtr[idx])), Ptr[idx])   # soft targets
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = float((predict(model, xpub) == ypub).mean())
        history.append(dict(epoch=ep, public_ferplus_acc_tta=round(acc, 4)))
        print(f"epoch {ep:2d}: FER+ public (TTA) {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if acc > best_acc:
            best_acc, best_state, best_epoch = acc, copy.deepcopy(model.state_dict()), ep
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    torch.set_num_threads(1)

    def evaluate(m):
        return dict(private=scores(ypri_o, predict(m, xpri_o)),
                    private_ferplus=scores(ypri_p, predict(m, xpri_p)))

    f32_path = MODELS / f"tiny_cnn_v3_fp32{TAG}.pt"
    torch.save(model.state_dict(), f32_path)
    save_result(f"tiny_cnn_v3_fp32{TAG}", dict(
        description=f"Tiny CNN v3 (v2 network, FER+ vote-distribution labels), float32, flip-TTA "
                    f"({n_params:,} parameters, best epoch {best_epoch} of {EPOCHS})",
        tuning_on_publictest=dict(best_epoch=best_epoch, best_public_ferplus_acc_tta=round(best_acc, 4),
                                  history=history),
        **evaluate(model),
        size_bytes=file_size(f32_path),
        latency_ms=median_latency_ms(one_image_fn(model), xpri_o),
        train_seconds=round(train_s, 1),
    ))

    torch.backends.quantized.engine = "fbgemm"
    qmodel = copy.deepcopy(model).eval()
    qmodel.fuse()
    qmodel.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")
    torch.ao.quantization.prepare(qmodel, inplace=True)
    rng = np.random.default_rng(42)
    calib = xtr[rng.choice(len(xtr), 1000, replace=False)]
    with torch.no_grad():
        for i in range(0, len(calib), 100):
            qmodel(to_tensor(calib[i:i + 100]))
    torch.ao.quantization.convert(qmodel, inplace=True)
    q_path = MODELS / f"tiny_cnn_v3_int8{TAG}.pt"
    torch.save(qmodel.state_dict(), q_path)
    save_result(f"tiny_cnn_v3_int8{TAG}", dict(
        description="Tiny CNN v3 after post-training static int8 quantization (fbgemm), flip-TTA",
        tuning_on_publictest=dict(public_ferplus_acc_tta_after_quantization=round(
            float((predict(qmodel, xpub) == ypub).mean()), 4)),
        **evaluate(qmodel),
        size_bytes=file_size(q_path),
        latency_ms=median_latency_ms(one_image_fn(qmodel), xpri_o),
        train_seconds=None,
    ))

    # the v2 model of the same seed, scored on the FER+ labels for a fair comparison
    v2 = TinyCNNv2().eval()
    v2.load_state_dict(torch.load(MODELS / f"tiny_cnn_v2_fp32{TAG}.pt", map_location="cpu", weights_only=True))
    r = dict(description="Tiny CNN v2 (trained on original labels), float32, flip-TTA, scored on both label sets",
             **evaluate(v2))
    (OUT / f"tiny_cnn_v2_fp32_on_ferplus{TAG}.json").write_text(json.dumps(r, indent=2))
    print(f"[saved] v2 on FER+ labels: {r['private_ferplus']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
