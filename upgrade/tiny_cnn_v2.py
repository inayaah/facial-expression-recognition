"""
Tiny CNN v2: a stronger, still microcontroller-sized model.

Changes from v1 (tiny_cnn.py):
- wider network (24-48-96-96 channels, about 136k parameters)
- stronger augmentation: flip, shift, rotation (+-10 deg), brightness/contrast
  jitter and random erasing, to cope better with real photos
- label smoothing 0.1, 60 epochs, weight decay 5e-4
- test-time flip averaging (TTA): the prediction averages the face and its mirror image

Same protocol as before: the epoch is chosen on PublicTest (with TTA),
PrivateTest is evaluated once for the float32 model and once for the int8 model.
"""

import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import MODELS, file_size, load_images, median_latency_ms, save_result, scores

SEED = int(os.environ.get("SEED", 42))
TAG = "" if SEED == 42 else f"_seed{SEED}"
EPOCHS = int(os.environ.get("EPOCHS", 60))
BATCH = 128
torch.manual_seed(SEED)
np.random.seed(SEED)


class TinyCNNv2(nn.Module):
    def __init__(self, n_classes=4, widths=(24, 48, 96, 96)):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU())
        c1, c2, c3, c4 = widths
        self.b1, self.b2, self.b3, self.b4 = block(1, c1), block(c1, c2), block(c2, c3), block(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(c4, n_classes)

    def forward(self, x):
        x = self.quant(x)
        x = self.pool(self.b1(x))
        x = self.pool(self.b2(x))
        x = self.pool(self.b3(x))
        x = self.gap(self.b4(x)).flatten(1)
        x = self.fc(self.drop(x))
        return self.dequant(x)

    def fuse(self):
        for b in (self.b1, self.b2, self.b3, self.b4):
            torch.ao.quantization.fuse_modules(b, ["0", "1", "2"], inplace=True)


def to_tensor(x_u8):
    return torch.from_numpy(x_u8.astype(np.float32) / 255.0).unsqueeze(1)


def augment(xb):
    n = xb.size(0)
    # horizontal flip
    flip = torch.rand(n) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
    # rotation +-10 deg and shift +-4 px in one affine warp
    ang = (torch.rand(n) * 2 - 1) * math.radians(10)
    shift = (torch.rand(n, 2) * 2 - 1) * (4 / 24)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    xb = F.grid_sample(xb, grid, padding_mode="border", align_corners=False)
    # brightness / contrast jitter
    c = 0.8 + 0.4 * torch.rand(n, 1, 1, 1)
    b = (torch.rand(n, 1, 1, 1) - 0.5) * 0.2
    mean = xb.mean(dim=(2, 3), keepdim=True)
    xb = ((xb - mean) * c + mean + b).clamp(0, 1)
    # random erasing (p = 0.25, 8-16 px square)
    for k in torch.nonzero(torch.rand(n) < 0.25).flatten().tolist():
        s = int(torch.randint(8, 17, (1,)))
        i, j = torch.randint(0, 48 - s, (2,)).tolist()
        xb[k, :, i:i + s, j:j + s] = torch.rand(1)
    return xb


@torch.no_grad()
def logits_tta(model, x):
    return (model(x) + model(x.flip(-1))) / 2


@torch.no_grad()
def predict(model, x_u8, tta=True, bs=512):
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        x = to_tensor(x_u8[i:i + bs])
        out.append((logits_tta(model, x) if tta else model(x)).argmax(1))
    return torch.cat(out).numpy()


def one_image_fn(model):
    @torch.no_grad()
    def one(img):
        x = to_tensor(img[None])
        return model(torch.cat([x, x.flip(-1)])).mean(0).argmax().item()   # flip-TTA as one batch of 2
    return one


def main():
    imgs = load_images()
    xtr, ytr = imgs["Training"]
    xpub, ypub = imgs["PublicTest"]
    xpri, ypri = imgs["PrivateTest"]
    Xtr, Ytr = to_tensor(xtr), torch.from_numpy(ytr)

    model = TinyCNNv2()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params}", flush=True)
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
            loss = F.cross_entropy(model(augment(Xtr[idx])), Ytr[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = float((predict(model, xpub) == ypub).mean())
        history.append(dict(epoch=ep, public_acc_tta=round(acc, 4)))
        print(f"epoch {ep:2d}: public (TTA) {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if acc > best_acc:
            best_acc, best_state, best_epoch = acc, copy.deepcopy(model.state_dict()), ep
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    torch.set_num_threads(1)

    # ---- float32 ----
    f32_path = MODELS / f"tiny_cnn_v2_fp32{TAG}.pt"
    torch.save(model.state_dict(), f32_path)
    pred = predict(model, xpri)
    pred_no_tta = predict(model, xpri, tta=False)
    save_result(f"tiny_cnn_v2_fp32{TAG}", dict(
        description=f"Tiny CNN v2, float32, flip-TTA ({n_params:,} parameters, best epoch {best_epoch} of {EPOCHS})",
        tuning_on_publictest=dict(best_epoch=best_epoch, best_public_acc_tta=round(best_acc, 4), history=history),
        private=scores(ypri, pred),
        private_without_tta=scores(ypri, pred_no_tta),
        size_bytes=file_size(f32_path),
        latency_ms=median_latency_ms(one_image_fn(model), xpri),
        train_seconds=round(train_s, 1),
    ))

    # ---- int8 post-training static quantization ----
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
    q_path = MODELS / f"tiny_cnn_v2_int8{TAG}.pt"
    torch.save(qmodel.state_dict(), q_path)
    q_pub = float((predict(qmodel, xpub) == ypub).mean())
    save_result(f"tiny_cnn_v2_int8{TAG}", dict(
        description="Tiny CNN v2 after post-training static int8 quantization (fbgemm), flip-TTA",
        tuning_on_publictest=dict(public_acc_tta_after_quantization=round(q_pub, 4)),
        private=scores(ypri, predict(qmodel, xpri)),
        private_without_tta=scores(ypri, predict(qmodel, xpri, tta=False)),
        size_bytes=file_size(q_path),
        latency_ms=median_latency_ms(one_image_fn(qmodel), xpri),
        train_seconds=None,
    ))


if __name__ == "__main__":
    main()
