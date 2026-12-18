"""
Tiny CNN for 4-class facial expression recognition, plus 8-bit quantization.

- ~60k parameters (4 conv blocks + global average pooling + 1 linear layer)
- augmentation: random horizontal flip + random shift (pad 4, crop 48)
- the epoch with the best PublicTest accuracy is kept
- post-training static int8 quantization (PyTorch eager mode, fbgemm),
  calibrated on 1,000 Training images
- PrivateTest is evaluated once for the float32 and once for the int8 model
"""

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import MODELS, file_size, load_images, median_latency_ms, save_result, scores

SEED = int(os.environ.get("SEED", 42))
TAG = "" if SEED == 42 else f"_seed{SEED}"
torch.manual_seed(SEED)
np.random.seed(SEED)
EPOCHS = int(os.environ.get("EPOCHS", 30))
BATCH = 128


class TinyCNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU())
        self.b1, self.b2, self.b3, self.b4 = block(1, 16), block(16, 32), block(32, 64), block(64, 64)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, n_classes)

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
    flip = torch.rand(xb.size(0)) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
    padded = F.pad(xb, (4, 4, 4, 4), mode="replicate")
    out = torch.empty_like(xb)
    ij = torch.randint(0, 9, (xb.size(0), 2))
    for k in range(xb.size(0)):
        i, j = ij[k]
        out[k] = padded[k, :, i:i + 48, j:j + 48]
    return out


@torch.no_grad()
def predict(model, x_u8, bs=512):
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        out.append(model(to_tensor(x_u8[i:i + bs])).argmax(1))
    return torch.cat(out).numpy()


def main():
    imgs = load_images()
    xtr, ytr = imgs["Training"]
    xpub, ypub = imgs["PublicTest"]
    xpri, ypri = imgs["PrivateTest"]
    Xtr, Ytr = to_tensor(xtr), torch.from_numpy(ytr)

    model = TinyCNN()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = EPOCHS * ((len(Xtr) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)

    best_acc, best_state, best_epoch, history = -1, None, 0, []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(model(augment(Xtr[idx])), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = float((predict(model, xpub) == ypub).mean())
        history.append(dict(epoch=ep, public_acc=round(acc, 4)))
        print(f"epoch {ep:2d}: public {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if acc > best_acc:
            best_acc, best_state, best_epoch = acc, copy.deepcopy(model.state_dict()), ep
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()

    torch.set_num_threads(1)

    # ---- float32 model ----
    f32_path = MODELS / f"tiny_cnn_fp32{TAG}.pt"
    torch.save(model.state_dict(), f32_path)
    pred = predict(model, xpri)

    @torch.no_grad()
    def one_f32(img):
        return model(to_tensor(img[None])).argmax(1).item()
    save_result(f"tiny_cnn_fp32{TAG}", dict(
        description=f"Tiny CNN, float32 ({n_params:,} parameters, best epoch {best_epoch} of {EPOCHS})",
        tuning_on_publictest=dict(best_epoch=best_epoch, best_public_acc=round(best_acc, 4), history=history),
        private=scores(ypri, pred),
        size_bytes=file_size(f32_path),
        latency_ms=median_latency_ms(one_f32, xpri),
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
    q_path = MODELS / f"tiny_cnn_int8{TAG}.pt"
    torch.save(qmodel.state_dict(), q_path)
    q_pub = float((predict(qmodel, xpub) == ypub).mean())
    q_pred = predict(qmodel, xpri)

    @torch.no_grad()
    def one_q(img):
        return qmodel(to_tensor(img[None])).argmax(1).item()
    save_result(f"tiny_cnn_int8{TAG}", dict(
        description="Same tiny CNN after post-training static int8 quantization (fbgemm, 1,000 calibration images)",
        tuning_on_publictest=dict(public_acc_after_quantization=round(q_pub, 4)),
        private=scores(ypri, q_pred),
        size_bytes=file_size(q_path),
        latency_ms=median_latency_ms(one_q, xpri),
        train_seconds=None,
    ))


if __name__ == "__main__":
    main()
