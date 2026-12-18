"""
live_webcam.py

Real-time facial expression recognition from a webcam with the tiny int8 CNN.

- detects every face in each frame (OpenCV Haar cascade)
- crops each face as a square, converts it to 48x48 grayscale and classifies it
  with the CNN (flip test-time averaging)
- smooths each face's probabilities over recent frames, so the label does not flicker
- shows "uncertain" when the top probability is low
- shows the frames per second

Nothing is recorded or saved: every frame is processed in memory and discarded.

Usage (from the repository root):
    python src/live_webcam.py                       # webcam 0, int8 v3 model (FER+ labels)
    python src/live_webcam.py --camera 1
    python src/live_webcam.py --model models/upgrade/tiny_cnn_v2_int8.pt   # v2, original labels
    python src/live_webcam.py --model models/upgrade/tiny_cnn_int8.pt --arch v1
    python src/live_webcam.py --image photo.jpg     # one still image instead of the webcam
Press q or Esc to quit.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upgrade"))

NAMES = ["angry", "happy", "sad", "neutral"]
COLORS = {"angry": (60, 60, 230), "happy": (60, 200, 60), "sad": (200, 120, 40),
          "neutral": (170, 170, 170), "uncertain": (0, 200, 255)}


def load_model(path, arch, int8):
    if arch == "v2":
        from tiny_cnn_v2 import TinyCNNv2 as Net
    else:
        from tiny_cnn import TinyCNN as Net
    model = Net().eval()
    if int8:
        torch.backends.quantized.engine = "fbgemm"
        model.fuse()
        model.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")
        torch.ao.quantization.prepare(model, inplace=True)
        torch.ao.quantization.convert(model, inplace=True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def crop_face(gray, box, margin=0.10):
    """Square crop around the detected box, slightly enlarged to match FER-2013 framing."""
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + margin)
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(gray.shape[1], cx + s / 2)), int(min(gray.shape[0], cy + s / 2))
    return cv2.resize(gray[y0:y1, x0:x1], (48, 48), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def classify(model, faces48):
    x = torch.from_numpy(np.stack(faces48).astype(np.float32) / 255.0).unsqueeze(1)
    logits = (model(x) + model(x.flip(-1))) / 2
    return torch.softmax(logits, 1).numpy()


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


class Smoother:
    """Exponential moving average of probabilities, per face, matched by box overlap."""

    def __init__(self, alpha=0.35):
        self.alpha, self.tracks = alpha, []

    def update(self, boxes, probs):
        new = []
        for box, p in zip(boxes, probs):
            match = max(self.tracks, key=lambda t: iou(t[0], box), default=None)
            if match is not None and iou(match[0], box) > 0.3:
                p = self.alpha * p + (1 - self.alpha) * match[1]
            new.append((box, p))
        self.tracks = new
        return [p for _, p in new]


def draw(frame, box, p, threshold):
    x, y, w, h = box
    k = int(np.argmax(p))
    label = NAMES[k] if p[k] >= threshold else "uncertain"
    color = COLORS[label]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"{label} {p[k]:.0%}", (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    for i, name in enumerate(NAMES):                  # small probability bars
        by = y + h + 16 + i * 16
        cv2.putText(frame, name, (x, by), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x + 60, by - 9), (x + 60 + int(100 * p[i]), by - 1), COLORS[name], -1)


def process(frame, model, detector, smoother, threshold):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=0.5, fy=0.5)    # detect on half resolution for speed
    boxes = [tuple(int(v * 2) for v in b)
             for b in detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))]
    if boxes:
        probs = classify(model, [crop_face(gray, b) for b in boxes])
        if smoother is not None:
            probs = smoother.update(boxes, probs)
        for b, p in zip(boxes, probs):
            draw(frame, b, p, threshold)
    return frame, len(boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/upgrade/tiny_cnn_v3_int8.pt"))
    ap.add_argument("--arch", choices=["v1", "v2"], default="v2", help="network: v1, or v2 (also used by v3)")
    ap.add_argument("--float", action="store_true", help="the model file is float32, not int8")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.45, help="below this, show 'uncertain'")
    ap.add_argument("--image", help="classify one still image instead of the webcam")
    args = ap.parse_args()

    torch.set_num_threads(1)
    model = load_model(args.model, args.arch, int8=not args.float)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    if args.image:
        frame = cv2.imread(args.image)
        out, n = process(frame, model, detector, None, args.threshold)
        cv2.imshow("Facial expression (press any key)", out)
        print(f"{n} face(s) found")
        cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}.")
    smoother, fps, t_prev = Smoother(), 0.0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                    # mirror view feels natural
        frame, _ = process(frame, model, detector, smoother, args.threshold)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"{fps:.0f} FPS  |  visible expression, not emotion  |  q: quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Live facial expression recognition", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
