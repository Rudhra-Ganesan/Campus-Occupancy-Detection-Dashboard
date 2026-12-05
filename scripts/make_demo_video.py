"""Render a synthetic top-down parking lot video + matching zones file, to test the pipeline
without a real camera (works with the no-ML `--backend edge`).

    python scripts/make_demo_video.py            # -> samples/demo_lot.mp4, zones/demo-lot.json
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detector.zones import save_zones  # noqa: E402

W, H = 960, 540
COLS, ROWS = 8, 2
BAY_W, BAY_H = 100, 170
X0, YS = 80, [40, 330]


def bays():
    out = []
    for r, y in enumerate(YS):
        for c in range(COLS):
            x = X0 + c * BAY_W
            out.append((f"{'AB'[r]}{c + 1}", (x, y, x + BAY_W, y + BAY_H)))
    return out


def background():
    img = np.full((H, W, 3), (70, 72, 74), np.uint8)
    for _, (x1, y1, x2, y2) in bays():
        cv2.line(img, (x1, y1), (x1, y2), (230, 230, 230), 3)
        cv2.line(img, (x2, y1), (x2, y2), (230, 230, 230), 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


def draw_car(img, rect, color):
    x1, y1, x2, y2 = rect
    cx1, cy1, cx2, cy2 = x1 + 18, y1 + 18, x2 - 18, y2 - 18
    cv2.rectangle(img, (cx1, cy1), (cx2, cy2), color, -1)
    cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (20, 20, 20), 2)
    cv2.rectangle(img, (cx1 + 8, cy1 + 20), (cx2 - 8, cy1 + 50), (40, 40, 40), -1)   # windscreen
    cv2.rectangle(img, (cx1 + 8, cy2 - 45), (cx2 - 8, cy2 - 20), (40, 40, 40), -1)   # rear window
    cv2.line(img, (cx1 + 8, (cy1 + cy2) // 2), (cx2 - 8, (cy1 + cy2) // 2), (15, 15, 15), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "samples" / "demo_lot.mp4"))
    p.add_argument("--zones", default=str(ROOT / "zones" / "demo-lot.json"))
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()

    rng = random.Random(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    bg = background()
    all_bays = bays()
    colors = [(40, 40, 200), (200, 120, 30), (220, 220, 220), (30, 160, 60), (20, 20, 20), (0, 200, 230)]
    # each bay gets an occupied interval inside the clip -> occupancy rises then falls
    total = args.seconds * args.fps
    plan = {}
    for sid, _ in all_bays:
        arrive = rng.randint(0, total // 2)
        plan[sid] = (arrive, rng.randint(arrive + total // 5, total + total // 3), rng.choice(colors))
    for f in range(total):
        frame = bg.copy()
        for sid, rect in all_bays:
            a, d, col = plan[sid]
            if a <= f < d:
                draw_car(frame, rect, col)
        noise = np.random.default_rng(f).normal(0, 2, frame.shape).astype(np.int16)
        writer.write(np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    writer.release()

    slots = [(sid, [(x1 + 6, y1 + 6), (x2 - 6, y1 + 6), (x2 - 6, y2 - 6), (x1 + 6, y2 - 6)])
             for sid, (x1, y1, x2, y2) in all_bays]
    Path(args.zones).parent.mkdir(parents=True, exist_ok=True)
    save_zones(args.zones, (W, H), None, slots)
    print(f"Video: {args.out}  ({args.seconds}s @ {args.fps} fps, {len(slots)} bays)")
    print(f"Zones: {args.zones}")


if __name__ == "__main__":
    main()
