"""Draw a counting region and/or parking slots on the first frame of a video, save as zones JSON.

    python scripts/make_zones.py --source lot.mp4 --out zones/lot-a.json

Controls
  left click   add a point to the current polygon
  n / Enter    finish the current polygon (as a slot, or the region if in region mode)
  r            toggle mode: SLOT <-> REGION (one region: only detections inside are counted)
  u            undo last point (or last polygon if no points pending)
  s            save    q / Esc  quit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detector.zones import load_zones, save_zones  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video file, image, webcam index or URL")
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="S", help="slot id prefix (S1, S2, ...)")
    args = p.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    frame = cv2.imread(args.source) if isinstance(src, str) and Path(args.source).suffix.lower() in {".jpg", ".png", ".jpeg"} else None
    if frame is None:
        cap = cv2.VideoCapture(src)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"Could not read a frame from {args.source}")
    h, w = frame.shape[:2]

    slots: list[tuple[str, list]] = []
    region: list | None = None
    if Path(args.out).exists():  # continue editing
        z = load_zones(args.out).scaled_to(w, h)
        slots = [(s.id, s.points.tolist()) for s in z.slots]
        region = z.count_region.tolist() if z.count_region is not None else None
    pending: list[tuple[int, int]] = []
    mode = ["SLOT"]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pending.append((x, y))

    win = "make_zones (n=finish, r=mode, u=undo, s=save, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = frame.copy()
        if region:
            cv2.polylines(img, [np.array(region, dtype=np.int32)], True, (255, 200, 0), 2)
        for sid, pts in slots:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(img, [arr], True, (0, 220, 0), 2)
            cv2.putText(img, sid, (int(arr[0][0]) + 3, int(arr[0][1]) + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
        for i, pt in enumerate(pending):
            cv2.circle(img, pt, 4, (0, 0, 255), -1)
            if i:
                cv2.line(img, pending[i - 1], pt, (0, 0, 255), 1)
        cv2.putText(img, f"mode: {mode[0]}  slots: {len(slots)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("n"), 13) and len(pending) >= 3:
            if mode[0] == "REGION":
                region = list(pending)
            else:
                used = {s[0] for s in slots}
                i = len(slots) + 1
                while f"{args.prefix}{i}" in used:
                    i += 1
                slots.append((f"{args.prefix}{i}", list(pending)))
            pending.clear()
        elif k == ord("r"):
            mode[0] = "REGION" if mode[0] == "SLOT" else "SLOT"
        elif k == ord("u"):
            if pending:
                pending.pop()
            elif slots:
                slots.pop()
        elif k == ord("s"):
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            save_zones(args.out, (w, h), region, slots)
            print(f"Saved {len(slots)} slot(s){' + region' if region else ''} to {args.out}")
        elif k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
