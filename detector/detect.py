"""Occupancy detector: reads a video/webcam/RTSP stream, counts people or cars, posts counts to the API.

Examples
  # Library crowd count from a webcam with YOLO
  python -m detector.detect --source 0 --source-id library --name "Main Library" --kind crowd --capacity 250

  # Parking lot from a recorded video, per-slot occupancy, looped as if live
  python -m detector.detect --source lot.mp4 --loop --source-id lot-a --name "Lot A" --kind parking \
      --zones zones/lot-a.json

  # No ML install: OpenCV HOG for people, or edge density for parking slots
  python -m detector.detect --source 0 --backend hog --source-id library --kind crowd
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, deque

import cv2

from .backends import COCO_PEOPLE, COCO_VEHICLES, EdgeBackend, HogBackend, YoloBackend
from .zones import Zones, load_zones, point_in_polygon, slot_occupied_by_boxes

log = logging.getLogger("detector")


class ApiClient:
    """Tiny stdlib HTTP client with an offline buffer so a backend restart loses no counts."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 5.0):
        self.base = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.pending: deque[dict] = deque(maxlen=5000)

    def _request(self, method: str, path: str, body: bytes | None, ctype: str):
        req = urllib.request.Request(self.base + path, data=body, method=method)
        req.add_header("Content-Type", ctype)
        if self.api_key:
            req.add_header("X-API-Key", self.api_key)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return r.read()

    def _json(self, method, path, payload):
        return self._request(method, path, json.dumps(payload).encode(), "application/json")

    def register(self, source_id, name, kind, capacity):
        self._json("POST", "/api/sources", {"id": source_id, "name": name, "kind": kind, "capacity": capacity})

    def post_count(self, payload: dict) -> None:
        self.pending.append(payload)
        try:
            self._json("POST", "/api/counts/batch", {"counts": list(self.pending)})
            self.pending.clear()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log.warning("API unreachable (%s); %d count(s) buffered", e, len(self.pending))

    def post_snapshot(self, source_id: str, jpeg: bytes) -> None:
        try:
            self._request("PUT", f"/api/sources/{source_id}/snapshot", jpeg, "image/jpeg")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass


def open_capture(src: str):
    target = int(src) if src.isdigit() else src
    cap = cv2.VideoCapture(target)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {src}")
    return cap


def is_file_source(src: str) -> bool:
    return not src.isdigit() and "://" not in src


def count_frame(frame, args, backend, zones: Zones):
    """Returns (count, capacity_or_None, slot_states_or_None, detections)."""
    dets = [] if isinstance(backend, EdgeBackend) else backend.detect(frame)

    if zones.slots:
        if isinstance(backend, EdgeBackend):
            states = backend.slot_states(frame, zones.slots)
        else:
            states = {s.id: slot_occupied_by_boxes(s, [d.box for d in dets]) for s in zones.slots}
        return sum(states.values()), len(zones.slots), states, dets

    if zones.count_region is not None:
        dets = [d for d in dets if point_in_polygon(d.anchor, zones.count_region)]
    return len(dets), None, None, dets


def annotate(frame, count, capacity, states, dets, zones: Zones, backend):
    out = frame.copy()
    if zones.count_region is not None:
        cv2.polylines(out, [zones.count_region.astype(int)], True, (255, 200, 0), 2)
    for s in zones.slots:
        occ = states.get(s.id) if states else False
        color = (0, 0, 230) if occ else (0, 200, 0)
        cv2.polylines(out, [s.points.astype(int)], True, color, 2)
        label = s.id
        if isinstance(backend, EdgeBackend):
            label += f" {backend.last_density.get(s.id, 0):.2f}"
        x, y = s.points[0].astype(int)
        cv2.putText(out, label, (x + 3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for d in dets:
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (60, 180, 255), 2)
    text = f"{count}" + (f" / {capacity}" if capacity else "")
    cv2.rectangle(out, (0, 0), (220, 40), (0, 0, 0), -1)
    cv2.putText(out, f"Count: {text}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def build_backend(args):
    if args.backend == "edge":
        return EdgeBackend(args.edge_threshold)
    if args.backend == "hog":
        if args.kind == "parking":
            raise SystemExit("HOG only detects people. For parking without YOLO use --backend edge with --zones.")
        return HogBackend()
    labels = COCO_PEOPLE if args.kind == "crowd" else COCO_VEHICLES
    return YoloBackend(args.model, labels, conf=args.conf, imgsz=args.imgsz, device=args.device,
                       max_det=args.max_det)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Count people / cars in video and send to the occupancy API")
    p.add_argument("--source", required=True, help="video file, webcam index (0) or rtsp/http URL")
    p.add_argument("--source-id", required=True, help="short id, e.g. library-floor1 or lot-a")
    p.add_argument("--name", help="display name (defaults to source id)")
    p.add_argument("--kind", choices=["crowd", "parking"], default="crowd")
    p.add_argument("--capacity", type=int, help="max people/cars (parking with --zones uses slot count)")
    p.add_argument("--zones", help="zones JSON from scripts/make_zones.py")
    p.add_argument("--backend", choices=["yolo", "hog", "edge"], default="yolo")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO weights (yolov8n/s/m.pt, yolo11n.pt, ...)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640, help="inference size; raise to ~1920 for aerial/small cars")
    p.add_argument("--max-det", type=int, default=300, help="max detections per frame; raise for dense aerial lots")
    p.add_argument("--device", default=None, help="'cpu', '0' for first GPU, etc.")
    p.add_argument("--edge-threshold", type=float, default=0.025)
    p.add_argument("--sample-fps", type=float, default=2.0, help="frames analysed per second")
    p.add_argument("--interval", type=float, default=30.0, help="seconds between reports (median of window)")
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--api-key", default=None)
    p.add_argument("--loop", action="store_true", help="loop a video file forever (simulate a live camera)")
    p.add_argument("--fast", action="store_true", help="process a file as fast as possible instead of real time")
    p.add_argument("--show", action="store_true", help="show the annotated video window")
    p.add_argument("--no-snapshot", action="store_true", help="don't upload annotated snapshots")
    p.add_argument("--dry-run", action="store_true", help="don't contact the API; print counts")
    return p.parse_args(argv)


def run(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.backend == "edge" and not args.zones:
        raise SystemExit("--backend edge needs --zones with parking slots")

    cap = open_capture(args.source)
    file_src = is_file_source(args.source)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if video_fps <= 1 or video_fps > 240:
        video_fps = 25.0
    frame_step = max(1, round(video_fps / args.sample_fps))

    backend = build_backend(args)
    base_zones = load_zones(args.zones)
    zones: Zones | None = None

    capacity = args.capacity or (len(base_zones.slots) or None)
    api = None if args.dry_run else ApiClient(args.api, args.api_key)
    if api:
        api.register(args.source_id, args.name or args.source_id, args.kind, capacity)
        log.info("Registered source %s at %s", args.source_id, args.api)

    window: list[int] = []
    slot_votes: list[dict[str, bool]] = []
    last_proc = 0.0
    last_report = time.time()
    frame_idx = 0
    annotated = None
    log.info("Running %s backend on %s (sample %.1f fps, report every %.0fs)",
             backend.name, args.source, args.sample_fps, args.interval)

    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                if file_src and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if file_src:
                    break
                log.warning("Stream dropped; reconnecting in 3s")
                cap.release()
                time.sleep(3)
                cap = open_capture(args.source)
                continue
            frame_idx += 1

            if zones is None:
                h, w = frame.shape[:2]
                zones = base_zones.scaled_to(w, h)

            now = time.time()
            due = (frame_idx % frame_step == 0) if (file_src and args.fast) else (now - last_proc >= 1.0 / args.sample_fps)
            if due:
                last_proc = now
                count, cap_from_slots, states, dets = count_frame(frame, args, backend, zones)
                window.append(count)
                if states is not None:
                    slot_votes.append(states)
                if args.show or not args.no_snapshot:
                    annotated = annotate(frame, count, cap_from_slots or capacity, states, dets, zones, backend)

            if now - last_report >= args.interval and window:
                value = int(round(statistics.median(window)))
                slots = None
                if slot_votes:  # majority vote per slot over the window, robust to flicker
                    tally = Counter()
                    for v in slot_votes:
                        tally.update(k for k, occ in v.items() if occ)
                    slots = {s.id: tally[s.id] * 2 > len(slot_votes) for s in zones.slots}
                    value = sum(slots.values())
                payload = {"source_id": args.source_id, "count": value, "ts": now, "slots": slots}
                if api:
                    api.post_count(payload)
                    if annotated is not None and not args.no_snapshot:
                        h, w = annotated.shape[:2]
                        small = cv2.resize(annotated, (960, int(h * 960 / w))) if w > 960 else annotated
                        ok_jpg, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok_jpg:
                            api.post_snapshot(args.source_id, buf.tobytes())
                log.info("%s count=%d (window of %d samples)", args.source_id, value, len(window))
                window.clear()
                slot_votes.clear()
                last_report = now

            if args.show and annotated is not None:
                cv2.imshow(f"occupancy: {args.source_id}", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if file_src and not args.fast:  # pace a recorded video like a live camera
                delay = 1.0 / video_fps - (time.time() - t0)
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
