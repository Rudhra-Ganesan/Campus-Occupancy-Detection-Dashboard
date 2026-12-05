"""Detection backends.

- YoloBackend  : Ultralytics YOLO (best accuracy; people and vehicles). Needs `pip install ultralytics`.
- HogBackend   : OpenCV HOG pedestrian detector (no extra deps; people only, weaker in crowds).
- EdgeBackend  : OpenCV per-slot edge density for parking lots (no ML; needs slot zones).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .zones import Slot

# "person" (COCO) + "pedestrian"/"people" (VisDrone) so one set works for either model.
COCO_PEOPLE = {"person", "pedestrian", "people"}
# COCO uses car/motorcycle/bus/truck; VisDrone adds van and uses "motor". The backend keeps only
# the names a given model actually has, so this union is safe for both the ground and aerial models.
COCO_VEHICLES = {"car", "motorcycle", "motor", "bus", "truck", "van"}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    conf: float

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def anchor(self):
        """Bottom-centre: where the person/vehicle touches the ground. Best for region tests."""
        return ((self.x1 + self.x2) / 2, self.y2)


class YoloBackend:
    name = "yolo"

    def __init__(self, model: str = "yolov8n.pt", labels: set[str] = COCO_PEOPLE,
                 conf: float = 0.35, imgsz: int = 640, device: str | None = None, max_det: int = 300):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - depends on optional install
            raise SystemExit("Ultralytics is not installed. Run: pip install -r requirements-yolo.txt "
                             "or use --backend hog / --backend edge") from e
        self.model = YOLO(model)
        self.labels = labels
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.max_det = max_det  # raise well above the default 300 for dense aerial lots
        names = self.model.names
        self.class_ids = [i for i, n in names.items() if n in labels]
        if not self.class_ids:
            raise SystemExit(f"Model {model} has none of the classes {sorted(labels)}; "
                             f"it has {sorted(set(names.values()))}")

    def detect(self, frame) -> list[Detection]:
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, classes=self.class_ids,
                                 device=self.device, max_det=self.max_det, verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            out.append(Detection(x1, y1, x2, y2, self.model.names[int(k)], float(c)))
        return out


class HogBackend:
    name = "hog"

    def __init__(self, work_width: int = 800, min_conf: float = 0.4):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.work_width = work_width
        self.min_conf = min_conf

    def detect(self, frame) -> list[Detection]:
        h, w = frame.shape[:2]
        scale = min(1.0, self.work_width / w)
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        weights = np.asarray(weights).reshape(-1)
        keep = cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], weights.tolist(), self.min_conf, 0.4)
        out = []
        for i in np.asarray(keep).reshape(-1):
            x, y, bw, bh = rects[i]
            out.append(Detection(x / scale, y / scale, (x + bw) / scale, (y + bh) / scale, "person", float(weights[i])))
        return out


class EdgeBackend:
    """Classic CV parking detector: an empty bay is smooth asphalt (few edges); a car has many.

    Tune --edge-threshold for your camera: run with --show and read the per-slot density values.
    """
    name = "edge"

    def __init__(self, threshold: float = 0.025):
        self.threshold = threshold
        self.last_density: dict[str, float] = {}

    def slot_states(self, frame, slots: list[Slot]) -> dict[str, bool]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 60, 160)
        states = {}
        for slot in slots:
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [slot.points.astype(np.int32)], 255)
            area = int(np.count_nonzero(mask))
            density = float(np.count_nonzero(edges[mask > 0]) / area) if area else 0.0
            self.last_density[slot.id] = density
            states[slot.id] = bool(density >= self.threshold)
        return states
