"""Zone handling: a counting region for crowds and per-slot polygons for parking.

Zones file (JSON), produced by scripts/make_zones.py:
{
  "frame_size": [1280, 720],            # size the polygons were drawn on
  "count_region": [[x, y], ...] | null, # only people/vehicles inside are counted
  "slots": [{"id": "A1", "points": [[x, y], ...]}, ...]
}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Slot:
    id: str
    points: np.ndarray  # (N, 2) float32

    @property
    def area(self) -> float:
        return float(abs(cv2.contourArea(self.points)))


@dataclass
class Zones:
    frame_size: tuple[int, int] | None = None
    count_region: np.ndarray | None = None
    slots: list[Slot] = field(default_factory=list)

    def scaled_to(self, width: int, height: int) -> "Zones":
        """Return zones rescaled for a frame of the given size."""
        if not self.frame_size or tuple(self.frame_size) == (width, height):
            return self
        sx = width / self.frame_size[0]
        sy = height / self.frame_size[1]
        scale = np.array([sx, sy], dtype=np.float32)
        return Zones(
            frame_size=(width, height),
            count_region=None if self.count_region is None else self.count_region * scale,
            slots=[Slot(s.id, s.points * scale) for s in self.slots],
        )


def load_zones(path: str | None) -> Zones:
    if not path:
        return Zones()
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    region = raw.get("count_region")
    return Zones(
        frame_size=tuple(raw["frame_size"]) if raw.get("frame_size") else None,
        count_region=np.array(region, dtype=np.float32) if region else None,
        slots=[Slot(str(s["id"]), np.array(s["points"], dtype=np.float32)) for s in raw.get("slots", [])],
    )


def save_zones(path: str, frame_size, count_region, slots) -> None:
    data = {
        "frame_size": list(frame_size),
        "count_region": [list(map(int, p)) for p in count_region] if count_region else None,
        "slots": [{"id": sid, "points": [list(map(int, p)) for p in pts]} for sid, pts in slots],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def point_in_polygon(point, polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon.astype(np.float32), (float(point[0]), float(point[1])), False) >= 0


def box_slot_overlap(box, slot: Slot) -> float:
    """Fraction of the slot's area covered by an axis-aligned box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = box
    rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    area = slot.area
    if area <= 0:
        return 0.0
    hull = cv2.convexHull(slot.points.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(rect, hull)
    return float(inter) / area


def slot_occupied_by_boxes(slot: Slot, boxes, min_overlap: float = 0.35) -> bool:
    for box in boxes:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if point_in_polygon((cx, cy), slot.points) or box_slot_overlap(box, slot) >= min_overlap:
            return True
    return False
