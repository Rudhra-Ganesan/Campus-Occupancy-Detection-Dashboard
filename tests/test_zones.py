import json

import numpy as np

from detector.backends import EdgeBackend
from detector.zones import Slot, load_zones, point_in_polygon, slot_occupied_by_boxes

SQUARE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)


def test_point_in_polygon():
    assert point_in_polygon((50, 50), SQUARE)
    assert not point_in_polygon((150, 50), SQUARE)


def test_slot_occupancy_by_center_and_overlap():
    slot = Slot("A1", SQUARE)
    assert slot_occupied_by_boxes(slot, [(20, 20, 80, 80)])          # centre inside
    assert slot_occupied_by_boxes(slot, [(60, 0, 160, 100)])         # centre outside, 40% overlap
    assert not slot_occupied_by_boxes(slot, [(90, 0, 190, 100)])     # 10% overlap only
    assert not slot_occupied_by_boxes(slot, [])


def test_zones_scaling(tmp_path):
    p = tmp_path / "z.json"
    p.write_text(json.dumps({"frame_size": [200, 100], "count_region": [[0, 0], [200, 0], [200, 100]],
                             "slots": [{"id": "S1", "points": [[10, 10], [20, 10], [20, 20], [10, 20]]}]}))
    z = load_zones(str(p)).scaled_to(400, 200)
    assert z.slots[0].points.tolist()[2] == [40.0, 40.0]
    assert z.count_region.tolist()[1] == [400.0, 0.0]


def test_edge_backend_detects_textured_slot():
    import cv2
    frame = np.full((100, 200, 3), 80, np.uint8)
    cv2.rectangle(frame, (110, 10), (190, 90), (0, 0, 200), -1)
    cv2.rectangle(frame, (110, 10), (190, 90), (20, 20, 20), 2)
    cv2.rectangle(frame, (125, 25), (175, 45), (20, 20, 20), -1)
    cv2.rectangle(frame, (125, 65), (175, 80), (20, 20, 20), -1)
    cv2.line(frame, (115, 60), (185, 60), (255, 255, 255), 2)
    empty = Slot("E", np.array([[5, 5], [95, 5], [95, 95], [5, 95]], np.float32))
    full = Slot("F", np.array([[105, 5], [195, 5], [195, 95], [105, 95]], np.float32))
    states = EdgeBackend(0.05).slot_states(frame, [empty, full])
    assert states == {"E": False, "F": True}
