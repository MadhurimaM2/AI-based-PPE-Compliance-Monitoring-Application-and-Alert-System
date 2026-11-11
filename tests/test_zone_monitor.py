import numpy as np
import pytest
from backend.zone_monitor import (
    box_iou, is_center_inside_zone, deduplicate_person_detections,
    violation_person_coverage, process_zone_aware_detections,
)

ZONE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32)

def test_iou_identical_boxes():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0

def test_zone_center_inside():
    assert is_center_inside_zone((10, 10, 20, 20), ZONE)
    assert not is_center_inside_zone((110, 110, 120, 120), ZONE)

def test_person_deduplication_keeps_higher_confidence():
    dets = [
        {"label":"person", "confidence":0.8, "bbox":(10,10,50,80)},
        {"label":"person", "confidence":0.9, "bbox":(11,11,51,81)},
    ]
    assert len(deduplicate_person_detections(dets)) == 1
    assert deduplicate_person_detections(dets)[0]["confidence"] == 0.9

def test_violation_linked_to_in_zone_person():
    dets = [
        {"label":"person", "confidence":0.9, "bbox":(10,10,60,90)},
        {"label":"no-hardhat", "confidence":0.88, "bbox":(15,5,30,20)},
    ]
    result = process_zone_aware_detections(dets, ZONE)
    assert result["violations"] == {"no-hardhat"}
