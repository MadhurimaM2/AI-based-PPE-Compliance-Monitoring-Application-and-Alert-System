"""Zone monitoring helpers aligned with PPE_Monitoring_Backend.ipynb."""
import cv2
import numpy as np

VIOLATION_CLASSES = {
    "no-hardhat", "no-safety vest", "no-mask", "no-goggles", "no-gloves"
}

PERSON_DEDUP_IOU_THRESHOLD = 0.60
VIOLATION_ASSOCIATION_THRESHOLD = 0.25
PERSON_BOX_PADDING_RATIO = 0.05

def box_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (
        (box_a[2] - box_a[0]) *
        (box_a[3] - box_a[1])
    )
    area_b = (
        (box_b[2] - box_b[0]) *
        (box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0

def is_center_inside_zone(bbox, polygon):
    """Check whether a person's bounding-box center is inside the zone."""
    x1, y1, x2, y2 = bbox

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    inside = cv2.pointPolygonTest(
        polygon,
        (float(cx), float(cy)),
        False
    ) >= 0

    return inside


def deduplicate_person_detections(
    detections,
    iou_threshold=PERSON_DEDUP_IOU_THRESHOLD
):
    """Remove highly overlapping duplicate person detections."""
    persons = [d for d in detections if d["label"] == "person"]

    persons = sorted(
        persons,
        key=lambda d: d["confidence"],
        reverse=True
    )

    kept = []

    for person in persons:
        duplicate = any(
            box_iou(person["bbox"], accepted["bbox"]) > iou_threshold
            for accepted in kept
        )

        if not duplicate:
            kept.append(person)

    return kept


def violation_person_coverage(violation_bbox, person_bbox):
    """
    Calculate the fraction of a violation box covered by
    a slightly expanded person box.

    This permits PPE boxes to extend beyond the person's
    original box or monitoring-zone boundary.
    """
    x1, y1, x2, y2 = person_bbox
    vx1, vy1, vx2, vy2 = violation_bbox

    width = x2 - x1
    height = y2 - y1

    pad_x = width * PERSON_BOX_PADDING_RATIO
    pad_y = height * PERSON_BOX_PADDING_RATIO

    # Expanded person region
    px1 = x1 - pad_x
    py1 = y1 - pad_y
    px2 = x2 + pad_x
    py2 = y2 + pad_y

    ix1 = max(px1, vx1)
    iy1 = max(py1, vy1)
    ix2 = min(px2, vx2)
    iy2 = min(py2, vy2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    violation_area = max(0, vx2 - vx1) * max(0, vy2 - vy1)

    if violation_area <= 0:
        return 0.0

    return intersection / violation_area


def process_zone_aware_detections(
    detections,
    polygon,
    association_threshold=VIOLATION_ASSOCIATION_THRESHOLD
):
    """
    Filter to in-zone people and associate violation detections.

    Returns:
        relevant_persons
        qualifying_violations
        association_details
    """

    # Step 1: Deduplicate person detections
    persons = deduplicate_person_detections(detections)

    # Step 2: Keep only people whose centers are in the zone
    relevant_persons = [
        p for p in persons
        if is_center_inside_zone(p["bbox"], polygon)
    ]

    # Step 3: Associate violation detections with relevant persons
    qualifying_violations = set()
    association_details = []

    for detection in detections:
        label = detection["label"]

        if label not in VIOLATION_CLASSES:
            continue

        matched_persons = []

        for person in relevant_persons:
            coverage = violation_person_coverage(
                detection["bbox"],
                person["bbox"]
            )

            if coverage >= association_threshold:
                matched_persons.append({
                    "person_bbox": person["bbox"],
                    "coverage": round(coverage, 4)
                })

        if matched_persons:
            qualifying_violations.add(label)

            association_details.append({
                "violation": label,
                "confidence": detection["confidence"],
                "matched_persons": matched_persons
            })

    return {
        "relevant_persons": relevant_persons,
        "violations": qualifying_violations,
        "association_details": association_details
    }
