"""Reusable image-based PPE detection and annotation."""
from pathlib import Path

import cv2

from .zone_monitor import VIOLATION_CLASSES


def classify_frame(detections):
    """Summarize a single image's detected PPE violations."""
    labels = {item["label"] for item in detections}
    violations = sorted(labels.intersection(VIOLATION_CLASSES))
    person_detected = "person" in labels

    if violations:
        status = "Violation detected"
    elif person_detected:
        status = "No violation detected"
    else:
        status = "Unable to assess"

    return {
        "status": status,
        "violations": violations,
        "person_detected": person_detected,
    }


def detect_ppe_in_image(
    image_path,
    model,
    device="0",
    output_dir="outputs/backend",
    conf=0.25,
    annotated_path=None,
):
    """
    Run YOLO on one image, save the annotated result, and return detections.

    Args:
        image_path: Path to the input image.
        model: Loaded Ultralytics YOLO model.
        device: Inference device ("0" for GPU 0 or "cpu").
        output_dir: Folder for annotated images.
        conf: YOLO confidence threshold.
        annotated_path: Optional explicit output filename/path.

    Returns:
        Dict containing image, detections, assessment, annotated_image.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not 0 <= conf <= 1:
        raise ValueError("conf must be between 0 and 1.")

    results = model.predict(
        source=str(image_path),
        conf=conf,
        device=device,
        verbose=False,
    )
    if not results:
        raise RuntimeError("The model returned no inference results.")

    result = results[0]
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().tolist()
            detections.append({
                "class_id": class_id,
                "label": model.names[class_id],
                "confidence": round(float(box.conf.item()), 4),
                "bbox": [
                    round(x1, 2), round(y1, 2),
                    round(x2, 2), round(y2, 2),
                ],
            })

    assessment = classify_frame(detections)
    if annotated_path is None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        annotated_path = output_dir / f"{image_path.stem}_annotated.jpg"
    else:
        annotated_path = Path(annotated_path)
        annotated_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(annotated_path), result.plot()):
        raise RuntimeError(f"Could not save annotated image: {annotated_path}")

    return {
        "image": str(image_path),
        "detections": detections,
        "assessment": assessment,
        "annotated_image": str(annotated_path),
    }
