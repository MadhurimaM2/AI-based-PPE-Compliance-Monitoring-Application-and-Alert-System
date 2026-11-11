"""Notebook-aligned zone-aware video processing."""
import cv2
import csv
import subprocess
import numpy as np
from pathlib import Path
from collections import defaultdict
from .zone_monitor import (
    VIOLATION_CLASSES, VIOLATION_ASSOCIATION_THRESHOLD,
    process_zone_aware_detections, violation_person_coverage
)

# Runtime globals intentionally preserve the notebook function signature/body.
model = None
device = "0"
OUTPUT_DIR = Path("outputs/backend")

def configure_runtime(loaded_model, inference_device="0", output_dir=OUTPUT_DIR):
    global model, device, OUTPUT_DIR
    model = loaded_model
    device = inference_device
    OUTPUT_DIR = Path(output_dir)

def process_ppe_video_zone_aware(
    video_path,
    zone_polygon,
    output_dir=OUTPUT_DIR,
    conf=0.25,
    persistence_seconds=5.0,
    grace_period_seconds=0.5,
    association_threshold=VIOLATION_ASSOCIATION_THRESHOLD
):


    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    zone_polygon = np.asarray(zone_polygon, dtype=np.int32)

    if zone_polygon.ndim != 2 or zone_polygon.shape[0] < 3:
        raise ValueError("Zone polygon must contain at least 3 points.")

    if zone_polygon.shape[1] != 2:
        raise ValueError("Zone polygon points must be (x, y).")

    if cv2.contourArea(zone_polygon) <= 0:
        raise ValueError("Zone polygon must have a non-zero area.")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video properties.")

    if (zone_polygon[:, 0] < 0).any() or \
       (zone_polygon[:, 0] >= width).any() or \
       (zone_polygon[:, 1] < 0).any() or \
       (zone_polygon[:, 1] >= height).any():
        cap.release()
        raise ValueError(
            f"Zone coordinates must be inside {width}x{height} frame."
        )

    video_stem = video_path.stem

    raw_video_path = output_dir / f"{video_stem}_zone_raw.mp4"
    final_video_path = output_dir / f"{video_stem}_zone_annotated.mp4"
    csv_path = output_dir / f"{video_stem}_zone_alerts.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(raw_video_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    # Per violation type:
    # start_time: beginning of continuous/grace-connected episode
    # last_seen: last frame where violation was observed
    # alerted: whether its threshold was crossed
    states = {}

    alert_events = []
    active_alert_types = set()

    frame_idx = 0

    def alert_priority():
        if len(active_alert_types) >= 2:
            return "High-Priority Alert"
        if len(active_alert_types) == 1:
            return "Standard Alert"
        return None

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            timestamp = frame_idx / fps

            # Run detector
            results = model.predict(
                source=frame,
                conf=conf,
                device=device,
                verbose=False
            )

            detections = []

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    label = model.names[class_id]

                    x1, y1, x2, y2 = (
                        box.xyxy[0].detach().cpu().tolist()
                    )

                    detections.append({
                        "class_id": class_id,
                        "label": label,
                        "confidence": float(box.conf[0].item()),
                        "bbox": (x1, y1, x2, y2)
                    })

            # Zone-aware person and violation processing
            zone_result = process_zone_aware_detections(
                detections=detections,
                polygon=zone_polygon,
                association_threshold=association_threshold
            )

            current_violations = set(zone_result["violations"])

            # Update timers for observed violation types
            for violation in current_violations:

                if violation not in states:
                    states[violation] = {
                        "start_time": timestamp,
                        "last_seen": timestamp,
                        "alerted": False
                    }

                else:
                    state = states[violation]

                    # A gap longer than grace starts a new episode
                    gap = timestamp - state["last_seen"]

                    if gap > grace_period_seconds:
                        states[violation] = {
                            "start_time": timestamp,
                            "last_seen": timestamp,
                            "alerted": False
                        }
                    else:
                        state["last_seen"] = timestamp

            # Expire violations that have disappeared
            for violation in list(states.keys()):
                state = states[violation]

                if violation in current_violations:
                    continue

                gap = timestamp - state["last_seen"]

                if gap > grace_period_seconds:
                    states.pop(violation)

                    # A resolved episode no longer contributes
                    # to the current incident priority.
                    active_alert_types.discard(violation)

            # Evaluate persistence independently by violation type
            for violation in current_violations:
                state = states[violation]

                elapsed = timestamp - state["start_time"]

                if (
                    elapsed > persistence_seconds
                    and not state["alerted"]
                ):
                    state["alerted"] = True
                    active_alert_types.add(violation)

                    alert_type = alert_priority()

                    alert_events.append({
                        "frame": frame_idx,
                        "time_seconds": round(timestamp, 3),
                        "violation": violation,
                        "persistence_seconds": round(elapsed, 3),
                        "alert_type": alert_type
                    })

            # Annotate zone
            annotated = frame.copy()

            overlay = annotated.copy()
            cv2.fillPoly(
                overlay,
                [zone_polygon],
                (255, 180, 0)
            )
            annotated = cv2.addWeighted(
                overlay, 0.15, annotated, 0.85, 0
            )

            cv2.polylines(
                annotated,
                [zone_polygon],
                True,
                (255, 180, 0),
                3
            )

            # Draw relevant people
            for person in zone_result["relevant_persons"]:
                x1, y1, x2, y2 = map(
                    int, person["bbox"]
                )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    "IN ZONE",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # Draw qualifying violation detections
            for item in zone_result["association_details"]:
                violation = item["violation"]

                matching_boxes = [
                    d for d in detections
                    if d["label"] == violation
                ]

                for det in matching_boxes:
                    # Draw only if associated with an in-zone person
                    if not any(
                        violation_person_coverage(
                            det["bbox"], person["bbox"]
                        ) >= association_threshold
                        for person in zone_result["relevant_persons"]
                    ):
                        continue

                    x1, y1, x2, y2 = map(int, det["bbox"])

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        annotated,
                        violation,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2
                    )

            # Banner
            priority = alert_priority()

            if priority:
                banner_color = (
                    (0, 0, 255)
                    if priority == "High-Priority Alert"
                    else (0, 140, 255)
                )

                banner_text = (
                    f"{priority}: "
                    + ", ".join(sorted(active_alert_types))
                )
            elif current_violations:
                banner_color = (0, 200, 255)
                banner_text = "CHECKING: PPE violation detected"
            else:
                banner_color = (0, 180, 0)
                banner_text = "COMPLIANT / NO QUALIFYING VIOLATION"

            cv2.rectangle(
                annotated,
                (0, 0),
                (width, 50),
                banner_color,
                -1
            )

            cv2.putText(
                annotated,
                banner_text[:150],
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            writer.write(annotated)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    # Write alert CSV
    csv_fields = [
        "frame",
        "time_seconds",
        "violation",
        "persistence_seconds",
        "alert_type"
    ]

    with open(csv_path, "w", newline="") as f:
        csv_writer = csv.DictWriter(
            f,
            fieldnames=csv_fields
        )
        csv_writer.writeheader()
        csv_writer.writerows(alert_events)

    # Convert to broadly playable H.264 MP4
    conversion = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw_video_path),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(final_video_path)
        ],
        capture_output=True,
        text=True
    )

    if conversion.returncode != 0:
        raise RuntimeError(
            "FFmpeg conversion failed:\n"
            + conversion.stderr[-3000:]
        )

    raw_video_path.unlink(missing_ok=True)

    return {
        "video_path": str(final_video_path),
        "csv_path": str(csv_path),
        "alerts": alert_events,
        "frames_processed": frame_idx,
        "duration_seconds": round(frame_idx / fps, 2),
        "zone_polygon": zone_polygon.tolist()
    }

print("Zone-aware PPE processing function defined.")
