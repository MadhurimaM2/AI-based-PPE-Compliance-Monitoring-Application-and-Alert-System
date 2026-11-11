"""Run image-based PPE detection or zone-aware video monitoring."""
import argparse
from pathlib import Path

import numpy as np

from .detection import load_model
from .image_processor import detect_ppe_in_image
from .video_processor import configure_runtime, process_ppe_video_zone_aware


def main():
    parser = argparse.ArgumentParser(
        description="PPE detection for one image or zone-aware video monitoring."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Input image path")
    source.add_argument("--video", help="Input video path")

    parser.add_argument("--zone", help='Video polygon "x,y;x,y;x,y"')
    parser.add_argument("--model", required=True, help="YOLO model weights")
    parser.add_argument("--output-dir", default="outputs/backend")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--persistence", type=float, default=5.0)
    parser.add_argument("--grace", type=float, default=0.5)
    args = parser.parse_args()

    if args.video and not args.zone:
        parser.error("--zone is required with --video")
    if args.image and args.zone:
        parser.error("--zone applies to video mode, not image mode")

    model, device = load_model(args.model)

    if args.image:
        result = detect_ppe_in_image(
            image_path=args.image,
            model=model,
            device=device,
            output_dir=args.output_dir,
            conf=args.conf,
        )
        print("Image:", result["image"])
        print("Assessment:", result["assessment"]["status"])
        print("Violations:", result["assessment"]["violations"])
        print("Objects detected:", len(result["detections"]))
        print("Annotated image:", result["annotated_image"])
        return

    polygon = np.asarray(
        [[int(v) for v in pair.split(",")] for pair in args.zone.split(";")],
        dtype=np.int32,
    )
    configure_runtime(model, device, args.output_dir)
    result = process_ppe_video_zone_aware(
        args.video,
        polygon,
        conf=args.conf,
        persistence_seconds=args.persistence,
        grace_period_seconds=args.grace,
    )
    print("Frames processed:", result["frames_processed"])
    print("Duration:", result["duration_seconds"])
    print("Video:", result["video_path"])
    print("CSV:", result["csv_path"])
    print("Alerts:", len(result["alerts"]))


if __name__ == "__main__":
    main()
