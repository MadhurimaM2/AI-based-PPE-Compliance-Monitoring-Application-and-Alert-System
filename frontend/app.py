from pathlib import Path
import tempfile
import streamlit as st
import pandas as pd
import cv2
import numpy as np
from PIL import Image, ImageDraw
import hashlib
from datetime import datetime

# ---------------- CONFIGURATION ----------------
st.set_page_config(
    page_title="PPE Compliance Monitor",
    page_icon="🦺",
    layout="wide",
)

st.markdown("""
<style>
.stApp {
    background-color: #F7F8FC;
}
</style>
""", unsafe_allow_html=True)

PROJECT_ROOT = Path("/home/jetson_labs")
MODEL_PATH = PROJECT_ROOT / "models" / "buildvision-hazards-v0.3.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "backend"

# ---------------- SESSION STATE ----------------
if "ppe_image_result" not in st.session_state:
    st.session_state["ppe_image_result"] = None

if "ppe_original_image" not in st.session_state:
    st.session_state["ppe_original_image"] = None

if "ppe_original_filename" not in st.session_state:
    st.session_state["ppe_original_filename"] = None

if "image_history" not in st.session_state:
    st.session_state["image_history"] = []

if "video_history" not in st.session_state:
    st.session_state["video_history"] = []

# ---------------- MODEL LOADING ----------------
@st.cache_resource
def get_model(model_path):
    from backend.detection import load_model
    return load_model(model_path)


def extract_video_preview(video_bytes):
    """Read the first frame and return RGB frame and dimensions."""
    with tempfile.NamedTemporaryFile(
        suffix=".mp4", delete=False
    ) as tmp:
        tmp.write(video_bytes)
        temp_path = Path(tmp.name)

    cap = None

    try:
        cap = cv2.VideoCapture(str(temp_path))

        if not cap.isOpened():
            raise RuntimeError("Could not open uploaded video.")

        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Could not read video frame.")

        height, width = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return frame_rgb, width, height

    finally:
        if cap is not None:
            cap.release()
        temp_path.unlink(missing_ok=True)


def make_default_zone(width, height):
    """Create a default inset rectangular zone."""
    margin_x = int(width * 0.10)
    margin_y = int(height * 0.10)

    return [
        [margin_x, margin_y],
        [width - 1 - margin_x, margin_y],
        [width - 1 - margin_x, height - 1 - margin_y],
        [margin_x, height - 1 - margin_y],
    ]


def validate_zone(points, width, height):
    """Validate polygon coordinates."""
    polygon = np.asarray(points, dtype=np.float64)

    if polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError("Invalid polygon coordinates.")

    if len(polygon) < 3:
        raise ValueError("A polygon needs at least 3 points.")

    if not np.isfinite(polygon).all():
        raise ValueError("Coordinates must be finite numbers.")

    if (
        (polygon[:, 0] < 0).any()
        or (polygon[:, 0] >= width).any()
        or (polygon[:, 1] < 0).any()
        or (polygon[:, 1] >= height).any()
    ):
        raise ValueError("Points must be inside the video frame.")

    polygon = np.rint(polygon).astype(np.int32)

    if len(np.unique(polygon, axis=0)) < 3:
        raise ValueError("Please use at least 3 distinct points.")

    contour = polygon.reshape((-1, 1, 2))

    if cv2.contourArea(contour) <= 0:
        raise ValueError(
            "The polygon area must be greater than zero."
        )

    return polygon


def draw_zone_preview(frame_rgb, polygon):
    """Display the selected zone on the original video frame."""
    image = Image.fromarray(frame_rgb).convert("RGBA")

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    points = [tuple(map(int, p)) for p in polygon]

    draw.polygon(
        points,
        fill=(0, 200, 80, 65),
        outline=(0, 200, 80, 255),
        width=max(2, round(image.width / 400))
    )

    for i, (x, y) in enumerate(points):
        r = max(3, round(image.width / 150))

        draw.ellipse(
            (x-r, y-r, x+r, y+r),
            fill=(255, 230, 0, 255)
        )

        font_size = max(16, round(image.width / 50))

        try:
            from PIL import ImageFont
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

        draw.text(
            (x+r+4, y+r+4),
            f"P{i+1}",
            fill="yellow",
            font=font,
            stroke_width=2,
            stroke_fill="black"
        )

    return Image.alpha_composite(image, overlay).convert("RGB")

# ---------------- SIDEBAR ----------------
st.sidebar.title("🦺 PPE Compliance Monitor")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Image Inspection", "Video Monitoring"],
)

st.title("🦺 AI-based PPE Compliance Monitoring Application and Alert System")
st.caption("Making safety monitoring simple, smart, and seamless")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":
    st.subheader("Monitoring Dashboard")

    image_history = st.session_state.get("image_history", [])
    video_history = st.session_state.get("video_history", [])

    from collections import Counter

    # ==================================================
    # 1. IMAGE INSPECTION
    # ==================================================
    st.markdown("## 🖼️ Image Inspection")

    # Calculate image statistics
    images_processed = len(image_history)

    image_violation_counts = Counter()

    for record in image_history:
        violations = record.get("violations", [])

        if isinstance(violations, list):
            image_violation_counts.update(violations)
        elif violations:
            image_violation_counts.update([str(violations)])

    total_image_violations = sum(image_violation_counts.values())

    # Image metric cards
    col1, col2 = st.columns(2)

    col1.metric("Images Processed", images_processed)
    col2.metric("Total Violations Detected", total_image_violations)

    # Image violation distribution
    st.markdown("### Violation Distribution — Images")

    if image_violation_counts:
        image_chart_df = pd.DataFrame(
            image_violation_counts.items(),
            columns=["Violation", "Count"]
        ).sort_values("Count", ascending=True)

        st.bar_chart(
            image_chart_df.set_index("Violation"),
            horizontal=True,
            height=200
        )
    else:
        st.info("No image violations recorded yet.")

    # Recent image activity
    st.markdown("### Recent Image Inspection Activity")

    if image_history:
        image_activity = []

        for record in image_history:
            violations = record.get("violations", [])

            if isinstance(violations, list):
                violation_text = (
                    ", ".join(str(v) for v in violations)
                    if violations else "No violations"
                )
            else:
                violation_text = str(violations) if violations else "No violations"

            image_activity.append({
                "Date & Time": record.get("timestamp", ""),
                "Image": record.get("filename", ""),
                "Violations Detected": violation_text
            })

        image_activity_df = pd.DataFrame(image_activity)

        image_activity_df = image_activity_df.sort_values(
            "Date & Time",
            ascending=False
        )

        st.dataframe(
            image_activity_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No image inspection activity yet.")

    st.divider()

    # ==================================================
    # 2. VIDEO MONITORING
    # ==================================================
    st.markdown("## 🎥 Video Monitoring")

    # Calculate video statistics
    videos_processed = len(video_history)

    total_video_alerts = sum(
        len(record.get("alerts", []))
        for record in video_history
    )

    total_high_priority = sum(
        record.get("high_priority", 0)
        for record in video_history
    )

    # Video metric cards
    col1, col2, col3 = st.columns(3)

    col1.metric("Videos Processed", videos_processed)
    col2.metric("Total Alerts", total_video_alerts)
    col3.metric("High-Priority Alerts", total_high_priority)

    # Video violation distribution
    st.markdown("### Violation Distribution — Videos")

    video_violation_counts = Counter()

    for record in video_history:
        for alert in record.get("alerts", []):
            violation = alert.get("violation", "Unknown")
            video_violation_counts[violation] += 1

    if video_violation_counts:
        video_chart_df = pd.DataFrame(
            video_violation_counts.items(),
            columns=["Violation", "Count"]
        ).sort_values("Count", ascending=True)

        st.bar_chart(
            video_chart_df.set_index("Violation"),
            horizontal=True,
            height=200
        )
    else:
        st.info("No video alerts recorded yet.")

    # Recent video activity
    st.markdown("### Recent Video Monitoring Activity")

    if video_history:
        video_activity = []

        for record in video_history:
            alerts = record.get("alerts", [])

            video_activity.append({
                "Date & Time": record.get("timestamp", ""),
                "Video": record.get("filename", ""),
                "Total Alerts": len(alerts),
                "High-Priority Alerts": record.get("high_priority", 0),
                "Frames Processed": record.get("frames", 0),
                "Violations Detected": ", ".join(
                    sorted({
                        str(alert.get("violation", "Unknown"))
                        for alert in alerts
                    })
                ) if alerts else "No violations"
            })


        video_activity_df = pd.DataFrame(video_activity)

        video_activity_df = video_activity_df.sort_values(
            "Date & Time",
            ascending=False
        )

        st.dataframe(
            video_activity_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No video monitoring activity yet.")

    st.caption(
        "Statistics and activity records reflect processing during "
        "the current app session. History resets when the session ends."
    )

# ---------------- IMAGE INSPECTION ----------------
elif page == "Image Inspection":
    st.subheader("Image Inspection")
    st.write("Upload an image to inspect PPE compliance.")

    uploaded_file = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png"],
        key="ppe_image_upload",
    )

    conf = st.slider(
        "Detection confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    if uploaded_file is not None:
        st.image(
            uploaded_file,
            caption="Uploaded Image",
            width="stretch",
        )

        if st.button("Run PPE Inspection", type="primary"):
            try:
                print("CHECKPOINT 1: Starting inspection", flush=True)

                from backend.image_processor import detect_ppe_in_image

                original_bytes = uploaded_file.getvalue()
                original_filename = uploaded_file.name

                print("CHECKPOINT 2: Upload read", flush=True)

                with st.spinner("Loading model and running inference..."):
                    model, device = get_model(str(MODEL_PATH))

                    print("CHECKPOINT 3: Model loaded from cache/function", flush=True)

                    suffix = Path(original_filename).suffix.lower()

                    with tempfile.TemporaryDirectory() as temp_dir:
                        input_path = Path(temp_dir) / f"input{suffix}"
                        input_path.write_bytes(original_bytes)

                        print("CHECKPOINT 4: Temporary image saved", flush=True)

                        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

                        output_path = (
                            OUTPUT_DIR /
                            f"{Path(original_filename).stem}_annotated.jpg"
                        )

                        result = detect_ppe_in_image(
                            image_path=input_path,
                            model=model,
                            device=device,
                            conf=conf,
                            annotated_path=output_path,
                        )

                        print("CHECKPOINT 5: Backend processing completed", flush=True)

                st.session_state["ppe_image_result"] = result
                st.session_state["ppe_original_image"] = original_bytes
                st.session_state["ppe_original_filename"] = original_filename

                print("CHECKPOINT 6: Session state updated", flush=True)

                st.session_state["image_history"].append({
                    "filename": original_filename,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "status": result["assessment"]["status"],
                    "violations": result["assessment"]["violations"],
                    "detection_count": len(result["detections"]),
                })

                print("CHECKPOINT 7: History updated", flush=True)

                st.success("Inspection completed.")

            except Exception as exc:
                st.error(f"Inspection failed: {exc}")
                print(f"INSPECTION ERROR: {exc}", flush=True)

    # ---------------- DISPLAY LATEST RESULT ----------------
    print("CHECKPOINT 8: Rendering inspection results", flush=True)
    result = st.session_state.get("ppe_image_result")

    if result is not None:
        st.divider()
        st.subheader("Inspection Results")

        assessment = result["assessment"]
        status = assessment["status"]

        if status == "Violation detected":
            st.error("⚠️ Violation Detected")

        elif status == "No violation detected":
            st.success("✅ No Violation Detected")

        else:
            st.warning("Unable to assess")

        col1, col2 = st.columns(2)

        # Original image from session state.
        with col1:
            st.markdown("**Original Image**")

            original_image = st.session_state.get(
                "ppe_original_image"
            )

            if original_image:
                st.image(
                    original_image,
                    width="stretch",
                )
            else:
                st.warning(
                    "Original image is not available. "
                    "Please upload it again."
                )

        # Annotated image.
        with col2:
            st.markdown("**Annotated Image**")

            annotated_image = result.get("annotated_image")

            if annotated_image and Path(annotated_image).exists():
                st.image(
                    str(annotated_image),
                    width="stretch",
                )

                with open(annotated_image, "rb") as f:
                    annotated_bytes = f.read()

                st.download_button(
                    "Download Annotated Image",
                    data=annotated_bytes,
                    file_name=Path(annotated_image).name,
                    mime="image/jpeg",
                )
            else:
                st.warning(
                    "Annotated image is not available."
                )

        # Detected violations.
        violations = assessment["violations"]

        if violations:
            st.markdown("**Detected violation classes**")
            for violation in violations:
                st.write(f"- {violation}")
        else:
            st.write("No violation classes reported.")

        # Detection details.
        detections = result["detections"]

        st.markdown(f"**Detections: {len(detections)}**")

        if detections:
            detection_df = pd.DataFrame([
                {
                    "Class": d["label"],
                    "Confidence": d["confidence"],
                    "Bounding Box": str(d["bbox"]),
                }
                for d in detections
            ])

            st.dataframe(
                detection_df,
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No objects detected.")

# ---------------- VIDEO MONITORING ----------------

elif page == "Video Monitoring":

    st.subheader("Video Monitoring")
    st.write(
        "Define a monitoring area, then analyze PPE compliance "
        "within that area."
    )

    
    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi"],
        key="video_uploader"
    )

    # Save the uploaded video so it survives page navigation.
    if uploaded_video is not None:
        new_video_bytes = uploaded_video.getvalue()
        new_video_hash = hashlib.sha256(new_video_bytes).hexdigest()

        # Save only when the video is new or different.
        if st.session_state.get("video_hash") != new_video_hash:
            st.session_state["video_hash"] = new_video_hash
            st.session_state["saved_video_bytes"] = new_video_bytes
            st.session_state["saved_video_name"] = uploaded_video.name

            st.session_state.pop("video_polygon", None)
            st.session_state.pop("video_result", None)
            st.session_state.pop("video_result_hash", None)
            st.session_state.pop("video_zone_draft", None)
            st.session_state.pop("zone_polygon", None)

    # Reuse the saved video when returning to this page.
    video_bytes = st.session_state.get("saved_video_bytes")

    if video_bytes is not None:
        video_hash = st.session_state["video_hash"]


        # Reset the workflow when the uploaded video changes.
        if st.session_state.get("video_hash") != video_hash:
            st.session_state["video_hash"] = video_hash

            st.session_state.pop("video_polygon", None)
            st.session_state.pop("video_result", None)
            st.session_state.pop("video_result_hash", None)
            st.session_state.pop("video_zone_draft", None)

        try:
            frame_rgb, original_w, original_h = (
                extract_video_preview(video_bytes)
            )

            st.markdown("### 1. Video preview")

            st.caption(
                f"Original resolution: {original_w} × {original_h} pixels"
            )

            # Limit preview display size while retaining aspect ratio.
            preview_scale = min(
                800 / original_w,
                500 / original_h,
                1.0
            )

            preview_w = max(1, round(original_w * preview_scale))
            preview_h = max(1, round(original_h * preview_scale))

            preview = Image.fromarray(frame_rgb).resize(
                (preview_w, preview_h),
                Image.Resampling.LANCZOS
            )

            st.image(preview, caption="First frame")

            st.caption(
                "Coordinates use the original frame's pixel dimensions. "
                "X increases from left to right; Y increases from top to bottom."
            )

            st.markdown("### 2. Define the monitoring zone")

            st.write(
                "Start with the default inset rectangle or customize "
                "the corner coordinates. Points are connected in order."
            )

            # Initialize editable draft once per uploaded video.
            if st.session_state.get("video_zone_draft") is None:
                st.session_state["video_zone_draft"] = (
                    make_default_zone(original_w, original_h)
                )

            draft = st.session_state["video_zone_draft"]

            # Keep point editor synchronized with the draft.
            if "zone_editor_version" not in st.session_state:
                st.session_state["zone_editor_version"] = 0

            def reset_zone_draft():
                st.session_state["video_zone_draft"] = (
                    make_default_zone(original_w, original_h)
                )
                st.session_state["zone_polygon"] = None
                st.session_state.pop("video_result", None)
                st.session_state.pop("video_result_hash", None)
                st.session_state["zone_editor_version"] += 1

            def add_zone_point():
                pts = st.session_state["video_zone_draft"]

                # Add a new point near the middle of the right edge.
                if len(pts) < 12:
                    x = int(original_w * 0.75)
                    y = int(original_h * 0.50)

                    pts.append([x, y])

                    st.session_state["video_zone_draft"] = pts
                    st.session_state["video_polygon"] = None
                    st.session_state.pop("video_result", None)
                    st.session_state.pop("video_result_hash", None)
                    st.session_state["zone_editor_version"] += 1

            def remove_zone_point():
                pts = st.session_state["video_zone_draft"]

                if len(pts) > 3:
                    pts.pop()

                    st.session_state["video_zone_draft"] = pts
                    st.session_state["video_polygon"] = None
                    st.session_state.pop("video_result", None)
                    st.session_state.pop("video_result_hash", None)
                    st.session_state["zone_editor_version"] += 1

            st.button(
                "Reset to Default Rectangle",
                on_click=reset_zone_draft
            )

            st.caption(
                "Tip: A rectangle is a good starting point. "
                "Adjust its corners to fit your work area."
            )

            st.write("**Polygon vertices**")

            draft = st.session_state["video_zone_draft"]
            editor_version = st.session_state["zone_editor_version"]

            edited_points = []

            for i, point in enumerate(draft):

                st.markdown(f"**Point {i+1} (P{i+1})**")

                col_x, col_y = st.columns(2)

                with col_x:
                    x = st.number_input(
                        f"X — Point {i+1}",
                        min_value=0,
                        max_value=original_w - 1,
                        value=int(point[0]),
                        step=1,
                        key=f"zone_x_{editor_version}_{i}"
                    )

                with col_y:
                    y = st.number_input(
                        f"Y — Point {i+1}",
                        min_value=0,
                        max_value=original_h - 1,
                        value=int(point[1]),
                        step=1,
                        key=f"zone_y_{editor_version}_{i}"
                    )

                edited_points.append([int(x), int(y)])

            # Keep draft updated.
            st.session_state["video_zone_draft"] = edited_points

            col_add, col_remove = st.columns(2)

            with col_add:
                st.button(
                    "Add Point",
                    disabled=len(edited_points) >= 12,
                    on_click=add_zone_point,
                    use_container_width=True
                )

            with col_remove:
                st.button(
                    "Remove Last Point",
                    disabled=len(edited_points) <= 3,
                    on_click=remove_zone_point,
                    use_container_width=True
                )

            # Validate and render live preview.
            valid_polygon = None
            validation_error = None

            try:
                valid_polygon = validate_zone(
                    edited_points,
                    original_w,
                    original_h
                )
            except ValueError as e:
                validation_error = str(e)

            if valid_polygon is not None:

                st.markdown("### Zone preview")

                st.image(
                    draw_zone_preview(frame_rgb, valid_polygon),
                    caption="Current monitoring zone"
                )

                st.success("Polygon is valid.")

                if st.button(
                    "Confirm Monitoring Zone",
                    type="primary"
                ):
                    st.session_state["video_polygon"] = (
                        valid_polygon.tolist()
                    )
                    st.session_state.pop("video_result", None)
                    st.session_state.pop("video_result_hash", None)
                    st.success("Monitoring zone confirmed.")

            else:
                st.warning(validation_error)

            # Confirmed zone display and processing.
            confirmed_points = st.session_state.get("video_polygon")

            if confirmed_points is not None:

                st.markdown("### 3. Confirmed zone")

                st.image(
                    draw_zone_preview(
                        frame_rgb,
                        np.asarray(confirmed_points, dtype=np.int32)
                    ),
                    caption="Confirmed monitoring zone"
                )

                st.success("Zone is ready for processing.")

                conf = st.slider(
                    "Detection confidence",
                    min_value=0.05,
                    max_value=0.95,
                    value=0.25,
                    step=0.05,
                    key="video_conf"
                )

                persistence = st.number_input(
                    "Violation persistence (seconds)",
                    min_value=0.5,
                    max_value=60.0,
                    value=5.0,
                    step=0.5,
                    key="video_persistence"
                )

                grace = st.number_input(
                    "Grace period (seconds)",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.5,
                    step=0.1,
                    key="video_grace"
                )

                if st.button(
                    "Process Video",
                    type="primary",
                    key="process_video"
                ):

                    temp_video_path = None

                    try:
                        with tempfile.NamedTemporaryFile(
                            suffix=Path(st.session_state.get("saved_video_name", "video.mp4")).suffix
                            or ".mp4",
                            delete=False
                        ) as tmp:
                            tmp.write(video_bytes)
                            temp_video_path = Path(tmp.name)

                        OUTPUT_DIR.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        from backend.video_processor import (
                            configure_runtime,
                            process_ppe_video_zone_aware
                        )

                        with st.spinner(
                            "Loading model and processing video..."
                        ):

                            model, device = get_model(str(MODEL_PATH))

                            configure_runtime(
                                model,
                                device,
                                OUTPUT_DIR
                            )

                            result = process_ppe_video_zone_aware(
                                video_path=temp_video_path,
                                zone_polygon=np.asarray(
                                    confirmed_points,
                                    dtype=np.int32
                                ),
                                output_dir=OUTPUT_DIR,
                                conf=conf,
                                persistence_seconds=persistence,
                                grace_period_seconds=grace
                            )

                        st.session_state["video_result"] = result
                        st.session_state["video_result_hash"] = video_hash

                        # Add this successfully processed video to the
                        # current session's dashboard history.
                        video_alerts = result.get("alerts", [])
                        st.session_state["video_history"].append({
                            "filename": st.session_state.get(
                                "saved_video_name", "Video"
                            ),
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "duration": result.get("duration_seconds", 0),
                            "frames": result.get("frames_processed", 0),
                            "alerts": video_alerts,
                            "high_priority": sum(
                                alert.get("alert_type") == "High-Priority Alert"
                                for alert in video_alerts
                            ),
                        })

                        st.success("Video processing completed.")

                    except Exception as e:
                        st.error(f"Video processing failed: {e}")

                    finally:
                        if temp_video_path is not None:
                            temp_video_path.unlink(missing_ok=True)

            # Display results after processing.
            result = st.session_state.get("video_result")

            if (
                result is not None
                and st.session_state.get("video_result_hash") == video_hash
            ):

                st.divider()
                st.markdown("## 4. Monitoring Results")

                alerts = result.get("alerts", [])

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Frames Processed",
                    result.get("frames_processed", 0)
                )

                col2.metric(
                    "Duration (seconds)",
                    result.get("duration_seconds", 0)
                )

                col3.metric(
                    "Total Alerts",
                    len(alerts)
                )

                if alerts:
                    st.markdown("### Incident Alerts")

                    alerts_df = pd.DataFrame(alerts)

                    st.dataframe(
                        alerts_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    high_priority = sum(
                        a.get("alert_type") == "High-Priority Alert"
                        for a in alerts
                    )

                    standard = sum(
                        a.get("alert_type") == "Standard Alert"
                        for a in alerts
                    )

                    st.write(f"**High-Priority Alerts:** {high_priority}")
                    st.write(f"**Standard Alerts:** {standard}")

                else:
                    st.success(
                        "No qualifying incident alerts were generated."
                    )

                # Download alert CSV.
                csv_path = Path(result["csv_path"])

                if csv_path.exists():
                    st.download_button(
                        "Download Alert Report (CSV)",
                        data=csv_path.read_bytes(),
                        file_name=csv_path.name,
                        mime="text/csv"
                    )

                # Annotated video playback and download.
                video_path = Path(result["video_path"])

                if video_path.exists():
                    st.markdown("### Annotated Video")

                    st.video(str(video_path))

                    st.download_button(
                        "Download Annotated Video",
                        data=video_path.read_bytes(),
                        file_name=video_path.name,
                        mime="video/mp4"
                    )

        except Exception as e:
            st.error(f"Could not prepare video preview: {e}")

