# AI-Based PPE Compliance Monitoring and Alert System

## Overview

The **AI-Based PPE Compliance Monitoring and Alert System** is a computer vision project designed to detect Personal Protective Equipment (PPE) violations in construction-site images and videos. The system uses a pretrained YOLO object detection model to identify workers and relevant PPE classes in custom zones, assess potential violations, and generate alerts when detected violations persist beyond a specified time threshold.

The project is developed on the **NVIDIA Jetson Orin Nano**, with GPU-accelerated inference for video analysis. A dedicated Docker container (`jetson_ppe_monitor`) and Conda environment (`jetson_ppe_dev`) were created on Jetson for project development and testing.

A Streamlit frontend provides separate sections for image inspection, video monitoring, and a dashboard summarizing processing activity and detected violations.

## Project Objectives

- Detect workers and PPE-related objects in images and video frames.
- Identify potential PPE violations, including missing hard hats, safety vests, masks, goggles, and gloves.
- Process videos frame by frame and annotate detections with bounding boxes and labels.
- Monitor a user-defined polygon zone; a person is relevant when their bounding-box center lies inside or on the zone boundary.
- Associate PPE violations geometrically with relevant in-zone persons, even when a violation box lies outside the zone.
- Generate persistent-violation alerts when a detected violation remains detectable beyond the configured persistence threshold (default: 5 seconds).
- Reduce unnecessary timer resets caused by brief missed detections using a configurable grace period (default: 0.5 seconds).
- Classify alerts by priority based on the number of distinct persistent violation types.
- Generate annotated videos and CSV logs containing alert events and relevant timestamps.

## Technology Stack

- **Hardware:** NVIDIA Jetson Orin Nano
- **Programming Language:** Python
- **Object Detection:** YOLO (pretrained model)
- **Deep Learning:** PyTorch (used by the Ultralytics YOLO model for inference)
- **Computer Vision:** OpenCV
- **Video Processing:** FFmpeg
- **Data Analysis and Logging:** Pandas, CSV
- **Development Environment:** JupyterLab, Conda, Docker
- **Frontend:** Streamlit
- **Image Processing:** Pillow
- **Testing:** Pytest

### Environment and Container

- **Hardware target:** NVIDIA Jetson Orin Nano
- **Docker container name:** `jetson_ppe_monitor`
- **Conda environment:** `jetson_ppe_dev`
- **Docker image:** `nvcr.io/nvidia/l4t-ml:r36.2.0-py3`

## Backend Implementation

The backend is developed and tested in the `PPE_Monitoring_Backend.ipynb` notebook.

### 1. Model Loading and Configuration

The pretrained YOLO model is loaded using the Ultralytics library. Inference is configured to use the available CUDA-enabled GPU when supported.

### 2. Image-Based PPE Detection

The model is tested on sample images to identify people, PPE items, and potential violations. Predictions include class labels, confidence scores, and bounding-box coordinates.

Annotated images are generated to visualize the model's predictions.

### 3. Reusable Image Inference

A reusable function processes an input image, extracts detections, classifies the frame, and saves an annotated image. This provides a consistent interface for testing multiple images.

### 4. Video-Based Detection and Annotation

The backend processes video files frame by frame using the pretrained YOLO model. Each frame is analyzed, and predicted bounding boxes and class labels are overlaid on the frame.

The annotated frames are assembled into an output video. FFmpeg is used to convert the output to H.264 encoding for browser-compatible playback.

### 5. Zone-Aware Monitoring and PPE-to-Person Association

The monitoring zone is a custom polygon defined in video-frame pixel coordinates for a particular camera/view. A person is considered relevant when the center of their bounding box lies inside or on the zone boundary.

An IoU-based heuristic suppresses highly overlapping person detections using an IoU threshold of **0.60**. PPE violation detections are geometrically associated with relevant in-zone persons using bounding-box overlap coverage. Before association, the violation bounding box is padded by **5% on each side** to provide tolerance for minor localization differences. A violation can count even if its bounding box lies outside the monitoring polygon, provided it meets the association rule with an in-zone person. The minimum violation-to-person overlap coverage threshold is **0.25**.

### 6. Decision Rules: Violation Detection, Persistence and Priority Alerts

The system monitors the following target PPE violation classes supported by the model:

- `no-hardhat`
- `no-safety vest`
- `no-mask`
- `no-goggles`
- `no-gloves`

**Default processing parameters**

The application uses the following default values. Users can change the detection confidence, violation persistence, and grace-period settings in the Streamlit interface where those controls are available.

| Parameter | Default value | Purpose |
|---|---:|---|
| Detection confidence | 0.25 | Minimum confidence threshold for a detection |
| Violation persistence | 5 seconds | Time a violation must persist before an alert is generated |
| Grace period | 0.5 seconds | Allows brief missed detections without immediately resetting the persistence timer |

**Decision Rule 1: PPE Violation Detection and Persistence**

If the model identifies a target PPE violation class at or above the configured confidence threshold and it is associated with a relevant in-zone person, it is flagged as a potential PPE violation.

For video, if the violation remains detectable across frames for more than the configured persistence threshold, a persistent-violation alert is generated.

The grace period allows the system to bridge brief detection gaps. If a violation is not detected again within the configured grace period, its persistence timer resets.

**Decision Rule 2: Multiple PPE Violation Priority Classification**

When two or more distinct violation types independently meet the persistent-violation criteria, the incident is classified as a High-Priority Alert.

- **Standard Alert:** One distinct violation type meets the persistent-violation criteria.
- **High-Priority Alert:** Two or more distinct violation types meet the persistent-violation criteria.

Priority classification operates at the video/incident level. The current implementation tracks violation classes across frames rather than associating detections with individual workers.

### 7. Alert Visualization and Logging

The annotated video currently displays status banners:

- **Checking:** A potential violation is being monitored.
- **Standard Alert:** The violation has exceeded the persistence threshold.
- **High-Priority Alert:** Two or more distinct violation types have independently exceeded the persistence threshold.
- **Compliant / No Qualifying Violation:** No target violation class is detected in the current frame or active grace period.

Alert events are saved to CSV files with fields including:

- Frame number
- Timestamp
- Violation type
- Persistence duration
- Alert Type

The CSV is an **alert-event log**, not a continuous per-frame history of alert state.

### 8. Reusable Video Processing

A reusable video-processing function accepts an input video and output name. It performs inference, zone filtering, person deduplication, violation association, timer updates, annotation, and output conversion. It also generates the corresponding alert log.

The function was tested on two sample videos. One generated hardhat and safety-vest alert events; the other completed without alerts. An empty alert log can be a valid result when no violation qualifies under the configured rules.

## Streamlit Frontend

The Streamlit application is organized into three navigation sections.

### 1. Dashboard

The Dashboard provides a session-level summary of image and video monitoring activity.

**Image Inspection summary**
- Number of images processed.
- Total PPE violations detected.
- Horizontal bar chart showing the distribution of image violation classes.
- Recent image activity, including timestamp, filename, and detected violations.

**Video Monitoring summary**
- Number of videos processed.
- Total alerts and high-priority alerts.
- Horizontal bar chart showing the distribution of video violation classes.
- Recent video activity, including timestamp, filename, alert counts, frames processed, and detected violation classes.

Dashboard history is maintained in Streamlit session state. It reflects activity during the current app session and resets when the session ends.

### 2. Image Inspection

- Upload JPG, JPEG, or PNG images.
- Preview the uploaded image.
- Adjust the detection confidence threshold (default: **0.25**).
- Run YOLO-based PPE detection.
- View the original image alongside its annotated version.
- View the assessment status and detected violation classes.
- Review detection details, including class labels, confidence scores, and bounding-box coordinates.
- Download the annotated image.

### 3. Video Monitoring

- Upload MP4, MOV, or AVI videos and preview the first frame.
- Define a monitoring zone using editable polygon vertex coordinates in the original video-frame dimensions.
- Start with a default inset rectangle, then add, remove, or adjust polygon points. The editor supports polygons with at least 3 points and up to 12 points.
- Preview the monitoring zone and confirm it before processing.
- Adjust detection confidence (default: **0.25**), violation persistence (default: **5 seconds**), and grace period (default: **0.5 seconds**).
- Process the video using zone-aware PPE detection and alert logic.
- Review processing metrics, incident alerts, and alert priorities.
- Play and download the annotated video.
- Download the CSV alert-event report.

The selected video and confirmed monitoring zone are retained while navigating between app sections during the current session.

## Application Demo

Watch the complete demonstration of the AI-Based PPE Compliance Monitoring Application:

https://drive.google.com/file/d/194v9_cgt5vLNYFJjP0oauoRxRDhMUtAP/view?usp=drive_link 


## Application Screenshots

### 1. Dashboard

<table>
  <tr>
    <td width="50%">
      <img src="images/dashboard_image_metrics.png" width="100%">
      <p align="center">Image Monitoring Dashboard</p>
    </td>
    <td width="50%">
      <img src="images/dashboard_image_activity.png" width="100%">
      <p align="center">Recent Image Inspection Activity</p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="images/dashboard_video_metrics.png" width="100%">
      <p align="center">Video Monitoring Dashboard</p>
    </td>
    <td width="50%">
      <img src="images/dashboard_video_activity.png" width="100%">
      <p align="center">Recent Video Monitoring Activity</p>
    </td>
  </tr>
</table>

### 2. Image Inspection

<table>
  <tr>
    <td width="50%">
      <img src="images/image_inspection.png" width="100%">
      <p align="center">Original and Annotated Image</p>
    </td>
    <td width="50%">
      <img src="images/detection_details.png" width="100%">
      <p align="center">Detection Details and Confidence Scores</p>
    </td>
  </tr>
</table>

### 3. Video Monitoring

<table>
  <tr>
    <td width="50%">
      <img src="images/annotated_video.png" width="100%">
      <p align="center">Annotated Video with Monitoring Zone</p>
    </td>
    <td width="50%">
      <img src="images/video_alerts.png" width="100%">
      <p align="center">Monitoring Results and Generated Alerts</p>
    </td>
  </tr>
</table>


## Known Limitations

- Detection accuracy depends on the pretrained model, confidence threshold, video quality, lighting, visibility, and camera angle.
- A detected violation may be a false positive, and a missed prediction does not guarantee PPE compliance.
- The grace period improves temporal continuity but may allow brief periods without a confirmed detection to contribute to the persistence duration.
- Person deduplication uses IoU-based suppression and may suppress distinct workers with heavily overlapping bounding boxes.
- PPE-to-person association uses geometric overlap heuristics and may associate a violation with the wrong worker, especially in crowded scenes.
- The current implementation tracks violation classes across frames rather than individual workers. Consequently, detections from different workers may contribute to the same violation-level tracking or incident-level priority classification.
- Monitoring polygons are configured for a particular camera view and may need adjustment when the camera or framing changes.
- Dashboard history is session-based and is not persisted across app sessions.
- The system is a monitoring aid and should not be treated as a substitute for human safety supervision or verification.

## Repository Structure

```text
AI-based PPE Compliance Monitoring Application and Alert System/
├── data/                              # Selected test images and videos
├── frontend/
│   └── app.py                         # Streamlit application
├── models/
│   └── buildvision-hazards-v0.3.pt    # Local only
├── notebooks/
│   ├── PPE_Monitoring_Backend.ipynb
│   ├── PPE_Model_Test.ipynb           # Local only
│   └── Jetson_Environment_Test.ipynb  # Local only
├── outputs/                           # Selected demo outputs
├── src/
│   └── backend/
│       ├── __init__.py
│       ├── detection.py
│       ├── image_processor.py
│       ├── zone_monitor.py
│       ├── video_processor.py
│       └── main.py
├── tests/
│   └── test_zone_monitor.py
├── .gitignore
├── requirements.txt
└── README.md
```

### Backend Modules

- `__init__.py`: Marks the backend directory as a Python package.
- `detection.py`: Loads the pretrained YOLO model and selects the inference device (CUDA or CPU).
- `image_processor.py`: Performs single-image PPE inference using the trained YOLO model, extracts detected objects, class labels, confidence scores, and bounding-box coordinates, classifies the image assessment based on detected violations, and saves the annotated image.
- `zone_monitor.py`: Implements polygon membership checks, person detection deduplication, violation-to-person association, and related bounding-box calculations.
- `video_processor.py`: Performs zone-aware video inference, tracks violation persistence and grace periods, manages alert states and priority banners, generates the alert CSV, and converts the annotated video to H.264 MP4 using FFmpeg.
- `main.py`: Provides the command-line entry point for running zone-aware PPE video monitoring, including model loading, zone configuration, processing parameters, and output reporting.

## Running the Application

The validated application workflow uses the existing Jetson Docker/Conda environment.

### 1. Start the Docker container

From the Jetson host terminal:

```bash
docker exec -it jetson_ppe_monitor bash
```

### 2. Activate the Conda environment

Inside the Docker container:

```bash
conda activate jetson_ppe_dev
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
cd /home/jetson_labs
```

### 3. Start the Streamlit frontend

Inside the Docker container:

```bash
python -m streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501
```

Open the application in a browser at:

```text
http://<JETSON_IP>:8501
```

Replace `<JETSON_IP>` with the IP address of the Jetson device.

### 4. Use the application

1. Select **Image Inspection** to upload an image, run PPE inspection, review detections, and download the annotated image.
2. Select **Video Monitoring** to upload a video, define and confirm a monitoring polygon, configure processing parameters, and process the video.
3. Review the annotated video, incident alerts, and CSV report.
4. Select **Dashboard** to review image and video activity for the current app session.

### Running the Backend Notebook

The backend notebook remains available for standalone backend development and testing:

1. Open `notebooks/PPE_Monitoring_Backend.ipynb` in JupyterLab using the configured Conda environment.
2. Run the notebook cells in order to initialize the model and functions.
3. Configure polygon coordinates for the relevant camera/video view and call the reusable image or video inference function.
4. Inspect the annotated output and corresponding CSV alert-event log.

## Future Development

Potential future improvements include:

- Evaluate model performance on a larger and more diverse dataset using suitable detection metrics, such as precision, recall, and mean Average Precision (mAP).
- Investigate model fine-tuning or alternative models to improve detection accuracy, generalization, and performance in challenging lighting, camera angles, and crowded scenes.
- Explore person-specific tracking so that PPE violations can be associated with individual workers across frames.
- Consider persistent storage for dashboard history and alert records across application sessions.
- Evaluate deployment and monitoring options for longer-running, real-world use.
- Explore real-time PPE compliance monitoring using live camera feeds to detect violations, track persistence, and generate alerts in real time.