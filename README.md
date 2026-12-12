# AI-Based Student Attention Monitoring System

**BCA Final Semester Academic Project** — Real-time Computer Vision & Visual Attention Analytics MVP.

> **Important Scope Statement:** This system estimates **observable visual attention indicators only** (face presence, Eye Aspect Ratio / blinking, approximate iris gaze direction, and 3D head pose). It does **not** claim to measure cognitive listening, comprehension, or learning. Raw webcam video is never saved; only numeric telemetry is stored in SQLite.

---

## Features

- **Webcam, Browser Snapshot & Demo Feed (`detection/face_detection.py`)**: Real-time OpenCV webcam capture with permission-error handling, disconnection detection, browser-native `st.camera_input` snapshot support, low-light CLAHE enhancement, and *Simulated Demo Feed*.
- **Face Landmarks (`MediaPipe FaceLandmarker`)**: 478-point facial & iris landmark detection with conservative multi-face handling.
- **Eye, Blink & PERCLOS (`detection/eye_detection.py`)**: Exact Eye Aspect Ratio (EAR) calculation, optional 30-frame personalized EAR calibration, blink vs. prolonged eye-closure separation, and rolling 60s PERCLOS drowsiness index.
- **Calibrated Gaze & Kalman Head Pose (`detection/gaze_tracking.py`, `detection/head_pose.py`)**: Iris-within-eye-contour ratio estimation with personal center calibration and Kalman-filtered OpenCV `solvePnP` Yaw/Pitch/Roll.
- **Temporal Classifier, Grace Window & Alerts (`analytics/attention.py`)**: 6-state temporal classification with configurable Note-Taking Grace Window and real-time `SessionAlertEvaluator` rules.
- **Multi-Student Classroom & Benchmarking (`analytics/metrics.py`, `analytics/graph.py`)**: Time-weighted session analytics, Classroom Overview with Instructor RBAC (`PIN: 2026`), student comparison & heatmap charts, and Phase 2 model benchmark/ROC visualizations.
- **ML Training & Benchmarking (`models/train.py`, `models/predict.py`)**: Honest training & evaluation comparing Rule-Based Baseline vs. Random Forest vs. Neural Network (`MLPClassifier`) on user-collected or uploaded CSV datasets.
- **SQLite Persistence & Batch Reports (`database/db.py`, `reports/report_generator.py`)**: `Users`, `Classrooms`, `Sessions`, `AttentionRecords`, `SessionAlerts`, and `Reports` tables with single-session and batch classroom CSV/PDF exports.
- **Docker Packaging (`Dockerfile`)**: Ready for containerized cloud deployment.

---

## Quick Start (macOS / Linux / Windows)

Cross-platform setup and launch scripts are included at the project root:

### macOS & Linux (Bash)
```bash
chmod +x setup.sh run.sh
./setup.sh --test   # Create .venv, install dependencies, verify model & run tests
./run.sh            # Launch Streamlit dashboard (http://localhost:8501)
```

### Windows (Batch / CMD)
```bat
setup.bat --test    :: Create .venv, install dependencies, verify model & run tests
run.bat             :: Launch Streamlit dashboard (http://localhost:8501)
```

> **Optional flags:** Both `run.sh` and `run.bat` accept `--test`, `--port 8501`, and `--headless`.

---

## Manual Setup & Installation (macOS / Linux / Windows)

```bash
cd student-attention-monitor
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On Apple Silicon Macs, Python 3.11 or 3.12 is recommended for `mediapipe` compatibility. If `models/saved_model/face_landmarker.task` is absent, it is downloaded automatically on first run (already included in this workspace).

## Run the Dashboard

```bash
source .venv/bin/activate
streamlit run app.py
```

If macOS denies webcam access inside an IDE terminal, grant Camera permission to your terminal app under **System Settings → Privacy & Security → Camera**, or select **Simulated Demo Feed** in the dashboard to test all analytics, charts, SQLite logging, and PDF/CSV exports immediately.

## Run Unit Tests

```bash
source .venv/bin/activate
pytest -v
```

## Academic Documentation (Minor & Major Project)

- Full Project Report (Phase 1 Minor MVP + Phase 2 Major Complete): [`docs/project_report.md`](docs/project_report.md)
- Presentation Notes + 35 Viva Q&A (Minor & Major Defense): [`docs/presentation.md`](docs/presentation.md)
- 15-Slide PowerPoint Deck (Phase 2 Complete): [`docs/presentation.pptx`](docs/presentation.pptx)
