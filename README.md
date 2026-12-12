# AI-Based Student Attention Monitoring System

**BCA Final Semester Academic Project** — Real-time Computer Vision & Visual Attention Analytics MVP.

> **Important Scope Statement:** This system estimates **observable visual attention indicators only** (face presence, Eye Aspect Ratio / blinking, approximate iris gaze direction, and 3D head pose). It does **not** claim to measure cognitive listening, comprehension, or learning. Raw webcam video is never saved; only numeric telemetry is stored in SQLite.

---

## Features

- **Webcam Integration (`detection/face_detection.py`)**: Real-time OpenCV webcam capture with permission-error handling, disconnection detection, and optional camera-free *Simulated Demo Feed*.
- **Face Landmarks (`MediaPipe FaceLandmarker`)**: 478-point facial & iris landmark detection with conservative multi-face handling.
- **Eye & Blink Detection (`detection/eye_detection.py`)**: Exact Eye Aspect Ratio (EAR) calculation, optional 30-frame personalized EAR calibration, and blink vs. prolonged eye-closure separation.
- **Approximate Gaze Tracking (`detection/gaze_tracking.py`)**: Iris-within-eye-contour ratio estimation (`Looking Center`, `Left`, `Right`, `Up`, `Down`, `Unknown`).
- **3D Head Pose Estimation (`detection/head_pose.py`)**: OpenCV `solvePnP` Yaw, Pitch, and Roll angles with projected visual orientation ray.
- **Temporal Attention Classification (`analytics/attention.py`)**: Rule-based baseline with sliding-window smoothing across 6 states (`Screen-Oriented`, `Looking Away`, `Eyes Closed`, `Face Not Detected`, `Camera Unavailable`, `Uncertain`).
- **Time-Weighted Session Analytics (`analytics/metrics.py`, `analytics/graph.py`)**: Excludes `Camera Unavailable` intervals from the visual attention denominator; generates 5 interactive Plotly charts.
- **Streamlit Dashboard (`app.py`, `dashboard/components.py`)**: Dark/Light mode, live monitoring preview, metric cards, session history, model info, and PDF/CSV report export.
- **SQLite Persistence (`database/db.py`)**: `Users`, `Sessions`, `AttentionRecords`, and `Reports` tables.
- **Honest ML Pipeline (`models/train.py`)**: Ready to train a scikit-learn Random Forest classifier on real labelled CSV data without fabricating accuracy metrics.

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

- Full Project Report (Phase 1 Minor MVP + Phase 2 Major Roadmap): [`docs/project_report.md`](docs/project_report.md)
- 14-Slide Presentation + 35 Viva Q&A (Minor & Major Defense): [`docs/presentation.md`](docs/presentation.md)
