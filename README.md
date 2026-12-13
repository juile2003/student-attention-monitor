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

## Quick Start with `uv` (Windows / macOS / Linux)

This project is pinned to **Python 3.12** via [`.python-version`](.python-version), [`pyproject.toml`](pyproject.toml), and [`uv.lock`](uv.lock). The setup scripts automatically install `uv` (if missing), install Python 3.12 via `uv`, sync `.venv` from `uv.lock`, and verify MediaPipe + OpenCV + Streamlit + PyArrow.

### macOS & Linux (Bash)
```bash
chmod +x setup.sh run.sh
./setup.sh --test   # Install/sync uv + Python 3.12 + .venv, verify model & run tests
./run.sh            # Launch Streamlit dashboard (http://localhost:8501)
```

### Windows (PowerShell — Recommended)
```powershell
.\setup.ps1 -Test   # Install/sync uv + Python 3.12 + .venv, verify model & run tests
.\run.ps1           # Launch Streamlit dashboard (http://localhost:8501)
```

### Windows (CMD / Batch)
```bat
setup.bat --test    :: Install/sync uv + Python 3.12 + .venv, verify model & run tests
run.bat             :: Launch Streamlit dashboard (http://localhost:8501)
```

> **Optional flags:** `run.sh` and `run.bat` accept `--test`, `--port 8501`, `--headless`, and `--sync`. `run.ps1` accepts `-Test`, `-Port 8501`, `-Headless`, and `-Sync`.

---

## Manual `uv` Setup (All Platforms)

### 1. Install `uv`
- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

### 2. Sync Environment & Run
```bash
cd student-attention-monitor
uv python install 3.12
uv sync --locked
uv run streamlit run app.py
```

Or using the project script entrypoint:
```bash
uv run student-attention-monitor
```

> **Linux System Note:** If OpenCV/MediaPipe reports missing shared libraries (e.g., `libGL.so.1` or `libglib-2.0.so.0`) on minimal Linux/WSL distros, install `libgl1 libglib2.0-0 libsm6 libxext6 libxrender1`.
> **macOS Camera Note:** If macOS denies webcam access inside an IDE terminal, grant Camera permission under **System Settings → Privacy & Security → Camera**, or select **Simulated Demo Feed** / **Browser Camera Snapshot** in the dashboard.

## Run Unit Tests

```bash
uv run pytest -v
```

<details>
<summary>Fallback: Standard venv + pip (without uv)</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

</details>

## Academic Documentation (Minor & Major Project)

- Full Project Report (Phase 1 Minor MVP + Phase 2 Major Complete): [`docs/project_report.md`](docs/project_report.md)
- Presentation Notes + 35 Viva Q&A (Minor & Major Defense): [`docs/presentation.md`](docs/presentation.md)
- 15-Slide PowerPoint Deck (Phase 2 Complete): [`docs/presentation.pptx`](docs/presentation.pptx)
