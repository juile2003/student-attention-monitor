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

## Quick Start (macOS / Linux / Windows — One-Command `uv` Setup & Run)

Each OS launcher automatically installs **`uv`** if missing, installs **Python 3.12** via `uv`, creates/repairs `.venv`, syncs [uv.lock](uv.lock), verifies the MediaPipe model & imports, and launches the Streamlit dashboard (`http://localhost:8501`):

### macOS & Linux (Bash)
```bash
chmod +x setup.sh run.sh
./run.sh            # Auto-install uv/Python 3.12 if missing, sync .venv & launch dashboard
```

### Windows (Batch / CMD / PowerShell)
```bat
run.bat             :: Auto-install uv/Python 3.12 if missing, sync .venv & launch dashboard
```

> **Optional flags:** Both `run.sh` and `run.bat` accept `--test` (run pytest instead of launching), `--fix` (force recreate `.venv` and resync), `--port 8501`, and `--headless`. You can also run `./setup.sh --test` or `setup.bat --test` to set up and verify without launching the server.

---

## Manual `uv` Setup (macOS / Linux / Windows)

```bash
# Install uv (skip if already installed)
# macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows PS:  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

cd student-attention-monitor
uv python install 3.12
uv sync --frozen
uv run pytest -v
uv run streamlit run app.py
```

> **Note:** On Apple Silicon Macs, Python 3.12 is pinned via `.python-version` for `mediapipe` compatibility. On minimal Linux systems, install `libgl1` and `libglib2.0-0` if OpenCV reports missing shared libraries. If `models/saved_model/face_landmarker.task` is absent, it is downloaded automatically on first run (already included in this workspace).

## Run the Dashboard

```bash
uv run streamlit run app.py
```

If macOS denies webcam access inside an IDE terminal, grant Camera permission to your terminal app under **System Settings → Privacy & Security → Camera**, or select **Simulated Demo Feed** in the dashboard to test all analytics, charts, SQLite logging, and PDF/CSV exports immediately.

## Run Unit Tests

```bash
uv run pytest -v
```

## Academic Documentation (Minor & Major Project)

- Full Project Report (Phase 1 Minor MVP + Phase 2 Major Roadmap): [`docs/project_report.md`](docs/project_report.md)
- 14-Slide Presentation + 35 Viva Q&A (Minor & Major Defense): [`docs/presentation.md`](docs/presentation.md)
