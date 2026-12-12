# MCA Academic Project Report (Minor & Major Project Document)

## AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning

> **Project Delivery Structure:** This document covers the complete **Two-Phase Academic Roadmap**:
> - **Part I — Minor Project (`main` branch):** The working, tested, real-time Computer Vision MVP.
> - **Part II — Major Project (`major-2` branch — Implemented & Verified):** The complete production-ready system incorporating CLAHE low-light enhancement, PERCLOS drowsiness index, Kalman 3D head pose smoothing, Note-Taking Grace Window, configurable alerts, Multi-Model Benchmarking (Rule-Based vs. Random Forest vs. Neural Network MLP), Multi-Student Classroom Overview with Instructor RBAC, Browser Camera Snapshot (`st.camera_input`), Batch Classroom PDF/CSV reports, and Docker packaging.

---

## 1. Cover Page (Template)

**Project Title:** AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning  
**Project Track:** MCA Minor Project (Phase 1 — Implemented MVP) → MCA Major Project (Phase 2 — Complete Final System)  
**Submitted By:** [Student Name(s) & University Roll Number(s)]  
**Course:** Master of Computer Applications (MCA)  
**Department:** Department of Computer Applications  
**Institution:** [Institution Name]  
**Academic Year:** [Year]  
**Project Guide / Supervisor:** [Supervisor Name & Designation]  

---

## 2. Certificate Template

> *Note: This is an uncertified template to be signed by institutional authorities upon evaluation.*

This is to certify that the project report entitled **"AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning"** represents bonafide academic work carried out by **[Student Name(s)]** in partial fulfillment of the requirements for the degree of **Master of Computer Applications (MCA)** during the academic year **[Year]**.

- **Internal Guide:** _______________________ (Name, Designation & Signature)  
- **Head of Department:** ___________________ (Name & Signature)  
- **External Examiner:** ____________________ (Name & Signature)  
- **Date:** [Date]  

---

## 3. Declaration

We hereby declare that the project work entitled **"AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning"** submitted to **[Institution Name]** is an original work carried out by us under the guidance of **[Supervisor Name]**. Every implemented module, unit test outcome, prototype limitation, and planned Phase 2 enhancement documented in this report is accurately and honestly stated without fabricated experimental results.

- **Student Signature(s):** _______________________  
- **Date:** [Date]  

---

## 4. Acknowledgement

We express our sincere gratitude to **[Supervisor Name]**, **[Head of Department Name]**, and the faculty members of the Department of Computer Applications at **[Institution Name]** for their mentorship, technical guidance, and laboratory resources during the development of this project.

---

## 5. Abstract

Online and hybrid classrooms rely heavily on webcams, yet teachers cannot easily tell whether remote learners are visually oriented toward the screen or experiencing prolonged distraction or fatigue. Students may leave their seats, turn away from the monitor, keep their eyes closed for extended periods, or experience webcam permission/disconnection issues.

This project presents a privacy-conscious, real-time **AI-Based Student Attention Monitoring System** built in Python using OpenCV, MediaPipe `FaceLandmarker`, Plotly, Streamlit, and SQLite.

In **Phase 1 (Minor Project — Implemented & Demonstrated Now)**, the system extracts 478 facial and iris landmarks per frame, calculates the **Eye Aspect Ratio (EAR)** with personalized calibration to separate normal blinking from prolonged eye closure, estimates approximate **iris-based gaze direction**, and computes 3D **head pose (Yaw, Pitch, Roll)** via OpenCV `solvePnP`. A temporal rule-based classifier maps observations into six states (`Screen-Oriented`, `Looking Away`, `Eyes Closed`, `Face Not Detected`, `Camera Unavailable`, `Uncertain`) while excluding hardware outages from the visual attention denominator. Telemetry (never raw video) is logged to SQLite and exported to CSV and chart-embedded PDF reports via cross-platform setup/run scripts for macOS, Linux, and Windows.

In **Phase 2 (Major Project — Implemented on `major-2`)**, the system extends the MVP with adaptive LAB-space CLAHE low-light enhancement, rolling 60-second PERCLOS drowsiness tracking, personal gaze center calibration, Kalman-filtered 3D head pose smoothing, a configurable Note-Taking Grace Window, real-time `SessionAlertEvaluator` alerts, multi-model training & benchmarking (`Rule-Based Baseline` vs. `Random Forest` vs. `Neural Network MLP` with ROC curves and confusion matrices on user-collected/uploaded datasets), browser-native `st.camera_input` snapshot + image upload fallback, Multi-Student Classroom Overview with Instructor Role-Based Access Control (RBAC), batch classroom PDF/CSV reports, and Docker containerization.

> **Core Scientific Boundary:** The system estimates **observable visual attention indicators only** and does not claim to determine cognitive listening, comprehension, or learning.

---

## 6. Introduction

With online learning becoming a permanent component of modern education, instructors face cognitive overload when trying to monitor dozens of student video tiles simultaneously. Unlike physical classrooms where posture and eye contact provide natural feedback, virtual classrooms offer limited visibility into visual engagement.

Automated computer vision indicators provide teachers and students with objective, session-level summaries—such as face presence duration, looking-away intervals, blink rates, and prolonged eye closure events—without requiring specialized infrared eye-tracking hardware or storing invasive video recordings.

---

## 7. Problem Statement

During online classes:
1. Students may turn on their webcams while looking sideways, downward, or away from the screen (`Looking Away`).
2. Students experiencing drowsiness may close their eyes for prolonged durations (`Eyes Closed`), which must be distinguished from natural periodic blinking.
3. Students may temporarily leave their seats (`Face Not Detected`).
4. Webcam hardware disconnections or OS permission denials (`Camera Unavailable`) are often mistakenly counted as student inattention.
5. Educators lack structured, privacy-preserving analytics and exportable session summaries.

---

## 8. Objectives (Minor vs. Major Breakdown)

### 8.1 Phase 1 Objectives — Minor Project (Implemented Now)
1. Build cross-platform setup and launch scripts (`setup.sh`, `run.sh`, `setup.bat`, `run.bat`) for macOS, Linux, and Windows.
2. Implement real-time webcam capture with OS permission error and disconnect detection, plus a camera-free *Simulated Demo Feed* for offline/headless demonstrations.
3. Detect 478 facial and iris landmarks using MediaPipe Tasks `FaceLandmarker` with conservative multi-face handling.
4. Implement Eye Aspect Ratio (EAR) calculation, 30-frame per-user EAR calibration, and blink vs. prolonged closure detection.
5. Estimate approximate iris-based gaze direction (`Looking Center`, `Left`, `Right`, `Up`, `Down`, `Unknown`).
6. Estimate 3D head orientation (`Yaw`, `Pitch`, `Roll`) using OpenCV `solvePnP`.
7. Implement a 6-state temporal rule-based attention classifier and time-weighted session analytics excluding `Camera Unavailable`.
8. Build a modern Streamlit dashboard (Dark/Light mode) with 5 real-time Plotly charts, SQLite persistence, and CSV/PDF report exports.
9. Provide a clean, honest scikit-learn training module (`models/train.py`) ready for real labelled CSV datasets.

### 8.2 Phase 2 Objectives — Major Project (Implemented on `major-2`)
1. Support labelled dataset curation via interactive live landmark sample capture and CSV upload (`datasets/processed/attention_features.csv`) without fabricating data.
2. Train, tune, and benchmark **Random Forest** and **Neural Network (`MLPClassifier`)** models against the **Rule-Based Baseline** using real stratified train/test splits, precision, recall, F1-score, macro-average ROC curves, and side-by-side confusion matrices.
3. Add **Multi-Student Classroom Overview** & **Instructor Role-Based Access Control (RBAC)** so teachers can monitor aggregated class-wide visual attention trends, heatmaps, and alerts.
4. Integrate **Browser Camera Snapshot (`st.camera_input`)** with `.jpg`/`.png` upload fallback and Docker packaging for cloud-hosted browser deployments.
5. Implement **Note-Taking Grace Windows** (distinguishing brief downward glances from sustained distraction), **60s PERCLOS drowsiness tracking**, **Low-Light CLAHE**, **Kalman 3D head pose smoothing**, and **configurable session alert rules**.
6. Provide direct UI pipeline controls, Light Mode default, and non-blocking `@st.fragment` real-time session graphs.

---

## 9. Two-Phase Feature Roadmap Matrix (Minor vs. Major Project)

| Feature / Component | Minor Project (Phase 1 — `main`) | Major Project (Phase 2 — `major-2` Implemented) |
| :--- | :--- | :--- |
| **Video Acquisition** | Local OpenCV Webcam + Permission/Disconnect Handler + Simulated Demo Feed | Added **Browser Camera Snapshot (`st.camera_input`)** + `.jpg`/`.png` upload fallback & deduplication |
| **Face & Landmark Engine** | MediaPipe Tasks `FaceLandmarker` (478 landmarks, CPU XNNPACK) | Added **Adaptive LAB-Space Low-Light CLAHE** preprocessing toggle |
| **Eye & Blink Analysis** | Exact EAR formula, 30-frame calibration, blink (0.05–0.45s) vs closure (>0.80s) | Added rolling 60-second **PERCLOS drowsiness index** & alert trigger |
| **Gaze Tracking** | Approximate iris contour ratio (5 directions + Unknown) | Added **Calibrate Gaze Center** personal offset calibration |
| **Head Pose Estimation** | 6-point `cv2.solvePnP` (Yaw, Pitch, Roll + nose ray) | Added **Scalar Kalman Filter** 3D Yaw/Pitch/Roll smoothing |
| **Attention Classification** | Rule-based baseline + 8-frame temporal smoothing (6 explicit states) | Added **Note-Taking Grace Window**, **Random Forest**, and **Neural Network (`MLPClassifier`)** selector |
| **Dataset & ML Evaluation** | Honest prototype mode + ready `models/train.py` CSV pipeline | Multi-model benchmark (Accuracy, Precision, Recall, F1, Latency, **ROC-AUC**, **Confusion Matrices**) + live sample collector |
| **Dashboard & Charts** | Streamlit UI + 4 metric cards + 5 Plotly charts | Default **Light Mode**, `@st.fragment` non-blocking real-time graphs, direct pipeline controls, **Classroom Overview** |
| **Database & Privacy** | SQLite (`Users`, `Sessions`, `AttentionRecords`, `Reports`), no raw video | Added **`Classrooms`** & **`SessionAlerts`** tables + Instructor RBAC (`PIN: 2026`) |
| **Reports & Packaging** | Automated CSV & chart-embedded PDF exports + `.sh`/`.bat` cross-run scripts | **Batch Classroom CSV/PDF** summary reports + **`Dockerfile` / `.dockerignore`** |

---

## 10. Literature Review (Core Theoretical Foundations)

1. **Eye Aspect Ratio (EAR):** Proposed by Soukupová and Čech (2016) for real-time eye-blink detection using six eyelid landmarks. Because it is a dimensionless ratio of vertical-to-horizontal distances, EAR remains stable across moderate camera-to-face distance changes.
2. **MediaPipe Face Landmarker:** Uses lightweight deep neural network detectors and landmark regressors to predict 478 3D facial coordinates (including iris keypoints) in real time on standard CPUs without requiring dedicated GPUs.
3. **Perspective-n-Point (`solvePnP`):** Estimates 3D head rotation and translation by minimizing reprojection error between a canonical 3D facial geometry model and detected 2D facial landmarks.
4. **Public Benchmark Datasets (For Phase 2):**
   - *MRL Eye Dataset* & *CEW (Closed Eyes in the Wild)* — open vs. closed eye state classification.
   - *MPIIGaze* & *GazeCapture* — appearance-based gaze estimation across lighting and head poses.
   - *BIWI Kinect Head Pose* & *AFLW2000* — ground-truth Yaw, Pitch, and Roll validation.

---

## 11. Existing System vs. Proposed System

### Existing System
- Standard video conferencing platforms (Zoom, Google Meet, Microsoft Teams) show raw video grids without quantitative attention indicators.
- Invasive proctoring tools frequently record raw video/audio streams (raising privacy issues) and assign opaque "engagement scores" that fail to separate webcam hardware problems from student behavior.

### Proposed System
- **Privacy-by-Design:** Raw video frames exist only in volatile RAM during inference and are never written to disk; only numeric telemetry is stored.
- **Fair Denominator Accounting:** Separates `Camera Unavailable` and `Face Not Detected` from `Looking Away`, excluding camera outages from the attention percentage denominator.
- **Blink Tolerance:** Prevents normal human blinking from being misclassified as inattention.
- **Transparent Scope:** Explicitly reports visual attention indicators only—never claiming to measure mental comprehension.

---

## 12. Technology Stack

| Layer | Phase 1 Baseline (`main`) | Phase 2 Additions (`major-2` Implemented) |
| :--- | :--- | :--- |
| **Programming Language** | Python 3.12 (3.11+ compatible) | Python 3.12 |
| **Computer Vision** | OpenCV 4.11, MediaPipe 1.3 (`FaceLandmarker`), NumPy 2.x | LAB-space CLAHE low-light enhancement + Kalman 3D pose |
| **Machine Learning / NN** | Scikit-learn 1.10 (pipeline ready), Joblib | Multi-model benchmark: Rule-Based vs. Random Forest vs. Neural Network (`MLPClassifier`) |
| **Visualization** | Plotly 7.2, Matplotlib 3.11 | Classroom student bar chart, Student × Session heatmap, Benchmark & ROC curves |
| **Web Dashboard** | Streamlit 1.68 (Light/Dark CSS theme) | `@st.fragment` real-time streaming, `st.camera_input` snapshot, Instructor RBAC (`PIN: 2026`) |
| **Database** | SQLite 3 (`Users`, `Sessions`, `AttentionRecords`, `Reports`) | `Classrooms` & `SessionAlerts` tables + safe `ALTER TABLE` schema migrations |
| **Report Generation** | `fpdf2` 2.9 (PDF with charts), Pandas (CSV) | Multi-student batch classroom CSV & PDF reports |
| **Cross-Platform Tooling** | `uv` / `venv`, `setup.sh`, `run.sh`, `setup.bat`, `run.bat`, `pytest` | `Dockerfile` & `.dockerignore` containerization (`numpy>=2.0.0`, `pyarrow 26.x`) |

---

## 13. System Architecture

```text
+-----------------------------------------------------------------------+
|                    INPUT LAYER (macOS / Linux / Windows)              |
|  [Live Webcam (OpenCV)]  OR  [Simulated Demo Feed]  OR  [WebRTC Ph.2] |
+-----------------------------------+-----------------------------------+
                                    |
                                    ▼
+-----------------------------------------------------------------------+
|                       DETECTION LAYER (detection/)                    |
|  face_detection.py : MediaPipe FaceLandmarker (478 landmarks)         |
|  eye_detection.py  : Left/Right/Avg EAR, Calibration, Blink vs Closed |
|  gaze_tracking.py  : Normalized Iris Ratio (5 directions + Unknown)   |
|  head_pose.py      : 6-point solvePnP -> Yaw, Pitch, Roll             |
+-----------------------------------+-----------------------------------+
                                    |
                                    ▼
+-----------------------------------------------------------------------+
|                 CLASSIFICATION & ANALYTICS (analytics/ & models/)     |
|  Phase 1: attention.py (Rule-Based + 8-frame Temporal Smoothing)      |
|  Phase 2: predict.py / train.py (Trained RF & CNN Ensemble)           |
|  metrics.py : Time-weighted durations (excludes Camera Unavailable)   |
|  graph.py   : 5 Plotly charts + Matplotlib report chart generator     |
+-----------------------------------+-----------------------------------+
                                    |
                    +---------------+---------------+
                    ▼                               ▼
+-----------------------------------+   +-------------------------------+
|    PERSISTENCE LAYER (database/)  |   |   REPORTING & UI LAYER        |
|  SQLite: Users, Sessions,         |   |  app.py + components.py       |
|  AttentionRecords, Reports        |   |  report_generator.py (CSV/PDF)|
+-----------------------------------+   +-------------------------------+
```

---

## 14. Methodology

### 14.1 Phase 1 Processing Pipeline (Implemented)
1. **Frame Acquisition & Disconnection Guard:** `WebcamManager` captures BGR frames, mirrors horizontally for natural user feedback, and monitors frame timestamps against a 2.0-second grace window to detect disconnections or OS permission denials.
2. **Landmark Extraction:** `FaceDetector` converts frames to RGB and executes MediaPipe `FaceLandmarker` (`num_faces=2`). When multiple faces appear, it conservatively selects the largest bounding box and flags `multiple_faces=True` so downstream logic emits `Uncertain`.
3. **Eye & Blink State Machine:** `EyeDetector` computes Left, Right, and Average EAR. If calibration is enabled, it collects 30 open-eye samples (`EAR > 0.14`) and sets `threshold = clip(median * 0.72, 0.15, 0.28)`. Closures lasting `0.05s–0.45s` increment `blink_count`; closures exceeding `0.80s` transition `eye_state` to `"Closed"`.
4. **Approximate Gaze Estimation:** `GazeTracker` calculates normalized iris center `(x, y)` coordinates within the eye bounding box to estimate `Looking Center`, `Left`, `Right`, `Up`, `Down`, or `Unknown`.
5. **3D Head Pose Estimation:** `HeadPoseEstimator` solves `cv2.solvePnP` using 6 canonical facial landmarks and decomposes the rotation matrix via `cv2.RQDecomp3x3` into Yaw, Pitch, and Roll degrees.
6. **Temporal Classification & Time-Weighted Analytics:** `AttentionClassifier` smooths frame decisions over an 8-frame sliding window (`min_share = 0.50`), while `Camera Unavailable` applies immediately. `compute_session_metrics()` integrates elapsed `dt` between timestamps (clamped at 2.0s) so FPS fluctuations never skew duration statistics.

### 14.2 Phase 2 ML, Alerting & Classroom Methodology (Implemented on `major-2`)
1. **Data Collection & Preprocessing:** Extract 8D landmark feature vectors (`ear_avg`, `ear_left`, `ear_right`, `gaze_h_ratio`, `gaze_v_ratio`, `head_yaw`, `head_pitch`, `head_roll`) via interactive UI capture (`append_labelled_samples_csv`) or CSV upload.
2. **Stratified Split & Multi-Model Training:** Fit `StandardScaler + RandomForestClassifier` and `StandardScaler + MLPClassifier` (hidden layers `(64, 32)`) on an 80/20 stratified train/test split alongside the Phase 1 Rule-Based Baseline on the exact same test fold.
3. **Evaluation & Ablation:** Compute real Accuracy, Weighted Precision, Recall, F1-Score, per-sample inference latency (`ms/sample`), macro-average ROC-AUC curves, and side-by-side Confusion Matrices (`confusion_matrix.png`).
4. **Note-Taking Grace & Alerts:** `AttentionClassifier` tolerates moderate downward pitch within `note_taking_grace_sec` before classifying `Looking Away`, while `SessionAlertEvaluator` raises cooldown-gated alerts for prolonged distraction, face absence, or `PERCLOS >= 15%`.

---

## 15. Core Algorithms & Mathematical Formulas

### 15.1 Eye Aspect Ratio (EAR)
$$\text{EAR} = \frac{\|P_2 - P_6\| + \|P_3 - P_5\|}{2 \times \|P_1 - P_4\|}$$
- **MediaPipe Left Eye Indices:** `[362, 385, 387, 263, 373, 380]`
- **MediaPipe Right Eye Indices:** `[33, 160, 158, 133, 153, 144]`
- When the eye is open, numerator distances remain high ($\text{EAR} \approx 0.25\text{–}0.35$). During a blink or closure, upper and lower eyelids meet and $\text{EAR}$ drops sharply toward $0$.

### 15.2 Visual Attention Percentage (Fair Time-Weighted Formula)
$$\text{Valid Observation Time} = T_{\text{total}} - T_{\text{camera\_unavailable}}$$
$$\text{Visual Attention (\%)} = \frac{T_{\text{screen\_oriented}}}{\text{Valid Observation Time}} \times 100$$

---

## 16. Database Design (SQLite)

Raw video is **never** persisted. Only structured telemetry is stored in `database/attention_monitor.db`:
1. **`Users`:** `id` (PK), `name`, `email` (UNIQUE), `role` (`student` / `instructor`).
2. **`Classrooms`:** `id` (PK), `name`, `code` (UNIQUE), `instructor_name`, `created_at`.
3. **`Sessions`:** `id` (PK), `user_id` (FK), `classroom_code`, `source_mode`, `start_time`, `end_time`, `duration`.
4. **`AttentionRecords`:** `id` (PK), `session_id` (FK), `timestamp`, `face_detected`, `gaze_direction`, `eye_state`, `head_yaw`, `head_pitch`, `head_roll`, `predicted_state`. Indexed on `(session_id, timestamp)`.
5. **`SessionAlerts`:** `id` (PK), `session_id` (FK), `timestamp`, `alert_type`, `severity`, `message`. Indexed on `(session_id, timestamp)`.
6. **`Reports`:** `id` (PK), `session_id` (FK), `generated_at`, `report_path`.

---

## 17. Implementation & Project Structure

```text
student-attention-monitor/
├── app.py                     # Main Streamlit dashboard (6 sidebar sections, Dark/Light mode)
├── setup.sh / run.sh          # Cross-platform macOS & Linux setup and launcher scripts
├── setup.bat / run.bat        # Cross-platform Windows CMD setup and launcher scripts
├── requirements.txt           # Core pip dependencies
├── pyproject.toml             # uv / PEP 621 project metadata & dependencies
├── pytest.ini                 # Pytest path configuration
├── config/settings.py         # Central thresholds, landmark indices, and color palette
├── detection/
│   ├── face_detection.py      # WebcamManager + MediaPipe FaceLandmarker wrapper
│   ├── eye_detection.py       # EAR math, calibration, blink & closure tracker
│   ├── gaze_tracking.py       # Iris-contour approximate gaze estimator
│   └── head_pose.py           # OpenCV solvePnP Yaw/Pitch/Roll estimator
├── analytics/
│   ├── attention.py           # 6-state temporal rule-based classifier
│   ├── metrics.py             # Time-weighted session statistics & DataFrame mapper
│   └── graph.py               # 5 Plotly interactive charts + Matplotlib PDF chart generator
├── models/
│   ├── model.py               # Feature schema & honest model metadata loader
│   ├── train.py               # Scikit-learn Random Forest training & evaluation script
│   ├── predict.py             # Trained RF predictor with rule-based fallback
│   └── saved_model/           # face_landmarker.task (+ future trained models)
├── database/
│   ├── models.py              # Dataclasses & SQLite DDL schema
│   └── db.py                  # DatabaseManager CRUD & session queries
├── dashboard/components.py    # Theme CSS, metric cards, status badges, demo simulator
├── reports/report_generator.py# CSV & chart-embedded PDF report exporter
├── datasets/README.md         # Public dataset documentation & feature CSV schema
├── tests/
│   ├── test_detection.py      # 5 unit tests for CV detection modules
│   └── test_analytics.py      # 3 unit tests for attention, metrics, DB & PDF/CSV reports
└── docs/
    ├── project_report.md      # Complete Minor + Major academic project report
    └── presentation.md        # 14-slide presentation pack + 35 Viva Q&A
```

---

## 18. Dataset Description & Honest ML Status

- **Phase 1 Status:** No external labelled attention dataset was fabricated or bundled. The live system runs transparently as a **Rule-Based Visual Attention Prototype**, explicitly displayed as such in both the `Model Information` tab and exported PDF reports.
- **Phase 2 Plan:** Once a properly licensed dataset (or team-recorded labelled landmark CSV matching `datasets/README.md`) is placed at `datasets/processed/attention_features.csv`, running `python -m models.train` trains and evaluates a scikit-learn `RandomForestClassifier`, saving the model, real test metrics, and `confusion_matrix.png`.

---

## 19. Screenshots (Demonstration Guide)

> *[Insert captured screenshots during Minor Project / Major Project demo:]*  
> 1. **Dashboard — Live Monitoring:** Video preview with face mesh, eye contours, iris centers, head-pose ray, and 4 metric cards.  
> 2. **Real-Time Analytics:** All 5 Plotly charts (Attention vs Time, Blink Frequency, Head Distribution, Looking Away Breakdown, Session Timeline).  
> 3. **Session History & PDF Export:** SQLite session table and generated PDF report preview.  
> 4. **Dark & Light Mode Comparison** + **Model Information Page**.

---

## 20. Testing & Observed Verification Results

### 20.1 Automated Verification Executed (Phase 1 + Phase 2 on `major-2`)
All automated tests were executed using `.venv/bin/pytest -v` and `streamlit.testing.v1.AppTest`:

| Test Case / Check | Module Verified | Observed Result |
| :--- | :--- | :--- |
| `test_compute_ear_open_vs_closed` | `detection/eye_detection.py` | **PASSED** (`open > 0.45`, `closed < 0.10`) |
| `test_eye_detector_blink_vs_prolonged_closure` | `detection/eye_detection.py` | **PASSED** (0.15s counts as blink; 1.0s triggers `Closed`) |
| `test_gaze_tracker_directions` | `detection/gaze_tracking.py` | **PASSED** (Center, Left, Right iris mapping) |
| `test_head_pose_estimator_runs_on_frontal_points` | `detection/head_pose.py` | **PASSED** (`solvePnP` returns valid float angles) |
| `test_face_detector_handles_blank_frame` | `detection/face_detection.py` | **PASSED** (`FaceLandmarker` returns `face_detected=False`) |
| `test_attention_classifier_states_and_camera_separation` | `analytics/attention.py` | **PASSED** (All 6 states + immediate camera outage handling) |
| `test_time_weighted_metrics_excludes_camera_unavailable` | `analytics/metrics.py` | **PASSED** (Excludes `Camera Unavailable` from denominator) |
| `test_sqlite_and_report_export` | `database/db.py`, `reports/report_generator.py` | **PASSED** (SQLite persistence + valid CSV & PDF >1 KB) |
| `test_single_live_record_renders_non_empty_charts` | `analytics/graph.py` | **PASSED** (All 5 Plotly charts render with 1+ live record) |
| `test_dashboard_live_monitoring_renders_realtime_graphs` | `app.py` (`AppTest`) | **PASSED** (Live monitoring updates real-time graphs) |
| `test_low_light_clahe_and_kalman_filter` | `detection/face_detection.py`, `detection/head_pose.py` | **PASSED** (LAB CLAHE + 1D Kalman smoothing) |
| `test_perclos_and_gaze_center_calibration` | `detection/eye_detection.py`, `detection/gaze_tracking.py` | **PASSED** (Rolling PERCLOS + center calibration) |
| `test_note_taking_grace_window_and_alert_evaluator` | `analytics/attention.py` | **PASSED** (Grace window + prolonged alerts) |
| `test_phase2_multi_model_training_and_benchmarking` | `models/train.py`, `models/predict.py`, `analytics/graph.py` | **PASSED** (Rule-Based vs. RF vs. MLP benchmark + ROC) |
| `test_classroom_db_summary_and_batch_reports` | `database/db.py`, `analytics/metrics.py`, `reports/report_generator.py` | **PASSED** (Classroom aggregation + batch CSV & PDF) |
| `test_app_rbac_classroom_and_model_pages` | `app.py` (`AppTest`) | **PASSED** (Light mode default, Instructor RBAC, Classroom & Model pages) |
| `test_browser_camera_snapshot_flow` | `app.py` (`AppTest`) | **PASSED** (`st.camera_input` capture, deduplication & stop flow) |

### 20.2 Live Manual Demonstration Checklist
- [ ] Real webcam ON / OFF & OS permission denial handling
- [ ] Face present vs. student leaving seat (`Face Not Detected`)
- [ ] Looking Left / Right / Up / Down (`Looking Away`)
- [ ] Normal blinking vs. sustained eyes closed (>0.8s)
- [ ] Head tilt (Roll) & varying room lighting / spectacles
- [ ] Simulated Demo Feed fallback verification
- [ ] Windows `setup.bat` & `run.bat` verification on target Windows PC

---

## 21. Limitations

1. **Visual Orientation ≠ Cognitive Learning:** Looking at a monitor does not prove understanding; looking down to write notes in a physical notebook can trigger `Looking Away`.
2. **Environmental Sensitivity:** Poor lighting, strong backlighting, or glare on spectacles can reduce landmark stability.
3. **Approximate Gaze:** Monocular webcams lack infrared corneal reflection hardware, limiting gaze tracking to coarse directional zones.
4. **OS Sandbox / Browser Permissions:** Local desktop Streamlit requires OS camera permissions; cloud deployment requires WebRTC (addressed in Phase 2).

---

## 22. Conclusion

This project successfully delivers both the **Phase 1 Minor Project MVP (`main`)** and the **Phase 2 Major Project Complete System (`major-2`)**: combining real-time 478-landmark tracking, low-light CLAHE enhancement, calibrated EAR & rolling 60s PERCLOS drowsiness tracking, calibrated iris gaze, Kalman-smoothed `solvePnP` head pose, a Note-Taking Grace Window, configurable alerts, non-blocking `@st.fragment` real-time graphs, Browser Camera Snapshot (`st.camera_input`), Multi-Model ML/MLP benchmarking without fabricated metrics, Multi-Student Classroom Overview with Instructor RBAC, SQLite persistence, individual & batch PDF/CSV reports, Docker packaging, and 17 verified automated tests.

---

## 23. References

1. Soukupová, T., & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks*. 21st Computer Vision Winter Workshop (CVWW).
2. Google AI Edge — MediaPipe Face Landmarker Documentation (`ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker`).
3. OpenCV Documentation — Camera Calibration and 3D Reconstruction (`solvePnP`, `Rodrigues`, `RQDecomp3x3`).
4. Streamlit, Plotly, Scikit-learn, and `fpdf2` Official Documentation.
