# Complete Academic Presentation Pack (Minor + Major Project) & 35 Viva Q&A

> **Presentation Structure:** Covers both **Phase 1 (Minor Project MVP on `main`)** and **Phase 2 (Major Project Complete on `major-2`)**.

---

## PART A: 14-Slide PowerPoint Presentation Content

### Slide 1: Project Title
- **Title:** AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning
- **Subtitle:** MCA Final Project Presentation — Phase 1 (`main`) & Phase 2 Complete (`major-2`)
- **Team Members:** [Student Name(s) & Roll Number(s)]
- **Guide:** [Supervisor Name] | **Institution:** [Institution Name]
- **Speaker Note:** Introduce the project as a two-phase effort: today's live working Minor Project MVP and the complete Major Project architecture for the final semester defense.

---

### Slide 2: Introduction & Motivation
- Online and hybrid classes rely on webcams, yet teachers lack clear visual engagement indicators.
- Manually watching 30–60 small video tiles is exhausting and ineffective.
- Computer Vision extracts facial cues non-intrusively from standard laptop cameras.
- **Core Scope Principle:** Our system estimates **observable visual attention indicators only**—it never claims to measure cognitive comprehension or learning.

---

### Slide 3: Problem Statement
- Students with cameras ON may:
  - Look away from the screen (sideways, up, or down)
  - Keep eyes closed due to fatigue (distinct from normal blinking)
  - Leave their seats (`Face Not Detected`)
- Hardware or OS permission failures (`Camera Unavailable`) are often unfairly marked as inattention.
- Teachers lack privacy-preserving, time-weighted analytics and exportable session reports.

---

### Slide 4: Existing vs. Proposed System
| Feature | Existing Video Conferencing | Proposed System |
| :--- | :--- | :--- |
| Visual Feedback | Raw video grid only | Real-time EAR, Gaze, Head Pose & 5 Charts |
| Privacy | Often records video | **Zero raw video saved**; only numeric metrics in SQLite |
| Camera Failures | Ignored or marked absent | Isolated as `Camera Unavailable` (excluded from %) |
| Blink Handling | Often misclassified | Separates normal blinks (0.05–0.45s) from prolonged closure (>0.8s) |

---

### Slide 5: Two-Phase Project Evolution (Minor `main` → Major `major-2`)
| Area | Phase 1: Minor Project (`main`) | Phase 2: Major Project (`major-2` Implemented) |
| :--- | :--- | :--- |
| **Core CV Pipeline** | Webcam + Demo Feed, MediaPipe 478 Landmarks, EAR, Gaze, `solvePnP` Head Pose | + Low-light LAB CLAHE, **PERCLOS**, Gaze center calibration & **Kalman 3D pose** |
| **Classification** | Rule-Based Baseline + 8-frame Temporal Smoothing (6 states) | + **Note-Taking Grace Window**, **Random Forest** & **Neural Network (MLP)** |
| **Analytics & Reports** | Time-weighted metrics, 5 Plotly charts, SQLite, PDF & CSV exports | + `@st.fragment` live graphs, **Classroom Overview**, heatmaps, ROC curves & **Batch PDF/CSV** |
| **Deployment & RBAC** | Local cross-platform scripts (`setup.sh`/`run.sh`, `setup.bat`/`run.bat`) | + **Browser Camera Snapshot** (`st.camera_input`), **Instructor RBAC**, **Docker** |

---

### Slide 6: Features Demonstrated Today (Minor Project MVP)
1. **Live Webcam + Simulated Demo Feed** with disconnect & permission handling.
2. **478-Point Facial & Iris Landmarks** (MediaPipe Tasks `FaceLandmarker`).
3. **EAR & Personalized Calibration** (30-frame open-eye calibration + blink rate).
4. **Approximate Iris Gaze + 3D Head Pose (`solvePnP`)** (Yaw, Pitch, Roll + nose ray).
5. **6-State Temporal Attention Classifier** (`Screen-Oriented`, `Looking Away`, `Eyes Closed`, `Face Not Detected`, `Camera Unavailable`, `Uncertain`).
6. **Streamlit Dark/Light Dashboard + 5 Plotly Charts + SQLite + PDF/CSV Export**.

---

### Slide 7: Technology Stack (Cross-Platform)
- **Language:** Python 3.12 (runs on macOS Apple Silicon, Linux, and Windows)
- **Computer Vision:** OpenCV 4.11 (CLAHE + `solvePnP`), MediaPipe 1.3 (`FaceLandmarker`), NumPy 2.5
- **ML Pipeline:** Scikit-learn 1.10 (`RandomForestClassifier` + `MLPClassifier` Neural Network), Joblib
- **Dashboard & Charts:** Streamlit 1.68 (`@st.fragment`, `st.camera_input`, Light Mode default), Plotly 7.2, Matplotlib 3.11
- **Database & Export:** SQLite 3 (6 tables: `Users`, `Classrooms`, `Sessions`, `AttentionRecords`, `SessionAlerts`, `Reports`), `fpdf2` 2.9, Pandas / PyArrow 26.0
- **Runners & Packaging:** `setup.sh` / `run.sh`, `setup.bat` / `run.bat`, `Dockerfile`

---

### Slide 8: System Architecture
- **Input Layer:** `WebcamManager` (graceful error/disconnect detection + Demo Feed option)
- **Detection Layer:** `FaceDetector` → `EyeDetector` + `GazeTracker` + `HeadPoseEstimator`
- **Decision Layer:** `AttentionClassifier` (temporal window) → Phase 2 `AttentionPredictor` (RF/CNN)
- **Analytics & Storage:** Time-weighted `SessionMetrics` → SQLite DB → 5 Plotly Charts & PDF/CSV Reports

---

### Slide 9: Core Algorithms (EAR & Head Pose)
- **Eye Aspect Ratio (EAR):**
  $$\text{EAR} = \frac{\|P_2 - P_6\| + \|P_3 - P_5\|}{2 \times \|P_1 - P_4\|}$$
  - Normal blink: `0.05s – 0.45s` → counted as blink, **not** penalized as inattention.
  - Prolonged closure: `> 0.80s` → classified as `Eyes Closed`.
- **Head Pose (`cv2.solvePnP`):**
  - Maps 6 canonical 3D face points (nose, chin, eye corners, mouth corners) to 2D landmarks → recovers **Yaw**, **Pitch**, **Roll**.
- **Fair Visual Attention %:**
  - $\frac{\text{Screen-Oriented Duration}}{\text{Total Duration} - \text{Camera Unavailable Duration}} \times 100$

---

### Slide 10: Dashboard & Reporting Demonstration
- **Header:** *AI Student Attention Monitoring System* (Dark & Light Mode toggle)
- **Top Metric Cards:** Session Duration, Face Detection Status, Estimated Visual Attention %, Blink Count
- **5 Real-Time Charts:**
  1. Attention Score vs Time
  2. Blink Frequency vs Time
  3. Head Position Distribution
  4. State & Looking-Away Durations
  5. Session Activity Timeline
- **One-Click Exports:** CSV telemetry & chart-embedded PDF report saved to `Reports` table.

---

### Slide 11: Testing & Honest Verification Results
- **Automated `pytest` + `AppTest` Suite (17/17 Passing on `major-2`):**
  - Core CV: EAR math, blink vs. closure timing, PERCLOS, iris gaze + center calibration, `solvePnP` + Kalman smoothing, `FaceLandmarker` + low-light CLAHE.
  - Analytics & ML: 6-state temporal smoothing, Note-Taking Grace Window, `SessionAlertEvaluator`, `Camera Unavailable` denominator exclusion, multi-model benchmark (Rule-Based vs. RF vs. MLP + ROC).
  - Persistence, Reports & UI: SQLite classrooms/alerts, individual & batch classroom CSV/PDF exports, live real-time graphs, Instructor RBAC, and Browser Camera Snapshot (`st.camera_input`).
- **Academic Honesty:** Without a user-collected or uploaded CSV, the app transparently reports itself as a **Rule-Based Prototype** with zero fabricated ML accuracy.

---

### Slide 12: Phase 2 — Major Project Implementation (`major-2` Complete)
1. **Multi-Model ML Training & Benchmarking:** Interactive sample capture + CSV upload, stratified training & comparison of **Rule-Based Baseline**, **Random Forest**, and **Neural Network (MLP)** (`models/train.py`).
2. **Enhanced CV Pipeline:** LAB-space low-light CLAHE, rolling 60s PERCLOS drowsiness index, calibrated gaze center, and Kalman-filtered 3D head pose.
3. **Multi-Student Classroom View & RBAC:** Instructor PIN unlock (`2026`), student comparison bar chart, Student × Session heatmap, alerts log, and batch classroom CSV/PDF reports.
4. **Browser Camera Snapshot & Docker:** Native `st.camera_input` + image upload fallback and `Dockerfile` for cloud deployment.
5. **Note-Taking Grace Window:** Configurable grace timer preventing brief downward glances from triggering false `Looking Away` penalties.

---

### Slide 13: Limitations & Ethical Considerations
- **Visual ≠ Cognitive:** Staring at a screen does not guarantee understanding; looking down to write notes does not mean disengagement.
- **Environmental Factors:** Low lighting, backlighting, and spectacle glare affect landmark precision.
- **Privacy Guarantee:** Raw webcam video is processed in RAM only and never saved; metrics are stored with explicit consent.

---

### Slide 14: Conclusion
- **Phase 1 (`main`):** Delivered a clean, tested, cross-platform Computer Vision MVP with live dashboard, SQLite history, and PDF/CSV reports.
- **Phase 2 (`major-2`):** Completed with CLAHE low-light enhancement, PERCLOS, Kalman head pose, Note-Taking Grace Window, alerts, Browser Camera Snapshot, Multi-Model RF/MLP benchmarking, Instructor RBAC Classroom Overview, Batch PDF/CSV reports, Docker packaging, and 17/17 passing tests.
- **Thank You!** Ready for Live Demonstration & Viva Questions.

---

## PART B: 35 Viva Questions and Answers (Minor & Major Defense)

1. **What is the difference between your Minor Project (Phase 1) and Major Project (Phase 2)?**  
   In Phase 1 (Minor), we built the complete working Computer Vision MVP using MediaPipe FaceLandmarker, EAR, iris gaze, `solvePnP` head pose, temporal rule-based classification, Streamlit dashboard, SQLite storage, and PDF/CSV reports. In Phase 2 (Major), we will train and benchmark Random Forest and PyTorch CNN models on real labelled datasets, add multi-student WebRTC classroom support, role-based instructor login, and cloud deployment.

2. **Why did you build a rule-based baseline first instead of jumping straight to a CNN?**  
   Within a rapid prototype timeline, a geometric rule-based baseline (EAR + iris ratio + `solvePnP`) is explainable, runs smoothly on CPU without GPU hardware, requires zero fabricated training accuracy, and provides a solid benchmark to compare against ML/DL models in Phase 2.

3. **What is Computer Vision?**  
   Computer Vision is a branch of Artificial Intelligence that enables software to extract structured information and meaning from digital images and video streams.

4. **What is Deep Learning?**  
   Deep Learning is a subset of Machine Learning that uses multi-layered neural networks (such as CNNs) to automatically learn hierarchical feature representations from raw data.

5. **What is MediaPipe and why did you use `FaceLandmarker` Tasks API?**  
   MediaPipe is Google's cross-platform framework for real-time ML pipelines. Newer MediaPipe versions (1.x) use the `mp.tasks.vision.FaceLandmarker` API instead of legacy `mp.solutions`, providing 478 3D facial and iris landmarks on CPU via XNNPACK.

6. **What is OpenCV?**  
   OpenCV (Open Source Computer Vision Library) is an open-source library used here for webcam capture (`VideoCapture`), frame color conversion, landmark overlay drawing, and 3D head pose geometry (`solvePnP`).

7. **What is Eye Aspect Ratio (EAR) and write its formula?**  
   EAR is a geometric ratio measuring eye openness: $\text{EAR} = \frac{\|P_2-P_6\| + \|P_3-P_5\|}{2 \times \|P_1-P_4\|}$, where $P_1, P_4$ are eye corners and $P_2, P_6, P_3, P_5$ are upper/lower eyelid landmarks.

8. **How do you distinguish a normal eye blink from prolonged eye closure?**  
   By tracking closure duration: brief EAR drops lasting `0.05s–0.45s` are counted as normal blinks without penalizing attention, whereas closures lasting longer than `0.80s` trigger the `Eyes Closed` state.

9. **Why does your system include 30-frame EAR calibration?**  
   Natural eye openness varies from person to person; calibrating over 30 open-eye frames sets a personalized threshold (`median * 0.72`) rather than relying on a single hardcoded threshold.

10. **How does approximate gaze tracking work in your project?**  
    Using the 478-landmark model, we compute the normalized horizontal and vertical position of the iris center inside each eye's contour box (`Looking Center`, `Left`, `Right`, `Up`, `Down`, or `Unknown`).

11. **Why do you call it *approximate* gaze tracking?**  
    Standard laptop webcams lack infrared corneal reflection hardware, so iris-box ratios can estimate coarse gaze direction rather than exact screen pixel coordinates.

12. **What is Head Pose Estimation and what are Yaw, Pitch, and Roll?**  
    Head pose estimation computes 3D head orientation relative to the camera: **Yaw** (turning left/right), **Pitch** (tilting up/down), and **Roll** (tilting sideways toward a shoulder).

13. **How does `cv2.solvePnP` compute head pose?**  
    `solvePnP` matches 6 known 3D canonical facial model points (nose tip, chin, eye corners, mouth corners) against their detected 2D pixel coordinates, then `Rodrigues` and `RQDecomp3x3` extract Euler angles.

14. **How do you handle multiple faces appearing in the webcam frame?**  
    Conservatively: `FaceDetector` picks the largest face bounding box for telemetry while setting `multiple_faces=True`, causing `AttentionClassifier` to classify the state as `Uncertain`.

15. **What is temporal smoothing and why is it necessary?**  
    Temporal smoothing applies a sliding-window majority vote (8 frames) over raw frame predictions so single-frame landmark jitter does not cause flickering state transitions.

16. **Why is `Camera Unavailable` treated separately from `Face Not Detected`?**  
    A disconnected camera or denied OS permission is a technical outage, not student inattention. Separating it ensures `Camera Unavailable` time is excluded from the Visual Attention % denominator.

17. **Why do you compute time-weighted metrics instead of frame-count percentages?**  
    Webcam frame rates fluctuate under CPU load. Weighting each observation by actual elapsed seconds (`dt`) yields accurate durations regardless of FPS variations.

18. **How does your system protect student privacy?**  
    Raw webcam frames are processed in memory and discarded immediately; no video or images are saved. Only timestamped numeric metrics are written to SQLite.

19. **What tables exist in your SQLite database?**  
    Four normalized tables: `Users`, `Sessions`, `AttentionRecords` (indexed on `session_id, timestamp`), and `Reports`.

20. **Why do you include a *Simulated Demo Feed* in the dashboard?**  
    If a demonstration machine lacks a webcam or blocks OS camera permissions (such as restricted environments), the explicit *Simulated Demo Feed* lets examiners verify all charts, SQLite logging, and PDF exports immediately.

21. **How does `models/train.py` work without fabricating data?**  
    It reads a real labelled CSV at `datasets/processed/attention_features.csv`, performs a stratified 80/20 split, fits a `StandardScaler + RandomForestClassifier` pipeline, and saves real accuracy, precision, recall, F1, and `confusion_matrix.png`. Until a dataset is provided, the UI honestly shows `Prototype (Rule-Based)`.

22. **What is a CNN and how will you use it in Phase 2 (Major Project)?**  
    A Convolutional Neural Network uses learnable spatial filters to extract features directly from image pixels. In Phase 2, we can train a lightweight PyTorch CNN on cropped eye/face patches (e.g., MRL Eye Dataset) to classify eye state or head orientation under challenging lighting.

23. **Which public datasets are suitable for Phase 2 training?**  
    *MRL Eye Dataset* and *CEW* for eye open/closed classification; *MPIIGaze* and *GazeCapture* for gaze estimation; *BIWI* and *AFLW2000* for 3D head pose evaluation (subject to dataset licenses).

24. **What are Accuracy, Precision, Recall, and F1-Score?**  
    - **Accuracy:** $(TP + TN) / \text{Total}$  
    - **Precision:** $TP / (TP + FP)$  
    - **Recall:** $TP / (TP + FN)$  
    - **F1-Score:** $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$

25. **What is a Confusion Matrix?**  
    A matrix comparing true class labels (rows) against predicted class labels (columns), revealing exactly which classes are confused with one another.

26. **Why do you use cross-platform `.sh` and `.bat` scripts?**  
    Team members and examiners use macOS, Linux, and Windows. Providing `setup.sh`/`run.sh` and `setup.bat`/`run.bat` automates `.venv` creation, dependency installation, model checks, and one-command startup across all three OSes.

27. **Why did you use Python 3.12 instead of Python 3.15?**  
    Newer Python releases like 3.15 may lack prebuilt binary wheels for computer-vision libraries like MediaPipe; Python 3.11/3.12 ensures stable, fast wheel installation across platforms.

28. **How are PDF reports generated in your project?**  
    `reports/report_generator.py` uses `fpdf2` and Matplotlib to render session metadata, time-weighted attention statistics, head-position breakdown, a 2-panel summary chart PNG, and honest classifier status into a downloadable PDF.

29. **What are the 5 charts displayed on the Streamlit dashboard?**  
    1) Attention Score vs Time, 2) Blink Frequency vs Time, 3) Head Position Distribution, 4) State & Looking-Away Durations, and 5) Session Activity Timeline.

30. **Why does the system NOT claim to measure learning or listening?**  
    Computer vision only observes physical cues (head angle, eye openness, gaze direction). A student looking down to take notes may still be deeply attentive, while a student staring at the screen may be daydreaming.

31. **What happens if a student wears spectacles?**  
    MediaPipe generally detects landmarks through clear glasses, though strong lens glare or thick frames can reduce EAR or iris precision—which is a documented limitation and a target for Phase 2 low-light/glare testing.

32. **How do you prevent false positives when a student glances down briefly to write notes?**  
    Short glances are partially buffered by the 8-frame temporal smoother in Phase 1, and in Phase 2 (Major Project) we plan to add an explicit configurable Note-Taking Grace Window.

33. **How can this run on the cloud for multiple students in Phase 2?**  
    Local `cv2.VideoCapture(0)` accesses the host machine's camera. For cloud deployment in Phase 2, we will use `streamlit-webrtc` to stream webcam frames securely from each student's browser to the backend.

34. **What automated tests did you write to verify the project?**  
    Eight `pytest` unit tests covering EAR math, blink vs. closure timing, iris gaze directions, `solvePnP` head pose, `FaceLandmarker` blank-frame handling, 6-state temporal smoothing, denominator exclusion of `Camera Unavailable`, SQLite CRUD, and PDF/CSV export, plus a Streamlit `AppTest` UI smoke test.

35. **What is the biggest technical lesson learned during this project?**  
    Building a reliable, honest, end-to-end engineering pipeline—with clean module separation, accurate time-weighted metrics, privacy-preserving storage, and verified tests—is far more valuable than chasing unverified deep-learning accuracy numbers.
