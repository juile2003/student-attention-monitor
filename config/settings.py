"""Central configuration settings for the AI Student Attention Monitoring System."""

import os
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "database"
DB_PATH = DATA_DIR / "attention_monitor.db"
REPORTS_DIR = BASE_DIR / "reports" / "exports"
MODELS_DIR = BASE_DIR / "models" / "saved_model"
FACE_LANDMARKER_TASK_PATH = MODELS_DIR / "face_landmarker.task"
DATASETS_DIR = BASE_DIR / "datasets"

# Ensure output directories exist
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Webcam & capture settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 15
CAMERA_DISCONNECT_GRACE_SEC = 2.0

# Phase 2 Low-light adaptive preprocessing (CLAHE)
LOW_LIGHT_LUMA_THRESHOLD = 85.0
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# MediaPipe Face Landmarker / Face Mesh settings
MAX_NUM_FACES = 2  # Conservative handling when multiple faces appear
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# MediaPipe 478-landmark indices (6 points per eye ordered P1..P6 for EAR)
# P1: outer/inner corner, P2/P3: upper lid, P4: opposite corner, P5/P6: lower lid
LEFT_EYE_EAR_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR_INDICES = [33, 160, 158, 133, 153, 144]

# Extended eye contour indices for gaze bounding & visualization
LEFT_EYE_CONTOUR_INDICES = [
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
]
RIGHT_EYE_CONTOUR_INDICES = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
]

# Iris landmark indices (available in 478-landmark MediaPipe Face Landmarker / refined FaceMesh)
LEFT_IRIS_INDICES = [473, 474, 475, 476, 477]   # 473 is iris center
RIGHT_IRIS_INDICES = [468, 469, 470, 471, 472]  # 468 is iris center

# Eye Aspect Ratio (EAR) & blink detection thresholds
DEFAULT_EAR_THRESHOLD = 0.21
CALIBRATION_EAR_MULTIPLIER = 0.72
CALIBRATION_FRAMES = 30
BLINK_MIN_DURATION_SEC = 0.05
BLINK_MAX_DURATION_SEC = 0.45
EYE_CLOSURE_MIN_DURATION_SEC = 0.80  # Longer than a normal blink

# Gaze estimation thresholds (normalized iris position within eye box)
GAZE_LEFT_THRESHOLD = 0.38
GAZE_RIGHT_THRESHOLD = 0.62
GAZE_UP_THRESHOLD = 0.35
GAZE_DOWN_THRESHOLD = 0.65

# Head pose thresholds (degrees)
HEAD_YAW_THRESHOLD_DEG = 20.0
HEAD_PITCH_UP_THRESHOLD_DEG = 18.0
HEAD_PITCH_DOWN_THRESHOLD_DEG = -18.0
HEAD_ROLL_THRESHOLD_DEG = 25.0

# Attention classification states
STATE_SCREEN_ORIENTED = "Screen-Oriented"
STATE_LOOKING_AWAY = "Looking Away"
STATE_EYES_CLOSED = "Eyes Closed"
STATE_FACE_NOT_DETECTED = "Face Not Detected"
STATE_CAMERA_UNAVAILABLE = "Camera Unavailable"
STATE_UNCERTAIN = "Uncertain"

ATTENTION_STATES = [
    STATE_SCREEN_ORIENTED,
    STATE_LOOKING_AWAY,
    STATE_EYES_CLOSED,
    STATE_FACE_NOT_DETECTED,
    STATE_CAMERA_UNAVAILABLE,
    STATE_UNCERTAIN,
]

# Temporal smoothing settings
TEMPORAL_WINDOW_SIZE = 8
TEMPORAL_HYSTERESIS_MIN_SHARE = 0.50

# Phase 2 PERCLOS, Note-Taking Grace Window, and Alert Rules
PERCLOS_WINDOW_SEC = 60.0
PERCLOS_ALERT_THRESHOLD_PCT = 15.0
NOTE_TAKING_GRACE_SEC = 4.0
NOTE_TAKING_PITCH_MIN_DEG = -35.0
LOOKING_AWAY_ALERT_SEC = 10.0
FACE_ABSENT_ALERT_SEC = 15.0

# Phase 2 Instructor RBAC PIN (overridable via environment variable)
DEFAULT_INSTRUCTOR_PIN = os.environ.get("ATTENTION_INSTRUCTOR_PIN", "2026")

# Color palette (hex) for consistent dashboard & chart styling
STATE_COLORS = {
    STATE_SCREEN_ORIENTED: "#10B981",
    STATE_LOOKING_AWAY: "#F59E0B",
    STATE_EYES_CLOSED: "#EF4444",
    STATE_FACE_NOT_DETECTED: "#6B7280",
    STATE_CAMERA_UNAVAILABLE: "#374151",
    STATE_UNCERTAIN: "#8B5CF6",
}
