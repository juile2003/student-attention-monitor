"""Unit tests for CV detection modules (EAR, Blink, Gaze, Head Pose, FaceDetector)."""

import numpy as np

from config.settings import LEFT_EYE_EAR_INDICES, LEFT_IRIS_INDICES, RIGHT_EYE_EAR_INDICES, RIGHT_IRIS_INDICES
from detection.eye_detection import EyeDetector, compute_ear
from detection.face_detection import FaceDetector
from detection.gaze_tracking import GazeTracker
from detection.head_pose import HeadPoseEstimator, POSE_LANDMARK_INDICES


def _make_blank_landmarks() -> np.ndarray:
    pts = np.zeros((478, 3), dtype=np.float64)
    return pts


def test_compute_ear_open_vs_closed():
    open_eye = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, -8.0, 0.0],
            [20.0, -8.0, 0.0],
            [30.0, 0.0, 0.0],
            [20.0, 8.0, 0.0],
            [10.0, 8.0, 0.0],
        ]
    )
    closed_eye = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, -1.0, 0.0],
            [20.0, -1.0, 0.0],
            [30.0, 0.0, 0.0],
            [20.0, 1.0, 0.0],
            [10.0, 1.0, 0.0],
        ]
    )
    ear_open = compute_ear(open_eye)
    ear_closed = compute_ear(closed_eye)
    assert ear_open > 0.45
    assert ear_closed < 0.10


def test_eye_detector_blink_vs_prolonged_closure():
    detector = EyeDetector(
        ear_threshold=0.22,
        blink_min_duration_sec=0.05,
        blink_max_duration_sec=0.45,
        eye_closure_min_duration_sec=0.80,
    )
    pts_open = _make_blank_landmarks()
    for eye_idx, x0 in ((LEFT_EYE_EAR_INDICES, 200.0), (RIGHT_EYE_EAR_INDICES, 100.0)):
        coords = [
            [x0, 100.0, 0.0],
            [x0 + 10.0, 91.0, 0.0],
            [x0 + 20.0, 91.0, 0.0],
            [x0 + 30.0, 100.0, 0.0],
            [x0 + 20.0, 109.0, 0.0],
            [x0 + 10.0, 109.0, 0.0],
        ]
        for idx, c in zip(eye_idx, coords):
            pts_open[idx] = c

    pts_closed = pts_open.copy()
    for eye_idx, x0 in ((LEFT_EYE_EAR_INDICES, 200.0), (RIGHT_EYE_EAR_INDICES, 100.0)):
        coords = [
            [x0, 100.0, 0.0],
            [x0 + 10.0, 99.0, 0.0],
            [x0 + 20.0, 99.0, 0.0],
            [x0 + 30.0, 100.0, 0.0],
            [x0 + 20.0, 101.0, 0.0],
            [x0 + 10.0, 101.0, 0.0],
        ]
        for idx, c in zip(eye_idx, coords):
            pts_closed[idx] = c

    # Open -> short closure (0.15s) -> Open => 1 blink, not "Closed"
    res1 = detector.update(pts_open, timestamp=1.0)
    assert res1.eye_state == "Open"
    res2 = detector.update(pts_closed, timestamp=1.10)
    assert res2.eye_state == "Blinking"
    res3 = detector.update(pts_open, timestamp=1.25)
    assert res3.eye_state == "Open"
    assert res3.blink_count == 1

    # Prolonged closure (1.0s) => "Closed"
    detector.update(pts_closed, timestamp=2.0)
    res_long = detector.update(pts_closed, timestamp=3.0)
    assert res_long.eye_state == "Closed"
    assert res_long.is_closed is True


def test_gaze_tracker_directions():
    pts = _make_blank_landmarks()
    for eye_idx, x0 in ((LEFT_EYE_EAR_INDICES, 200.0), (RIGHT_EYE_EAR_INDICES, 100.0)):
        coords = [
            [x0, 100.0, 0.0],
            [x0 + 10.0, 92.0, 0.0],
            [x0 + 20.0, 92.0, 0.0],
            [x0 + 30.0, 100.0, 0.0],
            [x0 + 20.0, 108.0, 0.0],
            [x0 + 10.0, 108.0, 0.0],
        ]
        for idx, c in zip(eye_idx, coords):
            pts[idx] = c

    tracker = GazeTracker()

    # Center
    pts[LEFT_IRIS_INDICES[0]] = [215.0, 100.0, 0.0]
    pts[RIGHT_IRIS_INDICES[0]] = [115.0, 100.0, 0.0]
    assert tracker.estimate(pts).direction == "Looking Center"

    # Left
    pts[LEFT_IRIS_INDICES[0]] = [205.0, 100.0, 0.0]
    pts[RIGHT_IRIS_INDICES[0]] = [105.0, 100.0, 0.0]
    assert tracker.estimate(pts).direction == "Looking Left"

    # Right
    pts[LEFT_IRIS_INDICES[0]] = [225.0, 100.0, 0.0]
    pts[RIGHT_IRIS_INDICES[0]] = [125.0, 100.0, 0.0]
    assert tracker.estimate(pts).direction == "Looking Right"


def test_head_pose_estimator_runs_on_frontal_points():
    pts = _make_blank_landmarks()
    # Approximate frontal 2D projections on 640x480
    frontal_2d = [
        (320.0, 240.0),  # Nose
        (320.0, 340.0),  # Chin
        (260.0, 195.0),  # Left eye outer
        (380.0, 195.0),  # Right eye outer
        (280.0, 290.0),  # Left mouth
        (360.0, 290.0),  # Right mouth
    ]
    for idx, (x, y) in zip(POSE_LANDMARK_INDICES, frontal_2d):
        pts[idx] = [x, y, 0.0]

    estimator = HeadPoseEstimator()
    pose = estimator.estimate(pts, frame_shape=(480, 640))
    assert pose.valid is True
    assert isinstance(pose.yaw, float)
    assert isinstance(pose.pitch, float)
    assert isinstance(pose.roll, float)


def test_face_detector_handles_blank_frame():
    detector = FaceDetector()
    try:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.detect(blank)
        assert res.face_detected is False
        assert res.face_count == 0
    finally:
        detector.close()
