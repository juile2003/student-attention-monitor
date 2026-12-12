"""Head pose estimation (Yaw, Pitch, Roll) using OpenCV solvePnP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import (
    HEAD_PITCH_DOWN_THRESHOLD_DEG,
    HEAD_PITCH_UP_THRESHOLD_DEG,
    HEAD_ROLL_THRESHOLD_DEG,
    HEAD_YAW_THRESHOLD_DEG,
)

# Canonical 3D facial model points (in mm, approximate human proportions)
# Landmarks: Nose tip (1), Chin (152), Left eye outer (263), Right eye outer (33),
# Left mouth corner (287), Right mouth corner (57)
MODEL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),         # Nose tip
        (0.0, -63.6, -12.5),     # Chin
        (-43.3, 32.7, -26.0),    # Left eye outer corner
        (43.3, 32.7, -26.0),     # Right eye outer corner
        (-28.9, -28.9, -24.1),   # Left mouth corner
        (28.9, -28.9, -24.1),    # Right mouth corner
    ],
    dtype=np.float64,
)

POSE_LANDMARK_INDICES = [1, 152, 263, 33, 287, 57]


@dataclass
class HeadPoseResult:
    """Estimated 3D head orientation angles and direction label."""

    yaw: float
    pitch: float
    roll: float
    direction: str  # Forward, Left, Right, Up, Down, Tilted, Unknown
    valid: bool
    rotation_vec: Optional[np.ndarray] = None
    translation_vec: Optional[np.ndarray] = None


def _normalize_angle(deg: float) -> float:
    """Normalize an angle in degrees to [-90, 90] or [-180, 180] smoothly."""
    angle = (deg + 180.0) % 360.0 - 180.0
    if angle > 90.0:
        angle = 180.0 - angle
    elif angle < -90.0:
        angle = -180.0 - angle
    return float(angle)


class ScalarKalmanFilter:
    """Lightweight 1D Kalman filter for smoothing 3D head pose Euler angles."""

    def __init__(self, process_noise: float = 0.08, measurement_noise: float = 1.2) -> None:
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.x: Optional[float] = None
        self.p: float = 1.0

    def reset(self) -> None:
        self.x = None
        self.p = 1.0

    def update(self, measurement: float) -> float:
        z = float(measurement)
        if self.x is None:
            self.x = z
            return self.x
        # Predict
        self.p = self.p + self.q
        # Update
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (z - self.x)
        self.p = (1.0 - k) * self.p
        return float(self.x)


class HeadPoseEstimator:
    """Estimates head Yaw, Pitch, and Roll using 6 facial landmarks and solvePnP."""

    def __init__(
        self,
        yaw_thresh: float = HEAD_YAW_THRESHOLD_DEG,
        pitch_up_thresh: float = HEAD_PITCH_UP_THRESHOLD_DEG,
        pitch_down_thresh: float = HEAD_PITCH_DOWN_THRESHOLD_DEG,
        roll_thresh: float = HEAD_ROLL_THRESHOLD_DEG,
        use_kalman: bool = True,
    ) -> None:
        self.yaw_thresh = yaw_thresh
        self.pitch_up_thresh = pitch_up_thresh
        self.pitch_down_thresh = pitch_down_thresh
        self.roll_thresh = roll_thresh
        self.use_kalman = use_kalman
        self._kalman_yaw = ScalarKalmanFilter()
        self._kalman_pitch = ScalarKalmanFilter()
        self._kalman_roll = ScalarKalmanFilter()

    def reset_filter(self) -> None:
        """Reset Kalman angle filters between sessions."""
        self._kalman_yaw.reset()
        self._kalman_pitch.reset()
        self._kalman_roll.reset()

    def estimate(
        self,
        landmarks_px: Optional[np.ndarray],
        frame_shape: Tuple[int, int],
    ) -> HeadPoseResult:
        """Compute head pose angles from pixel landmarks and frame dimensions (H, W)."""
        if landmarks_px is None or len(landmarks_px) < 468:
            return HeadPoseResult(
                yaw=0.0, pitch=0.0, roll=0.0, direction="Unknown", valid=False
            )

        height, width = frame_shape[:2]
        image_2d_points = np.array(
            [landmarks_px[idx, :2] for idx in POSE_LANDMARK_INDICES],
            dtype=np.float64,
        )

        focal_length = float(width)
        center = (width / 2.0, height / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vec, translation_vec = cv2.solvePnP(
            MODEL_3D_POINTS,
            image_2d_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return HeadPoseResult(
                yaw=0.0, pitch=0.0, roll=0.0, direction="Unknown", valid=False
            )

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)

        pitch = _normalize_angle(angles[0])
        yaw = _normalize_angle(angles[1])
        roll = _normalize_angle(angles[2])

        if self.use_kalman:
            yaw = self._kalman_yaw.update(yaw)
            pitch = self._kalman_pitch.update(pitch)
            roll = self._kalman_roll.update(roll)

        direction = self._classify_direction(yaw, pitch, roll)
        return HeadPoseResult(
            yaw=round(yaw, 2),
            pitch=round(pitch, 2),
            roll=round(roll, 2),
            direction=direction,
            valid=True,
            rotation_vec=rotation_vec,
            translation_vec=translation_vec,
        )

    def _classify_direction(self, yaw: float, pitch: float, roll: float) -> str:
        if yaw > self.yaw_thresh:
            return "Looking Right"
        if yaw < -self.yaw_thresh:
            return "Looking Left"
        if pitch > self.pitch_up_thresh:
            return "Looking Up"
        if pitch < self.pitch_down_thresh:
            return "Looking Down"
        if abs(roll) > self.roll_thresh:
            return "Head Tilted"
        return "Forward"

    @staticmethod
    def draw_axes(
        frame_bgr: np.ndarray,
        landmarks_px: Optional[np.ndarray],
        pose_result: HeadPoseResult,
    ) -> np.ndarray:
        """Project a nose direction ray onto the image for intuitive head pose visualization."""
        annotated = frame_bgr.copy()
        if (
            not pose_result.valid
            or landmarks_px is None
            or pose_result.rotation_vec is None
            or pose_result.translation_vec is None
        ):
            return annotated

        height, width = annotated.shape[:2]
        focal_length = float(width)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, width / 2.0],
                [0.0, focal_length, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        nose_end_3d = np.array([(0.0, 0.0, 80.0)], dtype=np.float64)
        nose_end_2d, _ = cv2.projectPoints(
            nose_end_3d,
            pose_result.rotation_vec,
            pose_result.translation_vec,
            camera_matrix,
            dist_coeffs,
        )
        p1 = (int(landmarks_px[1, 0]), int(landmarks_px[1, 1]))
        p2 = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))
        cv2.line(annotated, p1, p2, (255, 190, 0), 3)
        cv2.circle(annotated, p1, 4, (0, 255, 255), -1)
        return annotated
