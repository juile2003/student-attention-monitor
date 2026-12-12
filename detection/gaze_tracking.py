"""Approximate gaze direction estimation using iris and eye-corner landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config.settings import (
    GAZE_DOWN_THRESHOLD,
    GAZE_LEFT_THRESHOLD,
    GAZE_RIGHT_THRESHOLD,
    GAZE_UP_THRESHOLD,
    LEFT_EYE_EAR_INDICES,
    LEFT_IRIS_INDICES,
    RIGHT_EYE_EAR_INDICES,
    RIGHT_IRIS_INDICES,
)


@dataclass
class GazeResult:
    """Approximate iris-based gaze direction estimate."""

    direction: str  # Looking Center / Left / Right / Up / Down / Unknown
    horizontal_ratio: float
    vertical_ratio: float
    available: bool


class GazeTracker:
    """
    Estimates approximate gaze direction from relative iris position inside each eye box.

    Note: Webcam-based iris ratio is an approximate indicator, not precision eye tracking.
    """

    def __init__(
        self,
        left_thresh: float = GAZE_LEFT_THRESHOLD,
        right_thresh: float = GAZE_RIGHT_THRESHOLD,
        up_thresh: float = GAZE_UP_THRESHOLD,
        down_thresh: float = GAZE_DOWN_THRESHOLD,
    ) -> None:
        self.left_thresh = left_thresh
        self.right_thresh = right_thresh
        self.up_thresh = up_thresh
        self.down_thresh = down_thresh
        self.center_h_offset: float = 0.0
        self.center_v_offset: float = 0.0

    def calibrate_center(self, observed_h_ratio: float, observed_v_ratio: float) -> None:
        """Store personal screen-center iris offset relative to canonical (0.5, 0.5)."""
        self.center_h_offset = float(np.clip(observed_h_ratio - 0.5, -0.20, 0.20))
        self.center_v_offset = float(np.clip(observed_v_ratio - 0.5, -0.20, 0.20))

    def reset_calibration(self) -> None:
        """Reset personalized gaze center offsets."""
        self.center_h_offset = 0.0
        self.center_v_offset = 0.0

    @staticmethod
    def _eye_iris_ratios(
        landmarks_px: np.ndarray,
        eye_indices: list[int],
        iris_center_idx: int,
    ) -> Optional[tuple[float, float]]:
        eye_pts = landmarks_px[eye_indices, :2]
        iris_pt = landmarks_px[iris_center_idx, :2]

        min_x, min_y = np.min(eye_pts, axis=0)
        max_x, max_y = np.max(eye_pts, axis=0)
        box_w = max_x - min_x
        box_h = max_y - min_y
        if box_w <= 2.0 or box_h <= 1.0:
            return None

        h_ratio = float(np.clip((iris_pt[0] - min_x) / box_w, 0.0, 1.0))
        v_ratio = float(np.clip((iris_pt[1] - min_y) / box_h, 0.0, 1.0))
        return h_ratio, v_ratio

    def estimate(
        self,
        landmarks_px: Optional[np.ndarray],
        eyes_closed: bool = False,
    ) -> GazeResult:
        """Estimate approximate gaze direction from 478-landmark MediaPipe output."""
        if (
            landmarks_px is None
            or len(landmarks_px) < 478
            or eyes_closed
        ):
            return GazeResult(
                direction="Unknown",
                horizontal_ratio=0.5,
                vertical_ratio=0.5,
                available=False,
            )

        left_ratios = self._eye_iris_ratios(
            landmarks_px, LEFT_EYE_EAR_INDICES, LEFT_IRIS_INDICES[0]
        )
        right_ratios = self._eye_iris_ratios(
            landmarks_px, RIGHT_EYE_EAR_INDICES, RIGHT_IRIS_INDICES[0]
        )

        valid = [r for r in (left_ratios, right_ratios) if r is not None]
        if not valid:
            return GazeResult(
                direction="Unknown",
                horizontal_ratio=0.5,
                vertical_ratio=0.5,
                available=False,
            )

        raw_h = float(np.mean([r[0] for r in valid]))
        raw_v = float(np.mean([r[1] for r in valid]))
        h_ratio = float(np.clip(raw_h - self.center_h_offset, 0.0, 1.0))
        v_ratio = float(np.clip(raw_v - self.center_v_offset, 0.0, 1.0))

        if h_ratio < self.left_thresh:
            direction = "Looking Left"
        elif h_ratio > self.right_thresh:
            direction = "Looking Right"
        elif v_ratio < self.up_thresh:
            direction = "Looking Up"
        elif v_ratio > self.down_thresh:
            direction = "Looking Down"
        else:
            direction = "Looking Center"

        return GazeResult(
            direction=direction,
            horizontal_ratio=round(h_ratio, 3),
            vertical_ratio=round(v_ratio, 3),
            available=True,
        )
