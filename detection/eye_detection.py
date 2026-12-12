"""Eye detection, Eye Aspect Ratio (EAR) calculation, calibration, and blink tracking."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

from config.settings import (
    BLINK_MAX_DURATION_SEC,
    BLINK_MIN_DURATION_SEC,
    CALIBRATION_EAR_MULTIPLIER,
    CALIBRATION_FRAMES,
    DEFAULT_EAR_THRESHOLD,
    EYE_CLOSURE_MIN_DURATION_SEC,
    LEFT_EYE_EAR_INDICES,
    PERCLOS_WINDOW_SEC,
    RIGHT_EYE_EAR_INDICES,
)


@dataclass
class EyeDetectionResult:
    """Output metrics from eye aspect ratio and blink analysis."""

    left_ear: float
    right_ear: float
    avg_ear: float
    ear_threshold: float
    is_closed: bool
    eye_state: str  # "Open", "Blinking", "Closed", "Unknown"
    blink_count: int
    blink_rate_per_min: float
    closed_duration_sec: float
    calibrated: bool
    calibration_progress: float  # 0.0 to 1.0
    perclos_pct: float = 0.0


def compute_ear(eye_points: np.ndarray) -> float:
    """
    Compute Eye Aspect Ratio (EAR) for 6 ordered eye landmarks [P1..P6].

    Formula:
        EAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||)
    """
    if eye_points is None or len(eye_points) < 6:
        return 0.0
    pts = np.asarray(eye_points[:, :2], dtype=np.float64)
    vertical_1 = np.linalg.norm(pts[1] - pts[5])
    vertical_2 = np.linalg.norm(pts[2] - pts[4])
    horizontal = np.linalg.norm(pts[0] - pts[3])
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


class EyeDetector:
    """Tracks EAR, blinks, prolonged eye closures, and optional user EAR calibration."""

    def __init__(
        self,
        ear_threshold: float = DEFAULT_EAR_THRESHOLD,
        blink_min_duration_sec: float = BLINK_MIN_DURATION_SEC,
        blink_max_duration_sec: float = BLINK_MAX_DURATION_SEC,
        eye_closure_min_duration_sec: float = EYE_CLOSURE_MIN_DURATION_SEC,
        calibration_frames: int = CALIBRATION_FRAMES,
    ) -> None:
        self.ear_threshold = float(ear_threshold)
        self.blink_min_duration_sec = blink_min_duration_sec
        self.blink_max_duration_sec = blink_max_duration_sec
        self.eye_closure_min_duration_sec = eye_closure_min_duration_sec
        self.calibration_frames = calibration_frames

        self.blink_count: int = 0
        self._blink_timestamps: Deque[float] = deque()
        self._perclos_samples: Deque[tuple[float, bool]] = deque()
        self._closed_since: Optional[float] = None
        self._calibrating: bool = False
        self._calibrated: bool = False
        self._calibration_samples: list[float] = []

    def reset(self) -> None:
        """Reset blink counters and closure timers for a new session."""
        self.blink_count = 0
        self._blink_timestamps.clear()
        self._perclos_samples.clear()
        self._closed_since = None

    def start_calibration(self) -> None:
        """Start collecting open-eye EAR samples to personalize the threshold."""
        self._calibrating = True
        self._calibrated = False
        self._calibration_samples.clear()

    def _prune_old_blinks(self, now: float, window_sec: float = 60.0) -> None:
        while self._blink_timestamps and (now - self._blink_timestamps[0]) > window_sec:
            self._blink_timestamps.popleft()

    def _update_perclos(self, now: float, below_threshold: bool, window_sec: float = PERCLOS_WINDOW_SEC) -> float:
        self._perclos_samples.append((now, below_threshold))
        while self._perclos_samples and (now - self._perclos_samples[0][0]) > window_sec:
            self._perclos_samples.popleft()
        if not self._perclos_samples:
            return 0.0
        closed_cnt = sum(1 for _, closed in self._perclos_samples if closed)
        return round((closed_cnt / len(self._perclos_samples)) * 100.0, 1)

    def update(
        self,
        landmarks_px: Optional[np.ndarray],
        timestamp: Optional[float] = None,
    ) -> EyeDetectionResult:
        """Evaluate EAR, blinks, and eye closure state for the current frame."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        self._prune_old_blinks(now)

        if landmarks_px is None or len(landmarks_px) < 468:
            self._closed_since = None
            return EyeDetectionResult(
                left_ear=0.0,
                right_ear=0.0,
                avg_ear=0.0,
                ear_threshold=self.ear_threshold,
                is_closed=False,
                eye_state="Unknown",
                blink_count=self.blink_count,
                blink_rate_per_min=float(len(self._blink_timestamps)),
                closed_duration_sec=0.0,
                calibrated=self._calibrated,
                calibration_progress=(
                    len(self._calibration_samples) / self.calibration_frames
                    if self._calibrating
                    else (1.0 if self._calibrated else 0.0)
                ),
            )

        left_pts = landmarks_px[LEFT_EYE_EAR_INDICES]
        right_pts = landmarks_px[RIGHT_EYE_EAR_INDICES]
        left_ear = compute_ear(left_pts)
        right_ear = compute_ear(right_pts)
        avg_ear = (left_ear + right_ear) / 2.0

        # Handle open-eye EAR calibration
        if self._calibrating:
            if avg_ear > 0.14:
                self._calibration_samples.append(avg_ear)
            if len(self._calibration_samples) >= self.calibration_frames:
                baseline_ear = float(np.median(self._calibration_samples))
                self.ear_threshold = float(
                    np.clip(baseline_ear * CALIBRATION_EAR_MULTIPLIER, 0.15, 0.28)
                )
                self._calibrating = False
                self._calibrated = True

        is_below_threshold = avg_ear < self.ear_threshold
        closed_duration = 0.0

        if is_below_threshold:
            if self._closed_since is None:
                self._closed_since = now
            closed_duration = max(0.0, now - self._closed_since)
            if closed_duration >= self.eye_closure_min_duration_sec:
                eye_state = "Closed"
            else:
                eye_state = "Blinking"
        else:
            if self._closed_since is not None:
                duration = now - self._closed_since
                if self.blink_min_duration_sec <= duration <= self.blink_max_duration_sec:
                    self.blink_count += 1
                    self._blink_timestamps.append(now)
                self._closed_since = None
            eye_state = "Open"

        self._prune_old_blinks(now)
        perclos_pct = self._update_perclos(now, is_below_threshold)
        progress = (
            min(1.0, len(self._calibration_samples) / max(1, self.calibration_frames))
            if self._calibrating
            else (1.0 if self._calibrated else 0.0)
        )

        return EyeDetectionResult(
            left_ear=round(left_ear, 4),
            right_ear=round(right_ear, 4),
            avg_ear=round(avg_ear, 4),
            ear_threshold=round(self.ear_threshold, 4),
            is_closed=eye_state == "Closed",
            eye_state=eye_state,
            blink_count=self.blink_count,
            blink_rate_per_min=float(len(self._blink_timestamps)),
            closed_duration_sec=round(closed_duration, 2),
            calibrated=self._calibrated,
            calibration_progress=round(progress, 2),
            perclos_pct=perclos_pct,
        )
