"""Rule-based visual attention classifier with temporal smoothing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional

from config.settings import (
    STATE_CAMERA_UNAVAILABLE,
    STATE_EYES_CLOSED,
    STATE_FACE_NOT_DETECTED,
    STATE_LOOKING_AWAY,
    STATE_SCREEN_ORIENTED,
    STATE_UNCERTAIN,
    TEMPORAL_HYSTERESIS_MIN_SHARE,
    TEMPORAL_WINDOW_SIZE,
)


@dataclass
class AttentionClassification:
    """Output of single-step visual attention estimation."""

    raw_state: str
    smoothed_state: str
    confidence_note: str
    visual_score: Optional[float]  # 0..100 when valid, None when camera unavailable


class AttentionClassifier:
    """
    Prototype rule-based visual attention classifier with temporal smoothing.

    Estimates observable visual attention indicators only; does not infer
    cognitive comprehension or learning.
    """

    def __init__(
        self,
        window_size: int = TEMPORAL_WINDOW_SIZE,
        min_share: float = TEMPORAL_HYSTERESIS_MIN_SHARE,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.min_share = float(min_share)
        self._history: Deque[str] = deque(maxlen=self.window_size)
        self._current_state: str = STATE_UNCERTAIN

    def reset(self) -> None:
        """Clear temporal smoothing buffer."""
        self._history.clear()
        self._current_state = STATE_UNCERTAIN

    @staticmethod
    def classify_raw(
        camera_available: bool,
        face_detected: bool,
        multiple_faces: bool,
        eye_state: str,
        gaze_direction: str,
        head_direction: str,
        head_pose_valid: bool,
    ) -> tuple[str, str]:
        """Classify a single frame into one of the six visual attention states."""
        if not camera_available:
            return STATE_CAMERA_UNAVAILABLE, "Webcam stream unavailable"

        if not face_detected:
            return STATE_FACE_NOT_DETECTED, "No face visible in frame"

        if multiple_faces:
            return STATE_UNCERTAIN, "Multiple faces detected (conservative fallback)"

        if eye_state == "Closed":
            return STATE_EYES_CLOSED, "Prolonged eye closure detected"

        if not head_pose_valid:
            return STATE_UNCERTAIN, "Head pose could not be reliably estimated"

        head_away = head_direction not in ("Forward", "Unknown")
        gaze_away = gaze_direction in (
            "Looking Left",
            "Looking Right",
            "Looking Up",
            "Looking Down",
        )

        if head_away or gaze_away:
            reasons = []
            if head_away:
                reasons.append(f"head {head_direction.lower()}")
            if gaze_away:
                reasons.append(f"gaze {gaze_direction.lower()}")
            return STATE_LOOKING_AWAY, ", ".join(reasons).capitalize()

        if gaze_direction == "Unknown" and eye_state != "Blinking":
            return STATE_UNCERTAIN, "Iris landmarks not reliably detected"

        return STATE_SCREEN_ORIENTED, "Face forward and eyes oriented toward screen"

    @staticmethod
    def state_to_score(state: str) -> Optional[float]:
        """Map an attention state to a 0-100 visual attention indicator score."""
        mapping = {
            STATE_SCREEN_ORIENTED: 100.0,
            STATE_UNCERTAIN: 50.0,
            STATE_LOOKING_AWAY: 15.0,
            STATE_EYES_CLOSED: 10.0,
            STATE_FACE_NOT_DETECTED: 0.0,
            STATE_CAMERA_UNAVAILABLE: None,
        }
        return mapping.get(state, 50.0)

    def update(
        self,
        camera_available: bool,
        face_detected: bool,
        multiple_faces: bool,
        eye_state: str,
        gaze_direction: str,
        head_direction: str,
        head_pose_valid: bool,
    ) -> AttentionClassification:
        """Classify current frame and apply temporal majority smoothing."""
        raw_state, note = self.classify_raw(
            camera_available=camera_available,
            face_detected=face_detected,
            multiple_faces=multiple_faces,
            eye_state=eye_state,
            gaze_direction=gaze_direction,
            head_direction=head_direction,
            head_pose_valid=head_pose_valid,
        )

        # Camera outage takes effect immediately without lag
        if raw_state == STATE_CAMERA_UNAVAILABLE:
            self._history.clear()
            self._current_state = STATE_CAMERA_UNAVAILABLE
        else:
            self._history.append(raw_state)
            counts = Counter(self._history)
            top_state, top_count = counts.most_common(1)[0]
            if (top_count / len(self._history)) >= self.min_share:
                self._current_state = top_state

        return AttentionClassification(
            raw_state=raw_state,
            smoothed_state=self._current_state,
            confidence_note=note,
            visual_score=self.state_to_score(self._current_state),
        )
