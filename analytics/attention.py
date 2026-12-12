"""Rule-based visual attention classifier with temporal smoothing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import time
from typing import Deque, List, Optional

from config.settings import (
    FACE_ABSENT_ALERT_SEC,
    LOOKING_AWAY_ALERT_SEC,
    NOTE_TAKING_PITCH_MIN_DEG,
    PERCLOS_ALERT_THRESHOLD_PCT,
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
    note_taking_grace_active: bool = False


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
        note_taking_grace_sec: float = 0.0,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.min_share = float(min_share)
        self.note_taking_grace_sec = max(0.0, float(note_taking_grace_sec))
        self._history: Deque[str] = deque(maxlen=self.window_size)
        self._current_state: str = STATE_UNCERTAIN
        self._looking_down_since: Optional[float] = None

    def reset(self) -> None:
        """Clear temporal smoothing buffer."""
        self._history.clear()
        self._current_state = STATE_UNCERTAIN
        self._looking_down_since = None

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
        head_pitch: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> AttentionClassification:
        """Classify current frame and apply temporal majority smoothing + note-taking grace."""
        raw_state, note = self.classify_raw(
            camera_available=camera_available,
            face_detected=face_detected,
            multiple_faces=multiple_faces,
            eye_state=eye_state,
            gaze_direction=gaze_direction,
            head_direction=head_direction,
            head_pose_valid=head_pose_valid,
        )

        grace_active = False
        now = time.monotonic() if timestamp is None else float(timestamp)
        is_downward_note = (
            self.note_taking_grace_sec > 0.0
            and raw_state == STATE_LOOKING_AWAY
            and head_direction in ("Forward", "Looking Down")
            and gaze_direction in ("Looking Center", "Looking Down", "Unknown")
            and head_pitch >= NOTE_TAKING_PITCH_MIN_DEG
        )

        if is_downward_note:
            if self._looking_down_since is None:
                self._looking_down_since = now
            elapsed_down = max(0.0, now - self._looking_down_since)
            if elapsed_down <= self.note_taking_grace_sec:
                raw_state = STATE_SCREEN_ORIENTED
                note = f"Note-taking grace window ({elapsed_down:.1f}s / {self.note_taking_grace_sec:.1f}s)"
                grace_active = True
            else:
                note = "Sustained downward gaze beyond note-taking grace window"
        else:
            self._looking_down_since = None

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
            note_taking_grace_active=grace_active,
        )


@dataclass
class AlertEvent:
    """Real-time configurable session alert event."""

    alert_type: str
    severity: str  # "warning" or "critical"
    message: str


class SessionAlertEvaluator:
    """Evaluates prolonged distraction, eye-closure PERCLOS, and face-absent alerts."""

    def __init__(
        self,
        looking_away_threshold_sec: float = LOOKING_AWAY_ALERT_SEC,
        face_absent_threshold_sec: float = FACE_ABSENT_ALERT_SEC,
        perclos_threshold_pct: float = PERCLOS_ALERT_THRESHOLD_PCT,
        cooldown_sec: float = 15.0,
    ) -> None:
        self.looking_away_threshold_sec = float(looking_away_threshold_sec)
        self.face_absent_threshold_sec = float(face_absent_threshold_sec)
        self.perclos_threshold_pct = float(perclos_threshold_pct)
        self.cooldown_sec = float(cooldown_sec)
        self._away_since: Optional[float] = None
        self._absent_since: Optional[float] = None
        self._last_fired: dict[str, float] = {}

    def reset(self) -> None:
        self._away_since = None
        self._absent_since = None
        self._last_fired.clear()

    def _can_fire(self, alert_type: str, now: float) -> bool:
        prev = self._last_fired.get(alert_type)
        if prev is None or (now - prev) >= self.cooldown_sec:
            self._last_fired[alert_type] = now
            return True
        return False

    def evaluate(
        self,
        state: str,
        perclos_pct: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> List[AlertEvent]:
        """Evaluate current state & PERCLOS and return newly triggered alerts."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        events: List[AlertEvent] = []

        if state == STATE_LOOKING_AWAY:
            if self._away_since is None:
                self._away_since = now
            elif (now - self._away_since) >= self.looking_away_threshold_sec:
                if self._can_fire("prolonged_looking_away", now):
                    events.append(
                        AlertEvent(
                            alert_type="prolonged_looking_away",
                            severity="warning",
                            message=f"Prolonged looking away (>={self.looking_away_threshold_sec:.0f}s).",
                        )
                    )
        else:
            self._away_since = None

        if state == STATE_FACE_NOT_DETECTED:
            if self._absent_since is None:
                self._absent_since = now
            elif (now - self._absent_since) >= self.face_absent_threshold_sec:
                if self._can_fire("prolonged_face_absent", now):
                    events.append(
                        AlertEvent(
                            alert_type="prolonged_face_absent",
                            severity="warning",
                            message=f"Face absent for >={self.face_absent_threshold_sec:.0f}s.",
                        )
                    )
        else:
            self._absent_since = None

        if state == STATE_EYES_CLOSED or perclos_pct >= self.perclos_threshold_pct:
            if perclos_pct >= self.perclos_threshold_pct and self._can_fire("high_perclos", now):
                events.append(
                    AlertEvent(
                        alert_type="high_perclos",
                        severity="critical",
                        message=f"Elevated drowsiness indicator (PERCLOS {perclos_pct:.1f}% >= {self.perclos_threshold_pct:.0f}%).",
                    )
                )

        return events
