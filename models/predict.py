"""Inference helper for trained ML model with rule-based prototype fallback."""

from __future__ import annotations

from typing import Optional

from analytics.attention import AttentionClassifier
from models.model import extract_feature_vector, load_trained_pipeline


class AttentionPredictor:
    """Predicts visual attention state using trained RF if present, else rule-based baseline."""

    def __init__(self) -> None:
        self.pipeline = load_trained_pipeline()
        self.rule_classifier = AttentionClassifier()

    @property
    def is_ml_active(self) -> bool:
        return self.pipeline is not None

    def predict(
        self,
        camera_available: bool,
        face_detected: bool,
        multiple_faces: bool,
        eye_state: str,
        gaze_direction: str,
        head_direction: str,
        head_pose_valid: bool,
        ear_avg: float = 0.0,
        ear_left: float = 0.0,
        ear_right: float = 0.0,
        gaze_h_ratio: float = 0.5,
        gaze_v_ratio: float = 0.5,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
        head_roll: float = 0.0,
    ) -> Optional[str]:
        """Return ML prediction when available and face is detected; otherwise rule-based."""
        if self.pipeline is not None and camera_available and face_detected and not multiple_faces:
            features = extract_feature_vector(
                ear_avg, ear_left, ear_right, gaze_h_ratio, gaze_v_ratio, head_yaw, head_pitch, head_roll
            )
            return str(self.pipeline.predict(features)[0])

        res = self.rule_classifier.update(
            camera_available=camera_available,
            face_detected=face_detected,
            multiple_faces=multiple_faces,
            eye_state=eye_state,
            gaze_direction=gaze_direction,
            head_direction=head_direction,
            head_pose_valid=head_pose_valid,
        )
        return res.smoothed_state
