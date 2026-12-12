"""Inference helper for trained RF / Neural Network (MLP) models with rule-based fallback."""

from __future__ import annotations

from typing import Optional

from analytics.attention import AttentionClassifier
from models.model import (
    MLP_MODEL_PATH,
    RF_MODEL_PATH,
    extract_feature_vector,
    load_model_status,
    load_trained_pipeline,
)


class AttentionPredictor:
    """Predicts visual attention state using RF, Neural Network (MLP), or rule-based baseline."""

    def __init__(
        self,
        model_choice: str = "Auto (Best Trained)",
        note_taking_grace_sec: float = 0.0,
    ) -> None:
        self.model_choice = model_choice
        self.rf_pipeline = load_trained_pipeline(RF_MODEL_PATH)
        self.mlp_pipeline = load_trained_pipeline(MLP_MODEL_PATH)
        self.status = load_model_status()
        self.rule_classifier = AttentionClassifier(note_taking_grace_sec=note_taking_grace_sec)

    @property
    def is_ml_active(self) -> bool:
        return self._resolve_pipeline() is not None

    def _resolve_pipeline(self):
        if self.model_choice == "Rule-Based Prototype":
            return None
        if self.model_choice == "Random Forest":
            return self.rf_pipeline
        if self.model_choice == "Neural Network (MLP)":
            return self.mlp_pipeline
        # Auto (Best Trained)
        if self.status.best_model == "Neural Network (MLP)" and self.mlp_pipeline is not None:
            return self.mlp_pipeline
        return self.rf_pipeline or self.mlp_pipeline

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
        timestamp: Optional[float] = None,
    ) -> Optional[str]:
        """Return ML prediction when selected/available and face is detected; otherwise rule-based."""
        pipeline = self._resolve_pipeline()
        if pipeline is not None and camera_available and face_detected and not multiple_faces:
            features = extract_feature_vector(
                ear_avg, ear_left, ear_right, gaze_h_ratio, gaze_v_ratio, head_yaw, head_pitch, head_roll
            )
            return str(pipeline.predict(features)[0])

        res = self.rule_classifier.update(
            camera_available=camera_available,
            face_detected=face_detected,
            multiple_faces=multiple_faces,
            eye_state=eye_state,
            gaze_direction=gaze_direction,
            head_direction=head_direction,
            head_pose_valid=head_pose_valid,
            head_pitch=head_pitch,
            timestamp=timestamp,
        )
        return res.smoothed_state
