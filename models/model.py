"""ML model definitions, feature extraction, and honest prototype metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import MODELS_DIR

FEATURE_COLUMNS: List[str] = [
    "ear_avg",
    "ear_left",
    "ear_right",
    "gaze_h_ratio",
    "gaze_v_ratio",
    "head_yaw",
    "head_pitch",
    "head_roll",
]

RF_MODEL_PATH = MODELS_DIR / "rf_attention.joblib"
MODEL_META_PATH = MODELS_DIR / "model_metadata.json"


@dataclass
class ModelStatus:
    """Describes the active classification model without fabricating metrics."""

    mode: str  # "Prototype (Rule-Based)" or "Trained Random Forest"
    trained: bool
    dataset_name: Optional[str] = None
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None
    trained_at: Optional[str] = None
    notes: str = (
        "Using rule-based visual attention estimator prototype (EAR + Iris Gaze + solvePnP Head Pose). "
        "No fabricated training accuracy is claimed."
    )


def build_rf_pipeline(n_estimators: int = 150, random_state: int = 42) -> Pipeline:
    """Create a lightweight CPU-friendly scikit-learn Random Forest pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=12,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def extract_feature_vector(
    ear_avg: float,
    ear_left: float,
    ear_right: float,
    gaze_h_ratio: float,
    gaze_v_ratio: float,
    head_yaw: float,
    head_pitch: float,
    head_roll: float,
) -> np.ndarray:
    """Assemble a 2D single-sample feature array aligned with FEATURE_COLUMNS."""
    return np.array(
        [[ear_avg, ear_left, ear_right, gaze_h_ratio, gaze_v_ratio, head_yaw, head_pitch, head_roll]],
        dtype=np.float64,
    )


def load_model_status(
    model_path: Path = RF_MODEL_PATH, meta_path: Path = MODEL_META_PATH
) -> ModelStatus:
    """Load real saved training metadata if a model has genuinely been trained."""
    if model_path.exists() and meta_path.exists():
        try:
            data: Dict = json.loads(meta_path.read_text(encoding="utf-8"))
            return ModelStatus(
                mode="Trained Random Forest",
                trained=True,
                dataset_name=data.get("dataset_name"),
                accuracy=data.get("accuracy"),
                precision=data.get("precision"),
                recall=data.get("recall"),
                f1_score=data.get("f1_score"),
                confusion_matrix=data.get("confusion_matrix"),
                class_labels=data.get("class_labels"),
                trained_at=data.get("trained_at"),
                notes=data.get("notes", "Trained Random Forest classifier loaded from disk."),
            )
        except Exception:
            pass
    return ModelStatus(mode="Prototype (Rule-Based)", trained=False)


def load_trained_pipeline(model_path: Path = RF_MODEL_PATH) -> Optional[Pipeline]:
    """Load persisted scikit-learn pipeline if available."""
    if model_path.exists():
        return joblib.load(model_path)
    return None
