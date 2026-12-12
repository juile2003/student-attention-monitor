"""Training and Phase 2 multi-model benchmarking pipeline for labelled attention datasets."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from analytics.attention import AttentionClassifier
from config.settings import (
    DATASETS_DIR,
    DEFAULT_EAR_THRESHOLD,
    GAZE_DOWN_THRESHOLD,
    GAZE_LEFT_THRESHOLD,
    GAZE_RIGHT_THRESHOLD,
    GAZE_UP_THRESHOLD,
    HEAD_PITCH_DOWN_THRESHOLD_DEG,
    HEAD_PITCH_UP_THRESHOLD_DEG,
    HEAD_ROLL_THRESHOLD_DEG,
    HEAD_YAW_THRESHOLD_DEG,
    MODELS_DIR,
)
from models.model import (
    BENCHMARK_META_PATH,
    FEATURE_COLUMNS,
    MLP_MODEL_PATH,
    MODEL_META_PATH,
    RF_MODEL_PATH,
    build_mlp_pipeline,
    build_rf_pipeline,
)


def _rule_predict_row(row: np.ndarray) -> str:
    """Apply Phase 1 rule-based baseline to a single FEATURE_COLUMNS vector."""
    ear_avg, _ear_l, _ear_r, gaze_h, gaze_v, yaw, pitch, roll = [float(v) for v in row]
    eye_state = "Closed" if ear_avg < DEFAULT_EAR_THRESHOLD else "Open"

    if gaze_h < GAZE_LEFT_THRESHOLD:
        gaze_dir = "Looking Left"
    elif gaze_h > GAZE_RIGHT_THRESHOLD:
        gaze_dir = "Looking Right"
    elif gaze_v < GAZE_UP_THRESHOLD:
        gaze_dir = "Looking Up"
    elif gaze_v > GAZE_DOWN_THRESHOLD:
        gaze_dir = "Looking Down"
    else:
        gaze_dir = "Looking Center"

    if yaw > HEAD_YAW_THRESHOLD_DEG:
        head_dir = "Looking Right"
    elif yaw < -HEAD_YAW_THRESHOLD_DEG:
        head_dir = "Looking Left"
    elif pitch > HEAD_PITCH_UP_THRESHOLD_DEG:
        head_dir = "Looking Up"
    elif pitch < HEAD_PITCH_DOWN_THRESHOLD_DEG:
        head_dir = "Looking Down"
    elif abs(roll) > HEAD_ROLL_THRESHOLD_DEG:
        head_dir = "Head Tilted"
    else:
        head_dir = "Forward"

    raw_state, _ = AttentionClassifier.classify_raw(
        camera_available=True,
        face_detected=True,
        multiple_faces=False,
        eye_state=eye_state,
        gaze_direction=gaze_dir,
        head_direction=head_dir,
        head_pose_valid=True,
    )
    return raw_state


def _compute_macro_roc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Compute macro-average ROC curve points and AUC across test classes."""
    if len(classes) < 2 or y_proba is None or y_proba.shape[1] < 2:
        return None
    try:
        if len(classes) == 2:
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1], pos_label=classes[1])
            return {
                "fpr": [round(float(v), 4) for v in fpr],
                "tpr": [round(float(v), 4) for v in tpr],
                "macro_auc": round(float(auc(fpr, tpr)), 4),
            }

        y_bin = label_binarize(y_true, classes=classes)
        all_fpr = np.unique(
            np.concatenate(
                [roc_curve(y_bin[:, i], y_proba[:, i])[0] for i in range(len(classes))]
            )
        )
        mean_tpr = np.zeros_like(all_fpr)
        valid_cols = 0
        for i in range(len(classes)):
            if np.sum(y_bin[:, i]) == 0 or np.sum(y_bin[:, i]) == len(y_true):
                continue
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
            valid_cols += 1
        if valid_cols == 0:
            return None
        mean_tpr /= valid_cols
        return {
            "fpr": [round(float(v), 4) for v in all_fpr],
            "tpr": [round(float(v), 4) for v in mean_tpr],
            "macro_auc": round(float(auc(all_fpr, mean_tpr)), 4),
        }
    except Exception:
        return None


def _evaluate_predictions(
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    latency_ms: float,
    roc_curve_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "latency_ms_per_sample": round(float(latency_ms), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": roc_curve_data,
    }


def _save_confusion_matrices_figure(
    labels: List[str],
    rf_cm: List[List[int]],
    mlp_cm: List[List[int]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=140)
    panels = [
        (axes[0], np.array(rf_cm), "Random Forest Confusion Matrix"),
        (axes[1], np.array(mlp_cm), "Neural Network (MLP) Confusion Matrix"),
    ]
    for ax, cm_arr, title in panels:
        im = ax.imshow(cm_arr, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)


def append_labelled_samples_csv(
    samples: List[Dict[str, Any]],
    csv_path: Path = DATASETS_DIR / "processed" / "attention_features.csv",
) -> Path:
    """Append real labelled landmark feature rows to a CSV dataset file."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(samples)
    required = FEATURE_COLUMNS + ["label"]
    missing = [c for c in required if c not in new_df.columns]
    if missing:
        raise ValueError(f"Samples missing required columns: {missing}")
    new_df = new_df[required]
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(csv_path, index=False)
    return csv_path


def train_from_csv(
    csv_path: Path,
    dataset_name: str = "Custom Labelled Landmark Dataset",
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """
    Train & benchmark Random Forest, Neural Network (MLP), and Rule-Based baseline
    on a real labelled CSV dataset.

    Required columns: FEATURE_COLUMNS + ['label'].
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at {csv_path}. Place a labelled dataset there before training."
        )

    df = pd.read_csv(csv_path)
    missing = [col for col in FEATURE_COLUMNS + ["label"] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=FEATURE_COLUMNS + ["label"])
    if len(df) < 20:
        raise ValueError("Dataset must contain at least 20 valid labelled rows to split and evaluate.")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # 1. Rule-Based Baseline evaluation on identical test split
    t0 = time.perf_counter()
    y_pred_rule = np.array([_rule_predict_row(row) for row in X_test], dtype=str)
    rule_latency = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))

    # 2. Random Forest Pipeline
    rf_pipeline = build_rf_pipeline()
    rf_pipeline.fit(X_train, y_train)
    t0 = time.perf_counter()
    y_pred_rf = rf_pipeline.predict(X_test).astype(str)
    rf_latency = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))
    rf_proba = rf_pipeline.predict_proba(X_test) if hasattr(rf_pipeline, "predict_proba") else None

    # 3. Neural Network (MLPClassifier) Pipeline
    mlp_pipeline = build_mlp_pipeline()
    mlp_pipeline.fit(X_train, y_train)
    t0 = time.perf_counter()
    y_pred_mlp = mlp_pipeline.predict(X_test).astype(str)
    mlp_latency = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_test))
    mlp_proba = mlp_pipeline.predict_proba(X_test) if hasattr(mlp_pipeline, "predict_proba") else None

    labels = sorted(list(set(y_test) | set(y_pred_rf) | set(y_pred_mlp) | set(y_pred_rule)))

    rule_metrics = _evaluate_predictions(
        "Rule-Based Baseline", y_test, y_pred_rule, labels, rule_latency
    )
    rf_classes = rf_pipeline.classes_
    rf_metrics = _evaluate_predictions(
        "Random Forest",
        y_test,
        y_pred_rf,
        labels,
        rf_latency,
        roc_curve_data=_compute_macro_roc(y_test, rf_proba, rf_classes),
    )
    mlp_classes = mlp_pipeline.classes_
    mlp_metrics = _evaluate_predictions(
        "Neural Network (MLP)",
        y_test,
        y_pred_mlp,
        labels,
        mlp_latency,
        roc_curve_data=_compute_macro_roc(y_test, mlp_proba, mlp_classes),
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_pipeline, RF_MODEL_PATH)
    joblib.dump(mlp_pipeline, MLP_MODEL_PATH)

    cm_path = MODELS_DIR / "confusion_matrix.png"
    _save_confusion_matrices_figure(
        labels,
        rf_metrics["confusion_matrix"],
        mlp_metrics["confusion_matrix"],
        cm_path,
    )

    best_entry = max([rf_metrics, mlp_metrics], key=lambda item: (item["f1_score"], item["accuracy"]))
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    metadata = {
        "dataset_name": dataset_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "active_mode": f"Phase 2 Ensemble / {best_entry['model_name']}",
        "best_model": best_entry["model_name"],
        "accuracy": rf_metrics["accuracy"],
        "precision": rf_metrics["precision"],
        "recall": rf_metrics["recall"],
        "f1_score": rf_metrics["f1_score"],
        "mlp_accuracy": mlp_metrics["accuracy"],
        "mlp_f1_score": mlp_metrics["f1_score"],
        "class_labels": labels,
        "confusion_matrix": rf_metrics["confusion_matrix"],
        "trained_at": trained_at,
        "notes": (
            f"Trained Random Forest & Neural Network (MLP) on {len(df)} labelled samples "
            f"({len(X_test)} stratified test samples). Best F1: {best_entry['model_name']} ({best_entry['f1_score']:.3f})."
        ),
    }
    MODEL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    benchmark_payload = {
        "dataset_name": dataset_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_labels": labels,
        "trained_at": trained_at,
        "best_model": best_entry["model_name"],
        "models": [rule_metrics, rf_metrics, mlp_metrics],
    }
    BENCHMARK_META_PATH.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and benchmark Random Forest & Neural Network (MLP) visual attention models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATASETS_DIR / "processed" / "attention_features.csv",
        help="Path to labelled feature CSV.",
    )
    parser.add_argument("--name", type=str, default="Labelled Visual Attention Dataset")
    args = parser.parse_args()
    metrics = train_from_csv(args.data, dataset_name=args.name)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
