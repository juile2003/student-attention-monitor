"""Training and evaluation pipeline for an actual labelled attention feature dataset."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from config.settings import DATASETS_DIR, MODELS_DIR
from models.model import (
    FEATURE_COLUMNS,
    MODEL_META_PATH,
    RF_MODEL_PATH,
    build_rf_pipeline,
)


def train_from_csv(
    csv_path: Path,
    dataset_name: str = "Custom Labelled Landmark Dataset",
    test_size: float = 0.2,
) -> Dict:
    """
    Train and evaluate a Random Forest model on a real labelled CSV dataset.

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

    pipeline = build_rf_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    labels = sorted(list(set(y_test) | set(y_pred)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, RF_MODEL_PATH)

    # Save confusion matrix figure
    cm_path = MODELS_DIR / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=140)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Random Forest Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    fig.savefig(str(cm_path))
    plt.close(fig)

    metadata = {
        "dataset_name": dataset_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "class_labels": labels,
        "confusion_matrix": cm.tolist(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": f"Trained on {len(df)} labelled samples ({len(X_test)} test samples).",
    }
    MODEL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest visual attention model.")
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
