from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from heart_cdss.config import DEFAULT_MODEL_FAMILY, FEATURE_COLUMNS, MODEL_DIR, TARGET_COLUMN


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    missing = sorted(set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    frame = frame[FEATURE_COLUMNS + [TARGET_COLUMN]].replace("?", np.nan)
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN].astype(int)


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray, min_recall: float) -> tuple[float, dict]:
    best_threshold = 0.5
    best_metrics = _metrics(y_true, probabilities, best_threshold)

    for threshold in np.arange(0.1, 0.91, 0.01):
        current = _metrics(y_true, probabilities, float(threshold))
        if current["recall"] < min_recall:
            continue
        if (current["f1"], current["mcc"]) > (best_metrics["f1"], best_metrics["mcc"]):
            best_threshold = float(threshold)
            best_metrics = current

    return round(best_threshold, 2), best_metrics


def _metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (probabilities >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "auc": round(float(roc_auc_score(y_true, probabilities)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
    }


def train(data_path: Path, version: str, min_recall: float, model_dir: Path = MODEL_DIR) -> dict:
    x, y = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    threshold, metrics = choose_threshold(y_test, probabilities, min_recall)

    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_name = f"{DEFAULT_MODEL_FAMILY}_v{version}.joblib"
    metadata_name = f"{DEFAULT_MODEL_FAMILY}_v{version}_metadata.json"

    metadata = {
        "model_name": "RandomForestClassifier",
        "model_family": DEFAULT_MODEL_FAMILY,
        "model_version": version,
        "dataset_path": str(data_path),
        "dataset_rows_after_cleaning": int(len(x)),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "threshold": threshold,
        "metrics": metrics,
        "preprocessing": "StandardScaler fitted inside sklearn Pipeline",
        "random_state": 42,
        "selection_policy": f"Maximize F1 while preserving recall >= {min_recall}",
    }

    joblib.dump(pipeline, model_dir / artifact_name)
    (model_dir / metadata_name).write_text(json.dumps(metadata, indent=2))
    (model_dir / "production_model.json").write_text(
        json.dumps(
            {
                "active_model": artifact_name,
                "active_metadata": metadata_name,
            },
            indent=2,
        )
    )

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register the heart disease model.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--min-recall", default=0.95, type=float)
    args = parser.parse_args()

    metadata = train(args.data, args.version, args.min_recall)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
