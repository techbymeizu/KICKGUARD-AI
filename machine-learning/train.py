"""
KICKGUARD-AI baseline model trainer.

Trains an offline Random Forest on one feature row per synthetic IMU window.
This is a software research baseline, not a validated safety detector.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "datasets" / "synthetic" / "imu_features.csv"
DEFAULT_MODEL_DIR = ROOT / "machine-learning" / "models"
IDENTIFIER_COLUMNS = {"window_id", "label", "class_name"}


def train_model(
    input_path: Path,
    model_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Train and save a Random Forest using a window-level holdout split."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {input_path}. "
            "Run simulation/feature_extractor.py first."
        )

    data = pd.read_csv(input_path)
    required = IDENTIFIER_COLUMNS
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Feature dataset is missing columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Feature dataset is empty.")
    if data["window_id"].duplicated().any():
        raise ValueError("Expected exactly one feature row per window_id.")

    feature_columns = [
        column for column in data.columns if column not in IDENTIFIER_COLUMNS
    ]
    if not feature_columns:
        raise ValueError("No feature columns were found.")

    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["label"], errors="coerce")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Features or labels contain missing/non-numeric values.")
    if not X.map(lambda column: column.map(lambda value: abs(value) != float("inf"))).all().all():
        raise ValueError("Features contain infinite values.")

    class_names_by_label = (
        data[["label", "class_name"]]
        .drop_duplicates()
        .assign(label=lambda frame: pd.to_numeric(frame["label"], errors="raise"))
    )
    if class_names_by_label["label"].duplicated().any():
        raise ValueError("A numeric label maps to more than one class name.")
    label_names = {
        int(row.label): str(row.class_name)
        for row in class_names_by_label.itertuples(index=False)
    }
    if set(y.astype(int).unique()) != set(label_names):
        raise ValueError("Class-name mapping does not match the numeric labels.")

    # Each row represents one complete window. Stratifying these unique window
    # IDs keeps the holdout class-balanced without splitting a window's samples.
    train_ids, test_ids = train_test_split(
        data["window_id"],
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    train_mask = data["window_id"].isin(train_ids)
    test_mask = data["window_id"].isin(test_ids)

    if set(data.loc[train_mask, "window_id"]) & set(data.loc[test_mask, "window_id"]):
        raise RuntimeError("Window leakage detected between train and test sets.")

    X_train, X_test = X.loc[train_mask], X.loc[test_mask]
    y_train, y_test = y.loc[train_mask].astype(int), y.loc[test_mask].astype(int)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    labels = sorted(label_names)
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=[label_names[label] for label in labels],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "random_forest.joblib"
    metadata_path = model_dir / "random_forest_metrics.json"

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "label_names": label_names,
            "random_state": random_state,
        },
        model_path,
    )

    metrics = {
        "experiment": "synthetic_imu_random_forest_baseline",
        "warning": (
            "Synthetic-only results. These metrics do not measure real-world "
            "chainsaw performance or safety."
        ),
        "input": str(input_path),
        "model": str(model_path),
        "random_state": random_state,
        "test_size": test_size,
        "windows_total": int(len(data)),
        "windows_train": int(len(X_train)),
        "windows_test": int(len(X_test)),
        "features": feature_columns,
        "class_names": {str(key): value for key, value in label_names.items()},
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": [label_names[label] for label in labels],
    }
    metadata_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "metrics": metrics,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a baseline Random Forest on synthetic window features."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.1 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.1 and 0.5.")

    try:
        result = train_model(args.input, args.model_dir, args.test_size, args.seed)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    metrics = result["metrics"]
    print("KICKGUARD-AI RANDOM FOREST TRAINER")
    print("----------------------------------")
    print(f"Windows: {metrics['windows_total']:,}")
    print(f"Training windows: {metrics['windows_train']:,}")
    print(f"Test windows: {metrics['windows_test']:,}")
    print(f"Features: {len(metrics['features'])}")
    print(f"Classes: {len(metrics['class_names'])}")
    print(f"Holdout accuracy: {metrics['accuracy']:.3f}")
    print(f"Model saved to: {result['model_path']}")
    print(f"Metrics saved to: {result['metadata_path']}")
    print("\nNOTE: Synthetic-only results; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
