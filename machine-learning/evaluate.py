"""
KICKGUARD-AI baseline model evaluator.

Recreates the deterministic window-level holdout split used by train.py,
then evaluates the saved synthetic-data Random Forest on that holdout.
This is a research utility, not a validated safety detector.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "datasets" / "synthetic" / "imu_features.csv"
DEFAULT_MODEL = ROOT / "machine-learning" / "models" / "random_forest.joblib"
DEFAULT_METRICS = ROOT / "machine-learning" / "models" / "random_forest_metrics.json"
DEFAULT_OUTPUT_DIR = ROOT / "machine-learning" / "models"
IDENTIFIER_COLUMNS = {"window_id", "label", "class_name"}


def evaluate_model(
    input_path: Path,
    model_path: Path,
    training_metrics_path: Path,
    output_dir: Path,
) -> dict:
    """Evaluate the saved model on the same deterministic holdout as training."""
    for path in (input_path, model_path, training_metrics_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    data = pd.read_csv(input_path)
    training_metrics = json.loads(training_metrics_path.read_text(encoding="utf-8"))
    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict) or not {"model", "feature_columns", "label_names"} <= set(bundle):
        raise ValueError("Saved model file does not contain the expected model bundle.")

    required = IDENTIFIER_COLUMNS
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Feature dataset is missing columns: {', '.join(missing)}")
    if data.empty or data["window_id"].duplicated().any():
        raise ValueError("Expected a non-empty dataset with one row per window_id.")

    feature_columns = bundle["feature_columns"]
    missing_features = sorted(set(feature_columns) - set(data.columns))
    if missing_features:
        raise ValueError(
            "Feature dataset is missing model features: " + ", ".join(missing_features)
        )

    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["label"], errors="coerce")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Features or labels contain missing/non-numeric values.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Features contain infinite values.")

    label_names = {int(key): str(value) for key, value in bundle["label_names"].items()}
    if set(y.astype(int).unique()) != set(label_names):
        raise ValueError("Dataset labels do not match the saved model's class mapping.")

    test_size = float(training_metrics.get("test_size", 0.2))
    random_state = int(training_metrics.get("random_state", 42))
    _, test_ids = train_test_split(
        data["window_id"],
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    test_mask = data["window_id"].isin(test_ids)
    X_test = X.loc[test_mask]
    y_test = y.loc[test_mask].astype(int)

    predictions = bundle["model"].predict(X_test)
    labels = sorted(label_names)
    names = [label_names[label] for label in labels]

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "evaluation_metrics.json"
    importance_path = output_dir / "feature_importance.csv"

    estimator = bundle["model"]
    if not hasattr(estimator, "feature_importances_"):
        raise ValueError("The saved estimator does not expose feature_importances_.")
    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": estimator.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(importance_path, index=False)

    results = {
        "experiment": "synthetic_imu_random_forest_holdout_evaluation",
        "warning": (
            "Synthetic-only holdout results. They do not measure real-world "
            "chainsaw performance or safety."
        ),
        "input": str(input_path),
        "model": str(model_path),
        "random_state": random_state,
        "test_size": test_size,
        "windows_test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": names,
        "feature_importance_csv": str(importance_path),
        "top_features": importance.head(10).to_dict(orient="records"),
    }
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return {
        "results": results,
        "metrics_path": metrics_path,
        "importance_path": importance_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved Random Forest on its synthetic holdout set."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--training-metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    try:
        result = evaluate_model(
            args.input, args.model, args.training_metrics, args.output_dir
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    metrics = result["results"]
    print("KICKGUARD-AI MODEL EVALUATION")
    print("-----------------------------")
    print(f"Test windows: {metrics['windows_test']:,}")
    print(f"Holdout accuracy: {metrics['accuracy']:.3f}")
    print(f"Metrics saved to: {result['metrics_path']}")
    print(f"Feature importance saved to: {result['importance_path']}")
    print("\nTop 10 features:")
    for item in metrics["top_features"]:
        print(f"  {item['feature']}: {item['importance']:.4f}")
    print("\nNOTE: Synthetic-only results; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
