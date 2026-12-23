"""
KICKGUARD-AI Experiment 006: synthetic dataset diversity.

Compares models trained with different levels of class-independent,
per-window synthetic nuisance variation. Each model is evaluated on a
separate generated corpus at several variation severities.

All transformations are abstract software constructs in arbitrary units.
They are not physical sensor models, calibration procedures, or machinery
simulations. This is offline synthetic research only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "dataset_diversity_metrics.json"
SENSOR_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
]
IDENTIFIER_COLUMNS = {"window_id", "label", "class_name"}
CLASS_NAMES = ["normal", "vibration", "anomalous"]
DEFAULT_SEEDS = [11, 42, 73, 104, 2027]
DEFAULT_TRAIN_LEVELS = [0.0, 0.15, 0.30]
DEFAULT_EVAL_LEVELS = [0.0, 0.15, 0.30, 0.45]


def apply_window_diversity(
    samples: pd.DataFrame,
    severity: float,
    seed: int,
) -> pd.DataFrame:
    """
    Apply class-independent random variation independently to each window.

    Severity controls per-channel gain range (1 +/- severity), per-window
    channel offset standard deviation (0.12 * severity), and sample noise
    standard deviation (0.12 * severity). These are arbitrary synthetic units.
    """
    if not 0.0 <= severity <= 0.75:
        raise ValueError("severity must be between 0 and 0.75")

    result = samples.copy()
    if severity == 0.0:
        return result

    rng = np.random.default_rng(seed)
    values = result[SENSOR_COLUMNS].to_numpy(dtype=float)
    window_ids = result["window_id"].to_numpy()
    unique_ids, inverse = np.unique(window_ids, return_inverse=True)
    window_count = len(unique_ids)
    channel_count = len(SENSOR_COLUMNS)

    gains = rng.uniform(
        1.0 - severity,
        1.0 + severity,
        size=(window_count, channel_count),
    )
    offsets = rng.normal(
        0.0,
        0.12 * severity,
        size=(window_count, channel_count),
    )
    sample_noise = rng.normal(
        0.0,
        0.12 * severity,
        size=values.shape,
    )

    varied = values * gains[inverse] + offsets[inverse] + sample_noise
    result.loc[:, SENSOR_COLUMNS] = varied
    return result


def make_features(samples: pd.DataFrame) -> pd.DataFrame:
    from simulation.feature_extractor import extract_window_features

    rows = [
        extract_window_features(window)
        for _, window in samples.groupby("window_id", sort=True)
    ]
    return pd.DataFrame(rows)


def score_model(model, features: pd.DataFrame, feature_columns: list[str]) -> dict:
    X = features[feature_columns].astype(float)
    y = features["label"].astype(int)
    labels = [0, 1, 2]
    predictions = model.predict(X)
    report = classification_report(
        y,
        predictions,
        labels=labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y, predictions, labels=labels)
    return {
        "windows": int(len(features)),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": CLASS_NAMES,
    }


def progress_bar(done: int, total: int) -> None:
    width = 28
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * done / total
    sys.stdout.write(f"\rProgress: [{bar}] {percent:5.1f}% ({done}/{total})")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


def validate_levels(values: list[float], name: str) -> None:
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must contain unique values.")
    if any(not 0.0 <= value <= 0.75 for value in values):
        raise ValueError(f"{name} values must be between 0 and 0.75.")


def run_experiment(
    output_path: Path = DEFAULT_OUTPUT,
    seeds: list[int] | None = None,
    train_levels: list[float] | None = None,
    evaluation_levels: list[float] | None = None,
    windows_per_class: int = 500,
    evaluation_windows_per_class: int = 200,
) -> dict:
    from simulation.sensor_generator import generate_dataset

    seeds = DEFAULT_SEEDS.copy() if seeds is None else seeds
    train_levels = DEFAULT_TRAIN_LEVELS.copy() if train_levels is None else train_levels
    evaluation_levels = (
        DEFAULT_EVAL_LEVELS.copy() if evaluation_levels is None else evaluation_levels
    )
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be non-empty and unique.")
    validate_levels(train_levels, "Training diversity levels")
    validate_levels(evaluation_levels, "Evaluation variation levels")
    if windows_per_class < 10 or evaluation_windows_per_class < 10:
        raise ValueError("Both window counts must be at least 10.")

    runs = []
    total = len(seeds) * len(train_levels) * len(evaluation_levels)
    completed = 0
    feature_columns = None

    for seed in seeds:
        raw_train = generate_dataset(windows_per_class=windows_per_class, seed=seed)
        eval_seed = seed + 200_003
        raw_eval = generate_dataset(
            windows_per_class=evaluation_windows_per_class,
            seed=eval_seed,
        )

        for train_index, train_level in enumerate(train_levels):
            varied_train = apply_window_diversity(
                raw_train,
                train_level,
                seed + 30_011 + train_index * 1_009,
            )
            train_features = make_features(varied_train)

            if feature_columns is None:
                feature_columns = [
                    column for column in train_features.columns
                    if column not in IDENTIFIER_COLUMNS
                ]
                if len(feature_columns) != 42:
                    raise ValueError(
                        f"Expected 42 features, found {len(feature_columns)}."
                    )

            model = RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                class_weight="balanced",
                n_jobs=-1,
            )
            model.fit(
                train_features[feature_columns].astype(float),
                train_features["label"].astype(int),
            )

            for eval_index, eval_level in enumerate(evaluation_levels):
                varied_eval = apply_window_diversity(
                    raw_eval,
                    eval_level,
                    eval_seed + 40_009 + eval_index * 1_013,
                )
                eval_features = make_features(varied_eval)
                metrics = score_model(model, eval_features, feature_columns)
                runs.append({
                    "seed": seed,
                    "training_diversity": train_level,
                    "evaluation_variation": eval_level,
                    "training_windows_per_class": windows_per_class,
                    "evaluation_windows_per_class": evaluation_windows_per_class,
                    "metrics": metrics,
                })
                completed += 1
                progress_bar(completed, total)

    summary = {}
    for train_level in train_levels:
        summary[str(train_level)] = {}
        for eval_level in evaluation_levels:
            matching = [
                run for run in runs
                if run["training_diversity"] == train_level
                and run["evaluation_variation"] == eval_level
            ]
            accuracies = [run["metrics"]["accuracy"] for run in matching]
            macro_f1s = [run["metrics"]["macro_f1"] for run in matching]
            summary[str(train_level)][str(eval_level)] = {
                "accuracy_mean": float(np.mean(accuracies)),
                "accuracy_std": float(np.std(accuracies, ddof=0)),
                "macro_f1_mean": float(np.mean(macro_f1s)),
                "macro_f1_std": float(np.std(macro_f1s, ddof=0)),
                "seeds": len(matching),
            }

    report = {
        "experiment": "synthetic_dataset_diversity_006",
        "warning": (
            "Synthetic-only software experiment. Results do not measure real sensor "
            "robustness, chainsaw behaviour, kickback detection, or safety."
        ),
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": evaluation_levels,
            "training_windows_per_class": windows_per_class,
            "evaluation_windows_per_class": evaluation_windows_per_class,
            "classes": CLASS_NAMES,
            "features": "42 statistical features from six abstract channels",
            "model": "RandomForestClassifier(n_estimators=300, class_weight='balanced')",
            "training": (
                "One model is trained per seed and training-diversity level. "
                "The same generated training corpus is used across levels for a seed."
            ),
            "independent_evaluation": (
                "Evaluation uses a separately generated corpus with a different seed. "
                "Each evaluation variation level is applied independently to that corpus."
            ),
            "variation_definition": (
                "Per window and per channel: multiply by a random gain uniformly sampled "
                "from [1-severity, 1+severity], add a per-window channel offset drawn "
                "from N(0, (0.12*severity)^2), and add per-sample noise drawn from "
                "N(0, (0.12*severity)^2). All operations use arbitrary synthetic units "
                "and are independent of class labels."
            ),
            "training_models": len(seeds) * len(train_levels),
            "evaluation_runs": len(runs),
        },
        "summary": summary,
        "runs": runs,
        "interpretation_note": (
            "The experiment tests whether exposure to broader class-independent "
            "synthetic variation during training changes performance on separately "
            "generated synthetic evaluation data. It does not establish physical "
            "sensor robustness or real-world safety performance."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_ints(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from exc
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("Provide unique comma-separated integers.")
    return values


def parse_floats(value: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers.") from exc
    try:
        validate_levels(values, "Levels")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return values


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare synthetic training diversity against independent variation."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=parse_ints, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--train-levels", type=parse_floats, default=DEFAULT_TRAIN_LEVELS
    )
    parser.add_argument(
        "--evaluation-levels", type=parse_floats, default=DEFAULT_EVAL_LEVELS
    )
    parser.add_argument("--windows-per-class", type=int, default=500)
    parser.add_argument("--evaluation-windows-per-class", type=int, default=200)
    args = parser.parse_args()

    try:
        report = run_experiment(
            output_path=args.output,
            seeds=args.seeds,
            train_levels=args.train_levels,
            evaluation_levels=args.evaluation_levels,
            windows_per_class=args.windows_per_class,
            evaluation_windows_per_class=args.evaluation_windows_per_class,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nKICKGUARD-AI EXPERIMENT 006")
    print("--------------------------")
    print("Synthetic dataset diversity")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print(f"Training diversity levels: {len(report['design']['training_diversity_levels'])}")
    print(f"Evaluation variation levels: {len(report['design']['evaluation_variation_levels'])}")
    print(f"Evaluation runs: {len(report['runs'])}")
    print("\nMean independent accuracy (rows=train diversity, columns=evaluation variation):")
    header = "Train \\ Eval | " + " | ".join(
        f"{level:.0%}" for level in report["design"]["evaluation_variation_levels"]
    )
    print(header)
    print("-" * len(header))
    for train_level in report["design"]["training_diversity_levels"]:
        values = [
            report["summary"][str(train_level)][str(eval_level)]["accuracy_mean"]
            for eval_level in report["design"]["evaluation_variation_levels"]
        ]
        print(f"{train_level:>11.0%} | " + " | ".join(f"{value:.3f}" for value in values))
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only results; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
