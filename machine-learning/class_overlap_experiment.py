"""
KICKGUARD-AI Experiment 004: synthetic class overlap and repeatability.

Compares baseline features with per-window channel standardisation over
multiple random seeds and controlled synthetic class-overlap levels.

Synthetic-only offline software research. This does not model or validate
real sensors, chainsaw behaviour, kickback, or safety performance.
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "class_overlap_metrics.json"
SENSOR_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
]
IDENTIFIER_COLUMNS = {"window_id", "label", "class_name"}
CHANNEL_SCALE = np.array([1.0, 0.85, 1.15, 0.7, 0.9, 0.8])
NEUTRAL_NOISE_STD = 0.12 * CHANNEL_SCALE
VARIANTS = ("baseline", "per_window_channel_standardisation")


def apply_class_overlap(
    samples: pd.DataFrame,
    overlap: float,
    seed: int,
) -> pd.DataFrame:
    """
    Blend each window toward a class-independent synthetic noise reference.

    overlap=0 preserves the generated signal; overlap=1 replaces it with
    class-independent noise. This is a deliberately abstract controllable
    overlap mechanism, not a physical sensor or machinery model.
    """
    if not 0.0 <= overlap <= 1.0:
        raise ValueError("overlap must be between 0.0 and 1.0")

    result = samples.copy()
    if overlap == 0.0:
        return result

    rng = np.random.default_rng(seed)
    values = result[SENSOR_COLUMNS].to_numpy(dtype=float)
    neutral = rng.normal(
        0.0,
        NEUTRAL_NOISE_STD,
        size=values.shape,
    )
    result.loc[:, SENSOR_COLUMNS] = (1.0 - overlap) * values + overlap * neutral
    return result


def normalise_each_window(samples: pd.DataFrame) -> pd.DataFrame:
    """Mean-centre and scale each window/channel independently."""
    result = samples.copy()
    for _, indices in result.groupby("window_id", sort=False).groups.items():
        values = result.loc[indices, SENSOR_COLUMNS].to_numpy(dtype=float)
        means = values.mean(axis=0, keepdims=True)
        stds = values.std(axis=0, keepdims=True)
        stds = np.where(stds < 1e-8, 1.0, stds)
        result.loc[indices, SENSOR_COLUMNS] = (values - means) / stds
    return result


def make_features(samples: pd.DataFrame) -> pd.DataFrame:
    """Use the project's existing 42-feature extractor."""
    from simulation.feature_extractor import extract_window_features

    rows = [
        extract_window_features(window)
        for _, window in samples.groupby("window_id", sort=True)
    ]
    return pd.DataFrame(rows)


def score(model, frame: pd.DataFrame, feature_columns: list[str]) -> dict:
    X = frame[feature_columns].astype(float)
    y = frame["label"].astype(int)
    labels = [0, 1, 2]
    names = ["normal", "vibration", "anomalous"]
    predictions = model.predict(X)
    report = classification_report(
        y, predictions, labels=labels, target_names=names,
        output_dict=True, zero_division=0,
    )
    return {
        "windows": int(len(frame)),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y, predictions, labels=labels).tolist(),
        "confusion_matrix_labels": names,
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


def parse_csv_ints(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from exc
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("Provide unique, comma-separated integers.")
    return values


def parse_csv_floats(value: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers.") from exc
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("Provide unique, comma-separated overlap values.")
    if any(not 0.0 <= item <= 1.0 for item in values):
        raise argparse.ArgumentTypeError("Overlap values must be between 0 and 1.")
    return values


def run_experiment(
    output_path: Path = DEFAULT_OUTPUT,
    seeds: list[int] | None = None,
    overlap_levels: list[float] | None = None,
    windows_per_class: int = 500,
    evaluation_windows_per_class: int = 200,
) -> dict:
    from simulation.sensor_generator import generate_dataset

    seeds = seeds or [11, 42, 73, 104, 2027]
    overlap_levels = overlap_levels or [0.0, 0.25, 0.5, 0.75, 0.9]
    if windows_per_class < 10 or evaluation_windows_per_class < 10:
        raise ValueError("Both window counts must be at least 10.")

    feature_columns = None
    run_results = []
    total = len(seeds) * len(overlap_levels)
    completed = 0

    for seed in seeds:
        for level_index, overlap in enumerate(overlap_levels):
            # Keep the train and independent evaluation corpora separate.
            train_samples = generate_dataset(
                windows_per_class=windows_per_class,
                seed=seed,
            )
            eval_seed = seed + 100_003 + level_index * 10_007
            eval_samples = generate_dataset(
                windows_per_class=evaluation_windows_per_class,
                seed=eval_seed,
            )

            train_samples = apply_class_overlap(
                train_samples, overlap, seed + 20_003 + level_index
            )
            eval_samples = apply_class_overlap(
                eval_samples, overlap, eval_seed + 30_007
            )

            raw_train = make_features(train_samples)
            raw_eval = make_features(eval_samples)
            if feature_columns is None:
                feature_columns = [
                    column for column in raw_train.columns
                    if column not in IDENTIFIER_COLUMNS
                ]
                if len(feature_columns) != 42:
                    raise ValueError(f"Expected 42 features, found {len(feature_columns)}.")

            train_ids, test_ids = train_test_split(
                raw_train["window_id"],
                test_size=0.2,
                random_state=seed,
                stratify=raw_train["label"],
            )
            train_ids, test_ids = set(train_ids), set(test_ids)
            if train_ids & test_ids:
                raise RuntimeError("Window leakage detected.")

            norm_train = make_features(normalise_each_window(train_samples))
            norm_eval = make_features(normalise_each_window(eval_samples))

            split = {
                "baseline": (
                    raw_train[raw_train["window_id"].isin(train_ids)],
                    raw_train[raw_train["window_id"].isin(test_ids)],
                    raw_eval,
                ),
                "per_window_channel_standardisation": (
                    norm_train[norm_train["window_id"].isin(train_ids)],
                    norm_train[norm_train["window_id"].isin(test_ids)],
                    norm_eval,
                ),
            }

            variant_results = {}
            for variant_name in VARIANTS:
                train_frame, holdout_frame, independent_frame = split[variant_name]
                model = RandomForestClassifier(
                    n_estimators=300,
                    random_state=seed,
                    class_weight="balanced",
                    n_jobs=-1,
                )
                model.fit(
                    train_frame[feature_columns].astype(float),
                    train_frame["label"].astype(int),
                )
                variant_results[variant_name] = {
                    "holdout": score(model, holdout_frame, feature_columns),
                    "independent": score(model, independent_frame, feature_columns),
                }

            run_results.append({
                "seed": seed,
                "overlap": overlap,
                "training_windows_per_class": windows_per_class,
                "evaluation_windows_per_class": evaluation_windows_per_class,
                "variants": variant_results,
            })
            completed += 1
            progress_bar(completed, total)

    summary = {}
    for overlap in overlap_levels:
        summary[str(overlap)] = {}
        matching_runs = [run for run in run_results if run["overlap"] == overlap]
        for variant in VARIANTS:
            summary[str(overlap)][variant] = {}
            for split_name in ("holdout", "independent"):
                accuracies = [
                    run["variants"][variant][split_name]["accuracy"]
                    for run in matching_runs
                ]
                macro_f1s = [
                    run["variants"][variant][split_name]["macro_f1"]
                    for run in matching_runs
                ]
                summary[str(overlap)][variant][split_name] = {
                    "accuracy_mean": float(np.mean(accuracies)),
                    "accuracy_std": float(np.std(accuracies, ddof=0)),
                    "macro_f1_mean": float(np.mean(macro_f1s)),
                    "macro_f1_std": float(np.std(macro_f1s, ddof=0)),
                    "seeds": len(matching_runs),
                }

    report = {
        "experiment": "synthetic_class_overlap_repeatability_004",
        "warning": (
            "Synthetic-only software experiment. Results do not measure real sensor "
            "robustness, chainsaw behaviour, kickback detection, or safety."
        ),
        "design": {
            "seeds": seeds,
            "overlap_levels": overlap_levels,
            "training_windows_per_class": windows_per_class,
            "evaluation_windows_per_class": evaluation_windows_per_class,
            "holdout": "stratified 80/20 split by window_id, separately for each seed",
            "variants": list(VARIANTS),
            "features": "42 statistical features from six abstract channels",
            "overlap_definition": (
                "Each sample window is blended with a class-independent Gaussian "
                "reference: (1-overlap)*generated_signal + overlap*neutral_noise. "
                "At overlap 0 the generated signal is unchanged; at overlap 1 the "
                "class-dependent generated signal is fully replaced."
            ),
            "independent_evaluation": (
                "A separately generated corpus is used for each seed and overlap level."
            ),
        },
        "summary": summary,
        "runs": run_results,
        "interpretation_note": (
            "Mean and standard deviation summarise only the configured synthetic seeds. "
            "The overlap control is an abstract software construct, not a calibrated "
            "physical quantity or model of machinery."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test synthetic class overlap and repeatability across random seeds."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=parse_csv_ints, default=[11, 42, 73, 104, 2027])
    parser.add_argument(
        "--overlap-levels",
        type=parse_csv_floats,
        default=[0.0, 0.25, 0.5, 0.75, 0.9],
    )
    parser.add_argument("--windows-per-class", type=int, default=500)
    parser.add_argument("--evaluation-windows-per-class", type=int, default=200)
    args = parser.parse_args()

    try:
        report = run_experiment(
            output_path=args.output,
            seeds=args.seeds,
            overlap_levels=args.overlap_levels,
            windows_per_class=args.windows_per_class,
            evaluation_windows_per_class=args.evaluation_windows_per_class,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nKICKGUARD-AI EXPERIMENT 004")
    print("--------------------------")
    print("Synthetic class overlap and repeatability")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print(f"Overlap levels: {len(report['design']['overlap_levels'])}")
    print(f"Runs: {len(report['runs'])}")
    print("\nMean independent accuracy by overlap:")
    for overlap in report["design"]["overlap_levels"]:
        row = report["summary"][str(overlap)]
        baseline = row["baseline"]["independent"]
        normalised = row["per_window_channel_standardisation"]["independent"]
        print(
            f"  {overlap:>4.0%} overlap | "
            f"baseline {baseline['accuracy_mean']:.3f} "
            f"(±{baseline['accuracy_std']:.3f}) | "
            f"per-window {normalised['accuracy_mean']:.3f} "
            f"(±{normalised['accuracy_std']:.3f})"
        )
    print(f"\nMetrics saved to: {args.output}")
    print("\nNOTE: Synthetic-only results; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
