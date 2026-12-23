"""
KICKGUARD-AI Experiment 008: feature-level investigation.

Measures Random Forest impurity importance and class-wise permutation
importance across Experiment 006's synthetic diversity design.

Permutation importance is the decrease in a metric after independently
shuffling one feature in an evaluation set. It describes model dependence
within this synthetic experiment; it is not causal or physical importance.

Offline synthetic research only. No real sensor, machinery, chainsaw,
kickback, or safety performance is evaluated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_INPUT = ROOT / "machine-learning" / "models" / "dataset_diversity_metrics.json"
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "feature_investigation_metrics.json"
CLASS_NAMES = ["normal", "vibration", "anomalous"]
LABELS = [0, 1, 2]
IDENTIFIER_COLUMNS = {"window_id", "label", "class_name"}


def progress_bar(done: int, total: int) -> None:
    width = 28
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\rProgress: [{bar}] {100.0 * done / total:5.1f}% ({done}/{total})")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


def validate_source(source: dict) -> tuple[list[int], list[float], list[float], list[dict]]:
    if source.get("experiment") != "synthetic_dataset_diversity_006":
        raise ValueError("Input is not a recognised Experiment 006 metrics file.")
    design = source.get("design", {})
    seeds = design.get("seeds")
    train_levels = design.get("training_diversity_levels")
    eval_levels = design.get("evaluation_variation_levels")
    runs = source.get("runs")
    if not all(isinstance(v, list) and v for v in (seeds, train_levels, eval_levels, runs)):
        raise ValueError("Experiment 006 input is missing seeds, levels, or runs.")

    expected = {
        (seed, train_level, eval_level)
        for seed in seeds for train_level in train_levels for eval_level in eval_levels
    }
    observed = set()
    for run in runs:
        key = (run.get("seed"), run.get("training_diversity"), run.get("evaluation_variation"))
        if key not in expected:
            raise ValueError(f"Unexpected run: {key}")
        if key in observed:
            raise ValueError(f"Duplicate run: {key}")
        observed.add(key)
        metrics = run.get("metrics", {})
        matrix = metrics.get("confusion_matrix")
        if metrics.get("confusion_matrix_labels") != CLASS_NAMES:
            raise ValueError(f"Unexpected class order in run {key}.")
        if not isinstance(matrix, list) or len(matrix) != 3 or any(
            not isinstance(row, list) or len(row) != 3 for row in matrix
        ):
            raise ValueError(f"Invalid confusion matrix in run {key}.")
    missing = expected - observed
    if missing:
        raise ValueError(f"Experiment 006 is incomplete; missing {len(missing)} runs.")
    return seeds, train_levels, eval_levels, runs


def load_feature_columns(runs: list[dict]) -> list[str]:
    # The Experiment 006 JSON records feature count, not the feature names.
    # The current extractor's stable 42-column schema is reconstructed from
    # its six abstract channels and seven documented statistical summaries.
    channels = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
    statistics = ["mean", "std", "min", "max", "rms", "range", "energy"]
    return [f"{channel}_{stat}" for channel in channels for stat in statistics]


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    from simulation.feature_extractor import extract_window_features

    rows = [
        extract_window_features(window)
        for _, window in raw.groupby("window_id", sort=True)
    ]
    return pd.DataFrame(rows)


_DIVERSITY_FUNCTION = None


def apply_window_diversity(samples: pd.DataFrame, severity: float, seed: int) -> pd.DataFrame:
    """Apply Experiment 006 variation, importing its implementation only once."""
    global _DIVERSITY_FUNCTION
    if _DIVERSITY_FUNCTION is None:
        from importlib.util import module_from_spec, spec_from_file_location

        module_path = ROOT / "machine-learning" / "dataset_diversity_experiment.py"
        spec = spec_from_file_location("kickguard_experiment_006", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load Experiment 006 variation function.")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        _DIVERSITY_FUNCTION = module.apply_window_diversity
    return _DIVERSITY_FUNCTION(samples, severity, seed)


def class_recall_values(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)


def permutation_analysis(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_names: list[str],
    seed: int,
    repeats: int,
) -> dict:
    baseline_pred = model.predict(X)
    baseline_accuracy = accuracy_score(y, baseline_pred)
    baseline_macro_f1 = f1_score(y, baseline_pred, labels=LABELS, average="macro", zero_division=0)
    baseline_recall = class_recall_values(y, baseline_pred)
    rng = np.random.default_rng(seed)

    drops = {
        name: {"accuracy": [], "macro_f1": [], "class_recall": [[], [], []]}
        for name in feature_names
    }
    values = X.to_numpy(dtype=float, copy=True)
    # Reuse one DataFrame instead of rebuilding all 42 columns for every
    # permutation. Only the active feature column changes between predictions.
    permuted_frame = X.copy()

    for feature_index, feature_name in enumerate(feature_names):
        original_column = values[:, feature_index]
        for _ in range(repeats):
            permuted_frame[feature_name] = original_column[
                rng.permutation(len(original_column))
            ]
            prediction = model.predict(permuted_frame)
            drops[feature_name]["accuracy"].append(
                float(baseline_accuracy - accuracy_score(y, prediction))
            )
            permuted_macro_f1 = f1_score(
                y, prediction, labels=LABELS, average="macro", zero_division=0
            )
            drops[feature_name]["macro_f1"].append(
                float(baseline_macro_f1 - permuted_macro_f1)
            )
            recall = class_recall_values(y, prediction)
            for class_index in range(3):
                drops[feature_name]["class_recall"][class_index].append(
                    float(baseline_recall[class_index] - recall[class_index])
                )

    result = {}
    for feature_name, metrics in drops.items():
        result[feature_name] = {
            "accuracy_drop_mean": mean(metrics["accuracy"]),
            "macro_f1_drop_mean": mean(metrics["macro_f1"]),
            "class_recall_drop_mean": {
                CLASS_NAMES[i]: mean(metrics["class_recall"][i]) for i in range(3)
            },
        }
    return {
        "baseline_accuracy": float(baseline_accuracy),
        "baseline_macro_f1": float(baseline_macro_f1),
        "baseline_class_recall": {
            CLASS_NAMES[i]: float(baseline_recall[i]) for i in range(3)
        },
        "features": result,
    }


def aggregate_importance(records: list[dict], value_path: tuple[str, ...]) -> dict:
    grouped: dict[str, list[float]] = {}
    for record in records:
        value = record
        for key in value_path:
            value = value[key]
        for feature, score in value.items():
            grouped.setdefault(feature, []).append(float(score))
    return {
        feature: {
            "mean": mean(scores),
            "std": pstdev(scores),
            "observations": len(scores),
        }
        for feature, scores in grouped.items()
    }


def ranked_features(values: dict[str, dict], metric: str = "mean") -> list[dict]:
    return [
        {"feature": feature, **stats}
        for feature, stats in sorted(
            values.items(), key=lambda item: item[1][metric], reverse=True
        )
    ]


def run_analysis(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    repeats: int = 1,
) -> dict:
    from simulation.sensor_generator import generate_dataset

    if repeats < 1 or repeats > 10:
        raise ValueError("Permutation repeats must be between 1 and 10.")
    try:
        source = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 006 metrics: {exc}") from exc
    seeds, train_levels, eval_levels, _ = validate_source(source)

    feature_names = load_feature_columns([])
    model_records = []
    evaluation_records = []
    total = len(seeds) * len(train_levels) * len(eval_levels)
    completed = 0

    for seed in seeds:
        raw_train = generate_dataset(windows_per_class=500, seed=seed)
        eval_seed = seed + 200_003
        raw_eval = generate_dataset(windows_per_class=200, seed=eval_seed)

        # Evaluation data depends on seed and evaluation severity, not on the
        # training-diversity level. Build each feature matrix once and reuse it
        # for all three models instead of repeating the same expensive work.
        eval_feature_cache = {}
        for eval_index, eval_level in enumerate(eval_levels):
            varied_eval = apply_window_diversity(
                raw_eval,
                eval_level,
                eval_seed + 40_009 + eval_index * 1_013,
            )
            eval_features = build_features(varied_eval)
            eval_feature_cache[eval_level] = (
                eval_features[feature_names].astype(float),
                eval_features["label"].to_numpy(dtype=int),
            )

        for train_index, train_level in enumerate(train_levels):
            varied_train = apply_window_diversity(
                raw_train, train_level, seed + 30_011 + train_index * 1_009
            )
            train_features = build_features(varied_train)
            actual_features = [
                column for column in train_features.columns
                if column not in IDENTIFIER_COLUMNS
            ]
            if len(actual_features) != 42:
                raise ValueError(f"Expected 42 features; found {len(actual_features)}.")
            if actual_features != feature_names:
                raise ValueError(
                    "Feature names do not match the documented 42-feature schema. "
                    "Inspect feature_extractor.py before continuing."
                )

            model = RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                class_weight="balanced",
                n_jobs=-1,
            )
            model.fit(
                train_features[feature_names].astype(float),
                train_features["label"].astype(int),
            )
            model_records.append({
                "seed": seed,
                "training_diversity": train_level,
                "impurity_importance": {
                    name: float(value)
                    for name, value in zip(feature_names, model.feature_importances_)
                },
            })

            for eval_index, eval_level in enumerate(eval_levels):
                X, y = eval_feature_cache[eval_level]
                permutation = permutation_analysis(
                    model,
                    X,
                    y,
                    feature_names,
                    seed=seed + 80_021 + train_index * 1_009 + eval_index * 101,
                    repeats=repeats,
                )
                evaluation_records.append({
                    "seed": seed,
                    "training_diversity": train_level,
                    "evaluation_variation": eval_level,
                    "permutation_importance": permutation,
                })
                completed += 1
                progress_bar(completed, total)

    summary = {}
    for train_level in train_levels:
        summary[str(train_level)] = {}
        for eval_level in eval_levels:
            group = [
                record for record in evaluation_records
                if record["training_diversity"] == train_level
                and record["evaluation_variation"] == eval_level
            ]
            feature_records = [record["permutation_importance"]["features"] for record in group]
            per_feature = {}
            for feature in feature_names:
                per_feature[feature] = {}
                for metric in ("accuracy_drop_mean", "macro_f1_drop_mean"):
                    scores = [item[feature][metric] for item in feature_records]
                    per_feature[feature][metric] = {
                        "mean": mean(scores),
                        "std": pstdev(scores),
                    }
                per_feature[feature]["class_recall_drop_mean"] = {}
                for class_name in CLASS_NAMES:
                    scores = [
                        item[feature]["class_recall_drop_mean"][class_name]
                        for item in feature_records
                    ]
                    per_feature[feature]["class_recall_drop_mean"][class_name] = {
                        "mean": mean(scores),
                        "std": pstdev(scores),
                    }

            summary[str(train_level)][str(eval_level)] = {
                "seeds": len(group),
                "baseline_accuracy_mean": mean(
                    record["permutation_importance"]["baseline_accuracy"] for record in group
                ),
                "baseline_macro_f1_mean": mean(
                    record["permutation_importance"]["baseline_macro_f1"] for record in group
                ),
                "top_features_by_macro_f1_drop": sorted(
                    [
                        {"feature": feature, **stats}
                        for feature, stats in per_feature.items()
                    ],
                    key=lambda item: item["macro_f1_drop_mean"]["mean"],
                    reverse=True,
                )[:10],
                "feature_importance": per_feature,
            }

    model_summary = {}
    for train_level in train_levels:
        records = [r for r in model_records if r["training_diversity"] == train_level]
        aggregate = aggregate_importance(records, ("impurity_importance",))
        model_summary[str(train_level)] = {
            "seeds": len(records),
            "top_impurity_features": ranked_features(aggregate)[:10],
            "all_features": aggregate,
        }

    report = {
        "experiment": "synthetic_feature_level_investigation_008",
        "warning": (
            "Synthetic-only software analysis. Feature importance does not establish "
            "causation, physical relevance, real sensor robustness, chainsaw behaviour, "
            "kickback detection, or safety."
        ),
        "source_experiment": "synthetic_dataset_diversity_006",
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": eval_levels,
            "classes": CLASS_NAMES,
            "features": feature_names,
            "permutation_repeats": repeats,
            "models_trained": len(model_records),
            "evaluation_runs": len(evaluation_records),
            "methods": {
                "impurity_importance": (
                    "Random Forest mean decrease in impurity, averaged across trees "
                    "and seeds for each training-diversity level."
                ),
                "permutation_importance": (
                    "Mean decrease in overall accuracy, macro F1, and each class's recall "
                    "after independently shuffling one feature on the independent "
                    "synthetic evaluation set. Positive values indicate that shuffling "
                    "the feature reduced the metric; negative values can occur."
                ),
            },
            "reproducibility": (
                "Recreates Experiment 006 datasets and variation using its fixed seed "
                "scheme and model configuration. The source JSON is checked for a "
                "complete seed/level grid before analysis."
            ),
        },
        "model_impurity_importance": model_summary,
        "summary": summary,
        "interpretation_note": (
            "Importance is model- and dataset-dependent. Correlated features can share "
            "or mask importance; permutation scores can be negative and are not causal. "
            "All conclusions are limited to this abstract synthetic generator and "
            "evaluation design."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Investigate feature importance across synthetic dataset diversity."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    try:
        report = run_analysis(args.input, args.output, args.repeats)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nKICKGUARD-AI EXPERIMENT 008")
    print("--------------------------")
    print("Feature-level investigation")
    print(f"Training diversity levels: {len(report['design']['training_diversity_levels'])}")
    print(f"Evaluation variation levels: {len(report['design']['evaluation_variation_levels'])}")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print(f"Features: {len(report['design']['features'])}")
    print(f"Permutation repeats: {report['design']['permutation_repeats']}")
    print("\nTop features by mean impurity importance:")
    for level in report["design"]["training_diversity_levels"]:
        top = report["model_impurity_importance"][str(level)]["top_impurity_features"][:5]
        print(f"  Training diversity {level:.0%}: " + ", ".join(
            f"{item['feature']} ({item['mean']:.4f})" for item in top
        ))
    print("\nTop features by independent macro-F1 permutation importance:")
    for train_level in report["design"]["training_diversity_levels"]:
        for eval_level in report["design"]["evaluation_variation_levels"]:
            top = report["summary"][str(train_level)][str(eval_level)][
                "top_features_by_macro_f1_drop"
            ][:3]
            print(
                f"  Train {train_level:.0%} / Eval {eval_level:.0%}: "
                + ", ".join(
                    f"{item['feature']} ({item['macro_f1_drop_mean']['mean']:+.4f})"
                    for item in top
                )
            )
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only analysis; importance is not causal or physical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
