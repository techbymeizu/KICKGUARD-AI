"""
KICKGUARD-AI Experiment 011: feature selection and compact model design.

Feature rankings are learned from training data only using a full 42-feature
Random Forest's impurity importance. New Random Forest models are then trained
from scratch using the top K features and evaluated on separate synthetic
evaluation datasets.

The experiment compares predictive metrics, serialized model size, and
prediction latency. Timing is a local software benchmark and can vary with
hardware, operating-system load, and library versions.

Offline synthetic research only. No real sensor, machinery, chainsaw,
kickback, or safety performance is evaluated.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "machine-learning"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import feature_investigation as experiment_008
from simulation.sensor_generator import generate_dataset

DEFAULT_INPUT = ROOT / "machine-learning" / "models" / "dataset_diversity_metrics.json"
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "feature_selection_metrics.json"
CLASS_NAMES = ["normal", "vibration", "anomalous"]
LABELS = [0, 1, 2]
DEFAULT_SIZES = [6, 12, 18, 24, 30, 36, 42]


def progress_bar(done: int, total: int) -> None:
    width = 28
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(
        f"\rProgress: [{bar}] {100.0 * done / total:5.1f}% ({done}/{total})"
    )
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


def parse_sizes(value: str) -> list[int]:
    try:
        sizes = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated feature counts.") from exc
    if not sizes or len(sizes) != len(set(sizes)):
        raise argparse.ArgumentTypeError("Provide unique comma-separated feature counts.")
    if any(size < 1 or size > 42 for size in sizes):
        raise argparse.ArgumentTypeError("Feature counts must be between 1 and 42.")
    if 42 not in sizes:
        sizes.append(42)
    return sorted(sizes)


def score_model(model, features, columns: list[str], y: np.ndarray) -> dict:
    prediction = model.predict(features[columns].astype(float))
    recall = recall_score(
        y, prediction, labels=LABELS, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(
            y, prediction, labels=LABELS, average="macro", zero_division=0
        )),
        "class_recall": {
            CLASS_NAMES[index]: float(recall[index]) for index in range(3)
        },
        "confusion_matrix": confusion_matrix(
            y, prediction, labels=LABELS
        ).tolist(),
    }


def serialized_size_bytes(model) -> int:
    buffer = io.BytesIO()
    dump(model, buffer, compress=0)
    return int(buffer.tell())


def benchmark_prediction(model, X, repeats: int = 3) -> dict:
    # Warm up once, then time full-batch predictions. Report per-window latency
    # to make evaluation-set sizes comparable. This is a local CPU/software
    # measurement, not an embedded-device benchmark.
    model.predict(X)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X)
        timings.append(time.perf_counter() - start)
    windows = len(X)
    per_window_ms = [duration * 1000.0 / windows for duration in timings]
    return {
        "median_ms_per_window": float(median(per_window_ms)),
        "mean_ms_per_window": float(mean(per_window_ms)),
        "repeat_std_ms_per_window": float(pstdev(per_window_ms)),
        "timing_repeats": repeats,
    }


def aggregate_variant(records: list[dict], variant: str) -> dict:
    items = [record["variants"][variant] for record in records]
    accuracy = [item["metrics"]["accuracy"] for item in items]
    macro_f1 = [item["metrics"]["macro_f1"] for item in items]
    sizes = [item["serialized_model_size_bytes"] for item in items]
    latency = [item["latency"]["median_ms_per_window"] for item in items]
    recall = {
        class_name: [item["metrics"]["class_recall"][class_name] for item in items]
        for class_name in CLASS_NAMES
    }
    pooled = np.sum(
        [np.asarray(item["metrics"]["confusion_matrix"], dtype=int) for item in items],
        axis=0,
    )
    return {
        "feature_count": items[0]["feature_count"],
        "accuracy_mean": mean(accuracy),
        "accuracy_seed_condition_std": pstdev(accuracy),
        "macro_f1_mean": mean(macro_f1),
        "macro_f1_seed_condition_std": pstdev(macro_f1),
        "class_recall_mean": {
            name: mean(values) for name, values in recall.items()
        },
        "class_recall_seed_condition_std": {
            name: pstdev(values) for name, values in recall.items()
        },
        "serialized_model_size_bytes_mean": mean(sizes),
        "serialized_model_size_kib_mean": mean(sizes) / 1024.0,
        "prediction_median_ms_per_window_mean": mean(latency),
        "pooled_confusion_matrix": pooled.tolist(),
    }


def run_experiment(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    feature_sizes: list[int] | None = None,
    timing_repeats: int = 3,
) -> dict:
    feature_sizes = DEFAULT_SIZES.copy() if feature_sizes is None else sorted(set(feature_sizes))
    if not feature_sizes or any(size < 1 or size > 42 for size in feature_sizes):
        raise ValueError("Feature sizes must be between 1 and 42.")
    if 42 not in feature_sizes:
        feature_sizes.append(42)
        feature_sizes.sort()
    if timing_repeats < 1 or timing_repeats > 10:
        raise ValueError("Timing repeats must be between 1 and 10.")

    try:
        source = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 006 metrics: {exc}") from exc
    seeds, train_levels, eval_levels, _ = experiment_008.validate_source(source)
    feature_names = experiment_008.load_feature_columns([])
    variant_names = [f"top_{size}_features" for size in feature_sizes]
    records = []
    total = len(seeds) * len(train_levels) * len(eval_levels) * len(feature_sizes)
    completed = 0

    for seed in seeds:
        raw_train = generate_dataset(windows_per_class=500, seed=seed)
        eval_seed = seed + 200_003
        raw_eval = generate_dataset(windows_per_class=200, seed=eval_seed)

        eval_cache = {}
        for eval_index, eval_level in enumerate(eval_levels):
            varied_eval = experiment_008.apply_window_diversity(
                raw_eval, eval_level, eval_seed + 40_009 + eval_index * 1_013
            )
            eval_features = experiment_008.build_features(varied_eval)
            eval_cache[eval_level] = (
                eval_features,
                eval_features["label"].to_numpy(dtype=int),
            )

        for train_index, train_level in enumerate(train_levels):
            varied_train = experiment_008.apply_window_diversity(
                raw_train, train_level, seed + 30_011 + train_index * 1_009
            )
            train_features = experiment_008.build_features(varied_train)
            actual_features = [
                column for column in train_features.columns
                if column not in experiment_008.IDENTIFIER_COLUMNS
            ]
            if actual_features != feature_names:
                raise ValueError(
                    "Feature names do not match Experiment 008's 42-feature schema."
                )

            X_train = train_features[feature_names].astype(float)
            y_train = train_features["label"].to_numpy(dtype=int)
            selector = RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                class_weight="balanced",
                n_jobs=-1,
            )
            selector.fit(X_train, y_train)
            ranked_features = [
                feature for _, feature in sorted(
                    zip(selector.feature_importances_, feature_names),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
            ]

            models = {}
            selected_columns = {}
            for size in feature_sizes:
                name = f"top_{size}_features"
                columns = ranked_features[:size]
                model = RandomForestClassifier(
                    n_estimators=300,
                    random_state=seed,
                    class_weight="balanced",
                    n_jobs=-1,
                )
                model.fit(X_train[columns], y_train)
                models[name] = model
                selected_columns[name] = columns

            for eval_level in eval_levels:
                eval_features, y_eval = eval_cache[eval_level]
                variant_metrics = {}
                for name in variant_names:
                    columns = selected_columns[name]
                    model = models[name]
                    metrics = score_model(model, eval_features, columns, y_eval)
                    latency = benchmark_prediction(
                        model, eval_features[columns].astype(float), timing_repeats
                    )
                    variant_metrics[name] = {
                        "feature_count": len(columns),
                        "selected_features": columns,
                        "metrics": metrics,
                        "serialized_model_size_bytes": serialized_size_bytes(model),
                        "latency": latency,
                    }
                    completed += 1
                    progress_bar(completed, total)

                records.append({
                    "seed": seed,
                    "training_diversity": train_level,
                    "evaluation_variation": eval_level,
                    "ranked_training_features": ranked_features,
                    "variants": variant_metrics,
                })

    summary = {}
    for train_level in train_levels:
        summary[str(train_level)] = {}
        for eval_level in eval_levels:
            matching = [
                record for record in records
                if record["training_diversity"] == train_level
                and record["evaluation_variation"] == eval_level
            ]
            summary[str(train_level)][str(eval_level)] = {
                variant: aggregate_variant(matching, variant)
                for variant in variant_names
            }

    overall = {
        variant: aggregate_variant(records, variant)
        for variant in variant_names
    }
    baseline_name = "top_42_features"
    for variant in variant_names:
        if variant == baseline_name:
            continue
        deltas = [
            record["variants"][variant]["metrics"]["macro_f1"]
            - record["variants"][baseline_name]["metrics"]["macro_f1"]
            for record in records
        ]
        overall[variant]["macro_f1_delta_vs_full_mean"] = mean(deltas)
        overall[variant]["macro_f1_delta_vs_full_seed_condition_std"] = pstdev(deltas)

    report = {
        "experiment": "synthetic_feature_selection_compact_model_011",
        "warning": (
            "Synthetic-only software experiment. Results do not establish physical "
            "feature relevance, real sensor robustness, chainsaw behaviour, kickback "
            "detection, embedded-device performance, or safety."
        ),
        "source_experiment": "synthetic_dataset_diversity_006",
        "related_experiments": [
            "synthetic_feature_level_investigation_008",
            "synthetic_correlated_feature_groups_009",
            "synthetic_feature_redundancy_ablation_010",
        ],
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": eval_levels,
            "classes": CLASS_NAMES,
            "full_feature_count": len(feature_names),
            "feature_sizes": feature_sizes,
            "selection_method": (
                "Fit a 300-tree Random Forest on the training data only, rank the "
                "42 features by impurity importance, then retrain a fresh model "
                "using the top K features. Independent evaluation data is not used "
                "for feature selection."
            ),
            "model": (
                "RandomForestClassifier(n_estimators=300, random_state=seed, "
                "class_weight='balanced', n_jobs=-1)"
            ),
            "feature_ranking_models_trained": len(seeds) * len(train_levels),
            "candidate_models_trained": len(seeds) * len(train_levels) * len(feature_sizes),
            "models_trained": len(seeds) * len(train_levels) * (len(feature_sizes) + 1),
            "independent_evaluation_runs": len(records) * len(feature_sizes),
            "training_windows_per_class": 500,
            "evaluation_windows_per_class": 200,
            "timing_repeats": timing_repeats,
            "model_size_method": (
                "Uncompressed joblib serialization size measured in memory for each "
                "trained model; this is a software artifact-size estimate."
            ),
            "latency_method": (
                "Warm up once, then time full-batch model.predict calls on each "
                "independent evaluation feature matrix. Report median milliseconds "
                "per window across repeats. This is a local host benchmark, not an "
                "embedded-device or real-time guarantee."
            ),
        },
        "overall_summary": overall,
        "summary": summary,
        "runs": records,
        "interpretation_note": (
            "Feature rankings are learned separately for each seed and training "
            "diversity condition using training data only. Results are specific to "
            "the abstract generator, Random Forest model, and selected feature sizes. "
            "A compact model's performance should be assessed across all classes and "
            "evaluation conditions, not by one aggregate metric alone."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare compact feature-selected Random Forest models."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature-sizes", type=parse_sizes, default=DEFAULT_SIZES)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        report = run_experiment(
            args.input, args.output, args.feature_sizes, args.timing_repeats
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nKICKGUARD-AI EXPERIMENT 011")
    print("--------------------------")
    print("Feature selection and compact model design")
    print(f"Training diversity levels: {len(report['design']['training_diversity_levels'])}")
    print(f"Evaluation variation levels: {len(report['design']['evaluation_variation_levels'])}")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print(f"Feature sizes: {report['design']['feature_sizes']}")
    print(f"Models trained: {report['design']['models_trained']}")
    print(f"Independent evaluation runs: {report['design']['independent_evaluation_runs']}")
    print("\nOverall mean macro-F1, model size, and prediction latency:")
    for name, values in report["overall_summary"].items():
        print(
            f"  {name:>16}: F1 {values['macro_f1_mean']:.4f} | "
            f"{values['serialized_model_size_kib_mean']:.1f} KiB | "
            f"{values['prediction_median_ms_per_window_mean']:.6f} ms/window"
        )
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only software benchmark; not physical or safety evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
