"""
KICKGUARD-AI Experiment 007: class-wise analysis of Experiment 006.

Reads the completed Experiment 006 JSON and aggregates per-class precision,
recall, F1, one-vs-rest false-positive/negative rates, and confusion matrices
across seeds for every training-diversity/evaluation-variation pair.

This is synthetic-only offline software analysis. It does not evaluate real
sensors, machinery, chainsaw behaviour, kickback detection, or safety.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "machine-learning" / "models" / "dataset_diversity_metrics.json"
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "classwise_diversity_metrics.json"
EXPECTED_CLASSES = ["normal", "vibration", "anomalous"]
VARIANTS = ("precision", "recall", "f1", "false_positive_rate", "false_negative_rate")


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def metrics_from_confusion(matrix: list[list[int]]) -> dict:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Each confusion matrix must be 3x3.")
    if any(type(value) is not int or value < 0 for row in matrix for value in row):
        raise ValueError("Confusion matrix entries must be non-negative integers.")
    total = sum(sum(row) for row in matrix)
    if total == 0:
        raise ValueError("Confusion matrix cannot be empty.")

    result = {}
    for index, name in enumerate(EXPECTED_CLASSES):
        tp = matrix[index][index]
        actual = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        fn = actual - tp
        fp = predicted - tp
        tn = total - tp - fn - fp
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        result[name] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": safe_divide(fp, fp + tn),
            "false_negative_rate": safe_divide(fn, fn + tp),
            "support": actual,
        }
    return result


def validate_source(source: dict) -> tuple[list[int], list[float], list[float], list[dict]]:
    if source.get("experiment") != "synthetic_dataset_diversity_006":
        raise ValueError("Input is not a recognised Experiment 006 metrics file.")
    design = source.get("design", {})
    seeds = design.get("seeds")
    train_levels = design.get("training_diversity_levels")
    eval_levels = design.get("evaluation_variation_levels")
    runs = source.get("runs")
    if not all(isinstance(value, list) and value for value in (seeds, train_levels, eval_levels, runs)):
        raise ValueError("Experiment 006 input is missing design levels, seeds, or runs.")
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
        if metrics.get("confusion_matrix_labels") != EXPECTED_CLASSES:
            raise ValueError(f"Unexpected class order in run {key}.")
        metrics_from_confusion(metrics.get("confusion_matrix"))
    missing = expected - observed
    if missing:
        raise ValueError(f"Experiment 006 is incomplete; missing {len(missing)} runs.")
    return seeds, train_levels, eval_levels, runs


def aggregate_group(group: list[dict]) -> dict:
    per_run = [metrics_from_confusion(run["metrics"]["confusion_matrix"]) for run in group]
    pooled = [[0, 0, 0] for _ in range(3)]
    for run in group:
        matrix = run["metrics"]["confusion_matrix"]
        for row in range(3):
            for col in range(3):
                pooled[row][col] += matrix[row][col]
    pooled_metrics = metrics_from_confusion(pooled)

    class_metrics = {}
    for name in EXPECTED_CLASSES:
        class_metrics[name] = {}
        for metric in VARIANTS:
            values = [item[name][metric] for item in per_run]
            class_metrics[name][metric] = {
                "mean": mean(values),
                "std": pstdev(values),
                "pooled": pooled_metrics[name][metric],
            }
        class_metrics[name]["pooled_counts"] = {
            key: pooled_metrics[name][key]
            for key in ("tp", "fp", "fn", "tn", "support")
        }

    total = sum(map(sum, pooled))
    confusions = []
    for actual_index, actual_name in enumerate(EXPECTED_CLASSES):
        for predicted_index, predicted_name in enumerate(EXPECTED_CLASSES):
            if actual_index == predicted_index:
                continue
            count = pooled[actual_index][predicted_index]
            confusions.append({
                "actual": actual_name,
                "predicted": predicted_name,
                "count": count,
                "rate_of_actual_class": safe_divide(count, sum(pooled[actual_index])),
            })
    confusions.sort(key=lambda item: item["count"], reverse=True)

    return {
        "seeds": len(group),
        "class_metrics": class_metrics,
        "pooled_confusion_matrix": pooled,
        "pooled_confusion_matrix_labels": EXPECTED_CLASSES,
        "row_normalised_confusion_matrix": [
            [safe_divide(value, sum(row)) for value in row] for row in pooled
        ],
        "most_common_confusions": confusions,
        "pooled_accuracy": safe_divide(sum(pooled[i][i] for i in range(3)), total),
        "pooled_macro_f1": mean(pooled_metrics[name]["f1"] for name in EXPECTED_CLASSES),
        "total_windows": total,
    }


def run_analysis(input_path: Path, output_path: Path) -> dict:
    try:
        source = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 006 metrics: {exc}") from exc
    seeds, train_levels, eval_levels, runs = validate_source(source)

    summary = {}
    for train_level in train_levels:
        summary[str(train_level)] = {}
        for eval_level in eval_levels:
            group = [
                run for run in runs
                if run["training_diversity"] == train_level
                and run["evaluation_variation"] == eval_level
            ]
            if len(group) != len(seeds):
                raise ValueError(
                    f"Expected {len(seeds)} seeds for train={train_level}, eval={eval_level}; "
                    f"found {len(group)}."
                )
            summary[str(train_level)][str(eval_level)] = aggregate_group(group)

    report = {
        "experiment": "synthetic_classwise_dataset_diversity_007",
        "warning": (
            "Synthetic-only analysis of Experiment 006 outputs. These metrics do not "
            "measure real sensor robustness, chainsaw behaviour, kickback detection, or safety."
        ),
        "source_experiment": "synthetic_dataset_diversity_006",
        "source_file": str(input_path),
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": eval_levels,
            "classes": EXPECTED_CLASSES,
            "aggregation": (
                "Per-seed one-vs-rest metrics are summarised with arithmetic mean and "
                "population standard deviation. Pooled confusion matrices sum counts "
                "across seeds."
            ),
        },
        "summary": summary,
        "interpretation_note": (
            "Results describe only the supplied Experiment 006 runs, synthetic generator, "
            "variation mechanism, model configuration, and seeds. They are not estimates "
            "of real-world event rates or safety performance."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate class-wise metrics from Experiment 006."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = run_analysis(args.input, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print("KICKGUARD-AI EXPERIMENT 007")
    print("--------------------------")
    print("Class-wise dataset-diversity analysis")
    print(f"Training diversity levels: {len(report['design']['training_diversity_levels'])}")
    print(f"Evaluation variation levels: {len(report['design']['evaluation_variation_levels'])}")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print("\nPooled independent class recall:")
    print("Train | Eval | Normal | Vibration | Anomalous | Accuracy | Macro F1")
    print("-" * 75)
    for train_level in report["design"]["training_diversity_levels"]:
        for eval_level in report["design"]["evaluation_variation_levels"]:
            group = report["summary"][str(train_level)][str(eval_level)]
            classes = group["class_metrics"]
            recalls = [classes[name]["recall"]["pooled"] for name in EXPECTED_CLASSES]
            print(
                f"{train_level:>5.0%} | {eval_level:>4.0%} | "
                f"{recalls[0]:>6.1%} | {recalls[1]:>9.1%} | {recalls[2]:>9.1%} | "
                f"{group['pooled_accuracy']:>8.3f} | {group['pooled_macro_f1']:>8.3f}"
            )
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only analysis; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
