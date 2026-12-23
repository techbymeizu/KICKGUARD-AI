"""
KICKGUARD-AI Experiment 005: class-wise error analysis.

Consumes the completed Experiment 004 JSON; it does not retrain models or
modify model files. It aggregates per-class precision, recall, F1, false
positive/negative rates, and confusion patterns across seeds and overlap
levels.

Synthetic-only offline software research. No real sensor, machinery,
chainsaw, kickback, or safety performance is measured.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "machine-learning" / "models" / "class_overlap_metrics.json"
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "classwise_error_metrics.json"
EXPECTED_CLASSES = ["normal", "vibration", "anomalous"]


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def metrics_from_confusion(matrix: list[list[int]]) -> dict:
    """Calculate one-vs-rest metrics for each class from a 3x3 confusion matrix."""
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Each confusion matrix must be 3x3.")
    if any(not isinstance(value, int) or value < 0 for row in matrix for value in row):
        raise ValueError("Confusion matrix entries must be non-negative integers.")

    total = sum(sum(row) for row in matrix)
    if total == 0:
        raise ValueError("Confusion matrix cannot be empty.")

    results = {}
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
        results[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": safe_divide(fp, fp + tn),
            "false_negative_rate": safe_divide(fn, fn + tp),
            "support": actual,
        }
    return results


def validate_source(source: dict) -> tuple[list[float], list[dict]]:
    if source.get("experiment") != "synthetic_class_overlap_repeatability_004":
        raise ValueError("Input is not a recognised Experiment 004 metrics file.")

    design = source.get("design", {})
    overlaps = design.get("overlap_levels")
    seeds = design.get("seeds")
    runs = source.get("runs")
    if not isinstance(overlaps, list) or not overlaps:
        raise ValueError("Experiment 004 file is missing overlap_levels.")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Experiment 004 file is missing seeds.")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Experiment 004 file contains no run results.")

    expected = {(seed, overlap) for seed in seeds for overlap in overlaps}
    observed = set()
    for run in runs:
        key = (run.get("seed"), run.get("overlap"))
        if key not in expected:
            raise ValueError(f"Unexpected seed/overlap run: {key}")
        if key in observed:
            raise ValueError(f"Duplicate seed/overlap run: {key}")
        observed.add(key)
        variants = run.get("variants", {})
        for variant in ("baseline", "per_window_channel_standardisation"):
            if variant not in variants:
                raise ValueError(f"Missing variant '{variant}' in run {key}.")
            for split in ("holdout", "independent"):
                result = variants[variant].get(split, {})
                labels = result.get("confusion_matrix_labels")
                if labels != EXPECTED_CLASSES:
                    raise ValueError(
                        f"Unexpected confusion matrix class order in {key}/{variant}/{split}."
                    )
                matrix = result.get("confusion_matrix")
                metrics_from_confusion(matrix)

    missing = expected - observed
    if missing:
        raise ValueError(f"Experiment 004 is incomplete; missing runs: {sorted(missing)}")
    return overlaps, runs


def aggregate_group(group_runs: list[dict], variant: str, split: str) -> dict:
    per_run = []
    pooled = [[0, 0, 0] for _ in range(3)]

    for run in group_runs:
        result = run["variants"][variant][split]
        matrix = result["confusion_matrix"]
        for row in range(3):
            for col in range(3):
                pooled[row][col] += matrix[row][col]
        per_run.append(metrics_from_confusion(matrix))

    class_summary = {}
    pooled_metrics = metrics_from_confusion(pooled)
    for class_name in EXPECTED_CLASSES:
        class_summary[class_name] = {}
        for metric in (
            "precision", "recall", "f1",
            "false_positive_rate", "false_negative_rate",
        ):
            values = [item[class_name][metric] for item in per_run]
            class_summary[class_name][metric] = {
                "mean": mean(values),
                "std": pstdev(values),
            }
        class_summary[class_name]["pooled"] = pooled_metrics[class_name]

    total = sum(sum(row) for row in pooled)
    row_normalised = [
        [safe_divide(value, sum(row)) for value in row]
        for row in pooled
    ]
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
                "rate_of_actual_class": safe_divide(
                    count, sum(pooled[actual_index])
                ),
            })
    confusions.sort(key=lambda item: item["count"], reverse=True)

    return {
        "runs": len(group_runs),
        "class_metrics": class_summary,
        "pooled_confusion_matrix": pooled,
        "pooled_confusion_matrix_labels": EXPECTED_CLASSES,
        "row_normalised_confusion_matrix": row_normalised,
        "most_common_confusions": confusions,
        "pooled_accuracy": safe_divide(
            sum(pooled[i][i] for i in range(3)), total
        ),
        "total_windows": total,
    }


def run_analysis(input_path: Path, output_path: Path) -> dict:
    try:
        source = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 004 metrics: {exc}") from exc

    overlaps, runs = validate_source(source)
    summary = {}
    for overlap in overlaps:
        matching = [run for run in runs if run["overlap"] == overlap]
        summary[str(overlap)] = {}
        for variant in ("baseline", "per_window_channel_standardisation"):
            summary[str(overlap)][variant] = {
                split: aggregate_group(matching, variant, split)
                for split in ("holdout", "independent")
            }

    report = {
        "experiment": "synthetic_classwise_error_analysis_005",
        "warning": (
            "Synthetic-only analysis of Experiment 004 outputs. These metrics do not "
            "measure real sensor robustness, chainsaw behaviour, kickback detection, "
            "or safety performance."
        ),
        "source_experiment": "synthetic_class_overlap_repeatability_004",
        "source_file": str(input_path),
        "design": {
            "seeds": source["design"]["seeds"],
            "overlap_levels": overlaps,
            "classes": EXPECTED_CLASSES,
            "variants": ["baseline", "per_window_channel_standardisation"],
            "aggregation": (
                "Per-seed metrics are summarised with arithmetic mean and population "
                "standard deviation. Pooled confusion matrices sum counts across seeds."
            ),
            "rates": (
                "False-positive and false-negative rates are calculated one-vs-rest "
                "for each class from each run's confusion matrix."
            ),
        },
        "summary": summary,
        "interpretation_note": (
            "Pooled counts and rates combine the configured synthetic evaluation windows. "
            "The mean and standard deviation describe only the supplied Experiment 004 "
            "seeds and synthetic generator."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate class-wise errors from Experiment 004 results."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        report = run_analysis(args.input, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print("KICKGUARD-AI EXPERIMENT 005")
    print("--------------------------")
    print("Class-wise error analysis")
    print(f"Overlap levels: {len(report['design']['overlap_levels'])}")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print("\nIndependent pooled class recall:")
    print("Overlap | Variant                         | Normal | Vibration | Anomalous")
    print("-" * 79)
    for overlap in report["design"]["overlap_levels"]:
        row = report["summary"][str(overlap)]
        for variant in ("baseline", "per_window_channel_standardisation"):
            label = "baseline" if variant == "baseline" else "per-window standardisation"
            classes = row[variant]["independent"]["class_metrics"]
            values = [classes[name]["pooled"]["recall"] for name in EXPECTED_CLASSES]
            print(
                f"{overlap:>6.0%} | {label:<31} | "
                f"{values[0]:>6.1%} | {values[1]:>9.1%} | {values[2]:>9.1%}"
            )

    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only analysis; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
