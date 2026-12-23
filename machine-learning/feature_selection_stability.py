"""
KICKGUARD-AI Experiment 012: feature-selection stability analysis.

Post-processes Experiment 011 results to compare the paired top-36 and
top-42-feature models across identical seeds and evaluation conditions.
It also measures how consistently each feature is excluded by the top-36
selector across unique seed/training-diversity rankings.

Offline synthetic research only. No real sensor, machinery, chainsaw,
kickback, or safety performance is evaluated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

DEFAULT_INPUT = (
    Path(__file__).resolve().parents[1]
    / "machine-learning" / "models" / "feature_selection_metrics.json"
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "machine-learning" / "models" / "feature_selection_stability_metrics.json"
)
CLASS_NAMES = ["normal", "vibration", "anomalous"]


def load_source(path: Path) -> dict:
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 011 results: {exc}") from exc
    if source.get("experiment") != "synthetic_feature_selection_compact_model_011":
        raise ValueError("Input is not a recognised Experiment 011 results file.")
    return source


def metric_pair(record: dict, compact_name: str, full_name: str) -> dict:
    variants = record.get("variants", {})
    if compact_name not in variants or full_name not in variants:
        raise ValueError(
            f"Run is missing {compact_name} or {full_name}; "
            "rerun Experiment 011 with both feature counts."
        )
    compact = variants[compact_name]
    full = variants[full_name]
    compact_metrics = compact.get("metrics", {})
    full_metrics = full.get("metrics", {})
    for label, metrics in (("compact", compact_metrics), ("full", full_metrics)):
        if "macro_f1" not in metrics or "class_recall" not in metrics:
            raise ValueError(f"{label} model metrics are incomplete.")
        if any(name not in metrics["class_recall"] for name in CLASS_NAMES):
            raise ValueError(f"{label} model is missing a class recall.")
    return {
        "compact_macro_f1": float(compact_metrics["macro_f1"]),
        "full_macro_f1": float(full_metrics["macro_f1"]),
        "macro_f1_delta": (
            float(compact_metrics["macro_f1"]) - float(full_metrics["macro_f1"])
        ),
        "class_recall_delta": {
            name: (
                float(compact_metrics["class_recall"][name])
                - float(full_metrics["class_recall"][name])
            )
            for name in CLASS_NAMES
        },
    }


def summarise_deltas(values: list[float]) -> dict:
    if not values:
        raise ValueError("Cannot summarise an empty set of paired results.")
    tolerance = 1e-12
    wins = sum(value > tolerance for value in values)
    losses = sum(value < -tolerance for value in values)
    ties = len(values) - wins - losses
    return {
        "pairs": len(values),
        "mean_delta_compact_minus_full": mean(values),
        "population_std_delta": pstdev(values),
        "minimum_delta": min(values),
        "maximum_delta": max(values),
        "compact_wins": wins,
        "ties": ties,
        "compact_losses": losses,
    }


def run_analysis(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    compact_size: int = 36,
    full_size: int = 42,
) -> dict:
    if not (1 <= compact_size < full_size <= 42):
        raise ValueError("Require 1 <= compact size < full size <= 42.")

    source = load_source(input_path)
    compact_name = f"top_{compact_size}_features"
    full_name = f"top_{full_size}_features"
    runs = source.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Experiment 011 contains no run records.")

    seen = set()
    paired = []
    selector_exclusions = {}
    for record in runs:
        try:
            seed = int(record["seed"])
            train_level = float(record["training_diversity"])
            eval_level = float(record["evaluation_variation"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("A run is missing its seed/diversity identifiers.") from exc

        key = (seed, train_level, eval_level)
        if key in seen:
            raise ValueError(f"Duplicate Experiment 011 run: {key}")
        seen.add(key)

        result = metric_pair(record, compact_name, full_name)
        paired.append({
            "seed": seed,
            "training_diversity": train_level,
            "evaluation_variation": eval_level,
            **result,
        })

        # Feature selection is performed once per seed/training condition;
        # repeated evaluation levels must not inflate exclusion frequencies.
        selector_key = (seed, train_level)
        compact_features = record["variants"][compact_name].get("selected_features")
        full_features = record["variants"][full_name].get("selected_features")
        if not isinstance(compact_features, list) or not isinstance(full_features, list):
            raise ValueError("Selected feature lists are missing from Experiment 011.")
        if len(compact_features) != compact_size or len(full_features) != full_size:
            raise ValueError("Selected feature-list lengths do not match model sizes.")
        excluded = [name for name in full_features if name not in set(compact_features)]
        if len(excluded) != full_size - compact_size:
            raise ValueError("Could not derive the expected excluded feature set.")
        previous = selector_exclusions.get(selector_key)
        if previous is not None and previous != excluded:
            raise ValueError(
                "Feature selection changed between evaluation levels for the "
                f"same selector condition: {selector_key}"
            )
        selector_exclusions[selector_key] = excluded

    macro_deltas = [item["macro_f1_delta"] for item in paired]
    by_condition = defaultdict(list)
    by_seed = defaultdict(list)
    class_deltas = {name: [] for name in CLASS_NAMES}
    for item in paired:
        by_condition[(item["training_diversity"], item["evaluation_variation"])].append(item)
        by_seed[item["seed"]].append(item)
        for name in CLASS_NAMES:
            class_deltas[name].append(item["class_recall_delta"][name])

    condition_summary = {}
    for (train_level, eval_level), items in sorted(by_condition.items()):
        condition_summary.setdefault(str(train_level), {})[str(eval_level)] = {
            "macro_f1": summarise_deltas([item["macro_f1_delta"] for item in items]),
            "class_recall": {
                name: summarise_deltas([
                    item["class_recall_delta"][name] for item in items
                ])
                for name in CLASS_NAMES
            },
        }

    seed_summary = {
        str(seed): summarise_deltas([item["macro_f1_delta"] for item in items])
        for seed, items in sorted(by_seed.items())
    }

    exclusion_counts = Counter(
        feature
        for excluded in selector_exclusions.values()
        for feature in excluded
    )
    selector_count = len(selector_exclusions)
    exclusion_frequency = [
        {
            "feature": feature,
            "excluded_count": count,
            "selector_conditions": selector_count,
            "exclusion_fraction": count / selector_count,
        }
        for feature, count in sorted(
            exclusion_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]

    report = {
        "experiment": "synthetic_feature_selection_stability_012",
        "warning": (
            "Synthetic-only post-processing. Results do not establish physical "
            "feature relevance, real sensor robustness, chainsaw behaviour, "
            "kickback detection, embedded-device performance, or safety."
        ),
        "source_experiment": "synthetic_feature_selection_compact_model_011",
        "design": {
            "compact_model": compact_name,
            "full_model": full_name,
            "paired_comparison": (
                "Both variants are compared within each identical seed, training "
                "diversity, and independent evaluation variation condition."
            ),
            "paired_evaluation_count": len(paired),
            "unique_selector_conditions": selector_count,
            "exclusion_frequency_denominator": (
                "Unique seed/training-diversity selectors; evaluation levels are "
                "not counted repeatedly."
            ),
        },
        "overall_macro_f1": summarise_deltas(macro_deltas),
        "overall_class_recall": {
            name: summarise_deltas(values) for name, values in class_deltas.items()
        },
        "by_seed_macro_f1": seed_summary,
        "by_training_and_evaluation_condition": condition_summary,
        "feature_exclusion_frequency": exclusion_frequency,
        "selector_exclusions": [
            {
                "seed": seed,
                "training_diversity": train_level,
                "excluded_features": excluded,
            }
            for (seed, train_level), excluded in sorted(selector_exclusions.items())
        ],
        "paired_runs": paired,
        "interpretation_note": (
            "A small mean difference should not be treated as a meaningful model "
            "improvement without considering paired variability, class-wise "
            "effects, and condition-specific reversals. Exclusion frequency "
            "describes this synthetic training procedure only; it is not evidence "
            "that a feature is physically unnecessary."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyse paired compact-versus-full feature selection stability."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compact-size", type=int, default=36)
    parser.add_argument("--full-size", type=int, default=42)
    args = parser.parse_args()

    try:
        report = run_analysis(
            args.input, args.output, args.compact_size, args.full_size
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    overall = report["overall_macro_f1"]
    print("\nKICKGUARD-AI EXPERIMENT 012")
    print("--------------------------")
    print("Feature selection stability analysis")
    print(f"Paired evaluation runs: {overall['pairs']}")
    print(
        "Macro-F1 delta (compact - full): "
        f"{overall['mean_delta_compact_minus_full']:+.5f} "
        f"(SD {overall['population_std_delta']:.5f})"
    )
    print(
        f"Compact wins: {overall['compact_wins']} | "
        f"Ties: {overall['ties']} | Compact losses: {overall['compact_losses']}"
    )
    print("\nMean class-recall delta (compact - full):")
    for name, values in report["overall_class_recall"].items():
        print(f"  {name:10}: {values['mean_delta_compact_minus_full']:+.5f}")
    print("\nMost frequently excluded features:")
    for item in report["feature_exclusion_frequency"][:10]:
        print(
            f"  {item['feature']}: {item['excluded_count']}/"
            f"{item['selector_conditions']} selectors"
        )
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only stability analysis; not physical or safety evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
