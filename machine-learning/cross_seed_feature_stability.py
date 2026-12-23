"""
KICKGUARD-AI Experiment 013: cross-seed feature-selection stability.

Analyses Experiment 011's training-only selected feature lists. It measures
feature inclusion frequency for each candidate feature count, consistency
across seeds and training-diversity levels, and pairwise Jaccard similarity
between selectors. Repeated evaluation records are deduplicated so each
seed/training-diversity selector contributes once.

Offline synthetic research only. No real sensor, machinery, chainsaw,
kickback, or safety performance is evaluated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev

DEFAULT_INPUT = (
    Path(__file__).resolve().parents[1]
    / "machine-learning" / "models" / "feature_selection_metrics.json"
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "machine-learning" / "models" / "cross_seed_feature_stability_metrics.json"
)


def load_source(path: Path) -> dict:
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 011 results: {exc}") from exc
    if source.get("experiment") != "synthetic_feature_selection_compact_model_011":
        raise ValueError("Input is not a recognised Experiment 011 results file.")
    return source


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def summarise_selection_sets(
    selections: dict[tuple[int, float], set[str]],
    feature_names: list[str],
    feature_size: int,
) -> dict:
    counts = Counter(
        feature for selected in selections.values() for feature in selected
    )
    denominator = len(selections)
    inclusion = [
        {
            "feature": feature,
            "selected_count": counts[feature],
            "selector_count": denominator,
            "selection_fraction": counts[feature] / denominator,
        }
        for feature in feature_names
    ]
    inclusion.sort(key=lambda item: (-item["selected_count"], item["feature"]))
    jaccard_scores = [
        jaccard(left, right)
        for (_, left), (_, right) in combinations(selections.items(), 2)
    ]
    return {
        "feature_count": feature_size,
        "unique_selectors": denominator,
        "feature_inclusion_frequency": inclusion,
        "pairwise_jaccard": {
            "comparisons": len(jaccard_scores),
            "mean": mean(jaccard_scores) if jaccard_scores else 1.0,
            "population_std": pstdev(jaccard_scores) if jaccard_scores else 0.0,
            "minimum": min(jaccard_scores) if jaccard_scores else 1.0,
            "maximum": max(jaccard_scores) if jaccard_scores else 1.0,
        },
    }


def run_analysis(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> dict:
    source = load_source(input_path)
    runs = source.get("runs")
    design = source.get("design", {})
    sizes = design.get("feature_sizes")
    seeds = design.get("seeds")
    train_levels = design.get("training_diversity_levels")
    eval_levels = {float(v) for v in design.get("evaluation_variation_levels", [])}
    if not isinstance(runs, list) or not runs or not sizes or not seeds or not train_levels or not eval_levels:
        raise ValueError("Experiment 011 runs or design metadata are incomplete.")

    sizes = sorted({int(size) for size in sizes})
    selectors = {size: {} for size in sizes}
    feature_names = set()
    observed = set()

    for record in runs:
        try:
            seed = int(record["seed"])
            train_level = float(record["training_diversity"])
            eval_level = float(record["evaluation_variation"])
            variants = record["variants"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("A run is missing required identifiers or variants.") from exc
        run_key = (seed, train_level, eval_level)
        if run_key in observed:
            raise ValueError(f"Duplicate Experiment 011 evaluation record: {run_key}")
        observed.add(run_key)
        selector_key = (seed, train_level)

        for size in sizes:
            variant_name = f"top_{size}_features"
            if variant_name not in variants:
                raise ValueError(f"Missing {variant_name} in run {run_key}.")
            selected = variants[variant_name].get("selected_features")
            if not isinstance(selected, list) or len(selected) != size:
                raise ValueError(f"Invalid selected feature list for {variant_name} in {run_key}.")
            selected_set = set(selected)
            if len(selected_set) != size:
                raise ValueError(f"Duplicate feature names in {variant_name} for {run_key}.")
            feature_names.update(selected_set)
            previous = selectors[size].get(selector_key)
            if previous is not None and previous != selected_set:
                raise ValueError(
                    f"Selected features changed across evaluation levels for {selector_key}."
                )
            selectors[size][selector_key] = selected_set

    expected_selectors = len(seeds) * len(train_levels)
    expected_runs = expected_selectors * len(eval_levels)
    if len(observed) != expected_runs:
        raise ValueError(f"Incomplete grid: expected {expected_runs} records, found {len(observed)}.")
    if any(len(values) != expected_selectors for values in selectors.values()):
        raise ValueError("One or more feature sizes have incomplete selector coverage.")

    feature_names = sorted(feature_names)
    overall = {}
    by_seed = {}
    by_training_diversity = {}
    for size in sizes:
        overall[str(size)] = summarise_selection_sets(selectors[size], feature_names, size)
        by_seed[str(size)] = {}
        for seed in seeds:
            subset = {
                key: value for key, value in selectors[size].items()
                if key[0] == int(seed)
            }
            by_seed[str(size)][str(seed)] = summarise_selection_sets(
                subset, feature_names, size
            )
        by_training_diversity[str(size)] = {}
        for level in train_levels:
            subset = {
                key: value for key, value in selectors[size].items()
                if key[1] == float(level)
            }
            by_training_diversity[str(size)][str(level)] = summarise_selection_sets(
                subset, feature_names, size
            )

    report = {
        "experiment": "synthetic_cross_seed_feature_selection_stability_013",
        "warning": (
            "Synthetic-only analysis of training-selected feature lists. Results "
            "do not establish physical feature relevance, real sensor robustness, "
            "chainsaw behaviour, kickback detection, or safety."
        ),
        "source_experiment": "synthetic_feature_selection_compact_model_011",
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": sorted(eval_levels),
            "feature_sizes": sizes,
            "unique_selector_conditions": expected_selectors,
            "evaluation_records_validated": len(observed),
            "deduplication": (
                "Each seed/training-diversity selector contributes once; repeated "
                "evaluation records are checked for consistency but do not inflate counts."
            ),
            "stability_metric": (
                "Pairwise Jaccard similarity between selected feature sets; 1.0 "
                "means identical sets and 0.0 means no shared features."
            ),
        },
        "overall_by_feature_size": overall,
        "by_seed": by_seed,
        "by_training_diversity": by_training_diversity,
        "interpretation_note": (
            "Selection frequency and Jaccard similarity describe this training-only "
            "Random Forest impurity-ranking procedure on the abstract synthetic "
            "generator. They are not causal or physical importance measures."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure cross-seed stability of selected synthetic features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = run_analysis(args.input, args.output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nKICKGUARD-AI EXPERIMENT 013")
    print("--------------------------")
    print("Cross-seed feature-selection stability")
    print(f"Unique selectors: {report['design']['unique_selector_conditions']}")
    print(f"Evaluation records validated: {report['design']['evaluation_records_validated']}")
    print("\nFeature-set stability by model size:")
    for size, values in report["overall_by_feature_size"].items():
        j = values["pairwise_jaccard"]
        print(f"  top_{size:>2}: mean Jaccard {j['mean']:.4f} (range {j['minimum']:.4f}-{j['maximum']:.4f})")
        frequent = values["feature_inclusion_frequency"][:5]
        print("           most selected: " + ", ".join(
            f"{item['feature']} ({item['selected_count']}/{item['selector_count']})"
            for item in frequent
        ))
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only selection stability; not physical or safety evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
