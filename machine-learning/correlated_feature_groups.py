"""
KICKGUARD-AI Experiment 009: correlated feature-group permutation.

Compares ordinary one-feature-at-a-time permutation with group permutation.
All columns in a group receive the same row permutation, preserving their
within-group relationships while breaking their association with the label.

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
ML_DIR = ROOT / "machine-learning"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import feature_investigation as experiment_008
from simulation.sensor_generator import generate_dataset

DEFAULT_INPUT = ROOT / "machine-learning" / "models" / "dataset_diversity_metrics.json"
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "correlated_feature_groups_metrics.json"
CLASS_NAMES = ["normal", "vibration", "anomalous"]
LABELS = [0, 1, 2]
CHANNELS = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
GROUP_STATS = ["std", "min", "max", "rms", "range", "energy"]


def progress_bar(done: int, total: int) -> None:
    width = 28
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\rProgress: [{bar}] {100.0 * done / total:5.1f}% ({done}/{total})")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


def build_groups() -> dict[str, list[str]]:
    groups = {
        f"{channel}_magnitude_bundle": [f"{channel}_{stat}" for stat in GROUP_STATS]
        for channel in CHANNELS
    }
    # This trio was the top three individual features in all 12 conditions
    # in the five-repeat Experiment 008 run.
    groups["gyro_z_energy_range_rms"] = [
        "gyro_z_energy",
        "gyro_z_range",
        "gyro_z_rms",
    ]
    return groups


def metric_values(y: np.ndarray, prediction: np.ndarray) -> dict:
    recall = recall_score(y, prediction, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(
            y, prediction, labels=LABELS, average="macro", zero_division=0
        )),
        "class_recall": {
            CLASS_NAMES[index]: float(recall[index]) for index in range(3)
        },
    }


def group_permutation_analysis(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: dict[str, list[str]],
    seed: int,
    repeats: int,
) -> dict:
    baseline = metric_values(y, model.predict(X))
    rng = np.random.default_rng(seed)
    values = X.to_numpy(dtype=float, copy=True)
    column_positions = {name: index for index, name in enumerate(X.columns)}
    frame = X.copy()
    results = {}

    for group_name, members in groups.items():
        missing = [name for name in members if name not in column_positions]
        if missing:
            raise ValueError(f"Unknown features in group {group_name}: {missing}")
        indices = [column_positions[name] for name in members]
        drops = {"accuracy": [], "macro_f1": [], "class_recall": {
            class_name: [] for class_name in CLASS_NAMES
        }}
        for _ in range(repeats):
            # One shared row permutation for every column preserves the
            # relationships between features inside this group.
            order = rng.permutation(len(values))
            frame.iloc[:, indices] = values[order][:, indices]
            measured = metric_values(y, model.predict(frame))
            drops["accuracy"].append(baseline["accuracy"] - measured["accuracy"])
            drops["macro_f1"].append(baseline["macro_f1"] - measured["macro_f1"])
            for class_name in CLASS_NAMES:
                drops["class_recall"][class_name].append(
                    baseline["class_recall"][class_name]
                    - measured["class_recall"][class_name]
                )

        results[group_name] = {
            "features": members,
            "accuracy_drop_mean": mean(drops["accuracy"]),
            "accuracy_drop_repeat_std": pstdev(drops["accuracy"]),
            "macro_f1_drop_mean": mean(drops["macro_f1"]),
            "macro_f1_drop_repeat_std": pstdev(drops["macro_f1"]),
            "class_recall_drop_mean": {
                name: mean(scores) for name, scores in drops["class_recall"].items()
            },
        }

    return {"baseline": baseline, "groups": results}


def aggregate_group_results(records: list[dict], groups: dict[str, list[str]]) -> dict:
    summary = {}
    for group_name, members in groups.items():
        group_runs = [record["groups"][group_name] for record in records]
        individual = {}
        for feature in members:
            scores = [
                record["individual"]["features"][feature]["macro_f1_drop_mean"]
                for record in records
            ]
            individual[feature] = {
                "mean": mean(scores),
                "seed_std": pstdev(scores),
            }
        summary[group_name] = {
            "features": members,
            "macro_f1_drop_mean": {
                "mean": mean(item["macro_f1_drop_mean"] for item in group_runs),
                "seed_std": pstdev(item["macro_f1_drop_mean"] for item in group_runs),
                "repeat_std_mean": mean(item["macro_f1_drop_repeat_std"] for item in group_runs),
            },
            "accuracy_drop_mean": {
                "mean": mean(item["accuracy_drop_mean"] for item in group_runs),
                "seed_std": pstdev(item["accuracy_drop_mean"] for item in group_runs),
            },
            "class_recall_drop_mean": {
                class_name: {
                    "mean": mean(item["class_recall_drop_mean"][class_name] for item in group_runs),
                    "seed_std": pstdev(
                        item["class_recall_drop_mean"][class_name] for item in group_runs
                    ),
                }
                for class_name in CLASS_NAMES
            },
            "individual_member_macro_f1_drop": individual,
        }
    return summary


def run_experiment(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    repeats: int = 5,
) -> dict:
    if repeats < 1 or repeats > 10:
        raise ValueError("Permutation repeats must be between 1 and 10.")
    try:
        source = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 006 metrics: {exc}") from exc

    seeds, train_levels, eval_levels, _ = experiment_008.validate_source(source)
    feature_names = experiment_008.load_feature_columns([])
    groups = build_groups()
    all_records = []
    total = len(seeds) * len(train_levels) * len(eval_levels)
    completed = 0

    for seed in seeds:
        raw_train = generate_dataset(windows_per_class=500, seed=seed)
        eval_seed = seed + 200_003
        raw_eval = generate_dataset(windows_per_class=200, seed=eval_seed)

        eval_cache = {}
        for eval_index, eval_level in enumerate(eval_levels):
            varied = experiment_008.apply_window_diversity(
                raw_eval, eval_level, eval_seed + 40_009 + eval_index * 1_013
            )
            features = experiment_008.build_features(varied)
            eval_cache[eval_level] = (
                features[feature_names].astype(float),
                features["label"].to_numpy(dtype=int),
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
                raise ValueError("Feature schema differs from Experiment 008's 42-feature schema.")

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

            for eval_index, eval_level in enumerate(eval_levels):
                X, y = eval_cache[eval_level]
                analysis_seed = (
                    seed + 80_021 + train_index * 1_009 + eval_index * 101
                )
                # Reuse Experiment 008's individual permutation procedure so
                # group effects can be compared with the same individual
                # feature baseline and randomisation sequence.
                individual = experiment_008.permutation_analysis(
                    model, X, y, feature_names,
                    seed=analysis_seed, repeats=repeats,
                )
                grouped = group_permutation_analysis(
                    model, X, y, groups,
                    seed=analysis_seed + 900_001, repeats=repeats,
                )
                all_records.append({
                    "seed": seed,
                    "training_diversity": train_level,
                    "evaluation_variation": eval_level,
                    "individual": individual,
                    "grouped": grouped,
                })
                completed += 1
                progress_bar(completed, total)

    summary = {}
    for train_level in train_levels:
        summary[str(train_level)] = {}
        for eval_level in eval_levels:
            matching = [
                record for record in all_records
                if record["training_diversity"] == train_level
                and record["evaluation_variation"] == eval_level
            ]
            group_records = [record["grouped"]["groups"] for record in matching]
            # Flatten group dictionaries while retaining the per-seed records.
            group_summary = aggregate_group_results(
                [
                    {
                        "groups": record["grouped"]["groups"],
                        "individual": record["individual"],
                    }
                    for record in matching
                ],
                groups,
            )
            ranked = sorted(
                [
                    {
                        "group": name,
                        "features": data["features"],
                        "macro_f1_drop_mean": data["macro_f1_drop_mean"],
                    }
                    for name, data in group_summary.items()
                ],
                key=lambda item: item["macro_f1_drop_mean"]["mean"],
                reverse=True,
            )
            summary[str(train_level)][str(eval_level)] = {
                "seeds": len(matching),
                "baseline_accuracy_mean": mean(
                    record["individual"]["baseline_accuracy"] for record in matching
                ),
                "baseline_macro_f1_mean": mean(
                    record["individual"]["baseline_macro_f1"] for record in matching
                ),
                "ranked_groups": ranked,
                "groups": group_summary,
            }

    report = {
        "experiment": "synthetic_correlated_feature_groups_009",
        "warning": (
            "Synthetic-only software analysis. Feature-group importance is not causal "
            "or physical evidence and does not establish real-world detection or safety."
        ),
        "source_experiment": "synthetic_dataset_diversity_006",
        "related_experiment": "synthetic_feature_level_investigation_008",
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": eval_levels,
            "classes": CLASS_NAMES,
            "features": feature_names,
            "permutation_repeats": repeats,
            "models_trained": len(seeds) * len(train_levels),
            "evaluation_runs": len(all_records),
            "feature_groups": groups,
            "group_permutation_method": (
                "All columns in a group are shuffled together using one shared row "
                "permutation. This preserves within-group relationships while "
                "breaking the group's alignment with the target labels."
            ),
            "individual_comparison": (
                "Individual feature scores are recalculated using Experiment 008's "
                "permutation method and seed scheme for direct comparison."
            ),
        },
        "summary": summary,
        "interpretation_note": (
            "A group permutation score measures model dependence on the group as a "
            "whole under this synthetic evaluation distribution. It is not the sum "
            "of individual feature scores. Overlapping groups are intentionally "
            "reported separately and must not be added together."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure grouped feature importance in the synthetic KICKGUARD-AI pipeline."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        report = run_experiment(args.input, args.output, args.repeats)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nKICKGUARD-AI EXPERIMENT 009")
    print("--------------------------")
    print("Correlated feature-group permutation")
    print(f"Training diversity levels: {len(report['design']['training_diversity_levels'])}")
    print(f"Evaluation variation levels: {len(report['design']['evaluation_variation_levels'])}")
    print(f"Seeds: {len(report['design']['seeds'])}")
    print(f"Feature groups: {len(report['design']['feature_groups'])}")
    print(f"Permutation repeats: {report['design']['permutation_repeats']}")
    print("\nGrouped macro-F1 permutation importance (mean across seeds):")
    for train_level in report["design"]["training_diversity_levels"]:
        for eval_level in report["design"]["evaluation_variation_levels"]:
            ranked = report["summary"][str(train_level)][str(eval_level)]["ranked_groups"]
            top = ranked[:3]
            print(
                f"  Train {train_level:.0%} / Eval {eval_level:.0%}: "
                + ", ".join(
                    f"{item['group']} ({item['macro_f1_drop_mean']['mean']:+.4f})"
                    for item in top
                )
            )
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only analysis; group importance is not causal or physical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
