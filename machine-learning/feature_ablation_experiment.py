"""
KICKGUARD-AI Experiment 010: feature redundancy and ablation.

Retrains the same Random Forest configuration using the full 42-feature
schema and seven leave-one-group-out feature subsets. Each reduced model is
evaluated on the same independent synthetic datasets as the full model.

This is a retraining-based ablation: it measures whether the remaining
features can compensate after a group is removed. It is not the same as
permutation importance. Groups intentionally overlap, so their ablation
results must be interpreted separately and must not be added.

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
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "feature_ablation_metrics.json"
CLASS_NAMES = ["normal", "vibration", "anomalous"]
LABELS = [0, 1, 2]
CHANNELS = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
GROUP_STATS = ["std", "min", "max", "rms", "range", "energy"]


def build_groups() -> dict[str, list[str]]:
    groups = {
        f"{channel}_magnitude_bundle": [
            f"{channel}_{stat}" for stat in GROUP_STATS
        ]
        for channel in CHANNELS
    }
    groups["gyro_z_energy_range_rms"] = [
        "gyro_z_energy", "gyro_z_range", "gyro_z_rms"
    ]
    return groups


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


def score_model(model, features, columns: list[str], y: np.ndarray) -> dict:
    predictions = model.predict(features[columns].astype(float))
    recall = recall_score(
        y, predictions, labels=LABELS, average=None, zero_division=0
    )
    matrix = confusion_matrix(y, predictions, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(
            y, predictions, labels=LABELS, average="macro", zero_division=0
        )),
        "class_recall": {
            CLASS_NAMES[index]: float(recall[index]) for index in range(3)
        },
        "confusion_matrix": matrix.tolist(),
    }


def aggregate_condition(records: list[dict], variant_names: list[str]) -> dict:
    result = {}
    for variant in variant_names:
        variant_records = [record["variants"][variant] for record in records]
        accuracy = [item["accuracy"] for item in variant_records]
        macro_f1 = [item["macro_f1"] for item in variant_records]
        recalls = {
            class_name: [item["class_recall"][class_name] for item in variant_records]
            for class_name in CLASS_NAMES
        }
        pooled_matrix = np.sum(
            [np.asarray(item["confusion_matrix"], dtype=int) for item in variant_records],
            axis=0,
        )
        result[variant] = {
            "accuracy_mean": mean(accuracy),
            "accuracy_seed_std": pstdev(accuracy),
            "macro_f1_mean": mean(macro_f1),
            "macro_f1_seed_std": pstdev(macro_f1),
            "class_recall_mean": {
                name: mean(values) for name, values in recalls.items()
            },
            "class_recall_seed_std": {
                name: pstdev(values) for name, values in recalls.items()
            },
            "pooled_confusion_matrix": pooled_matrix.tolist(),
        }

    baseline_records = [record["variants"]["full_42_features"] for record in records]
    for variant in variant_names:
        if variant == "full_42_features":
            continue
        paired_accuracy = [
            record["variants"][variant]["accuracy"] - baseline_records[index]["accuracy"]
            for index, record in enumerate(records)
        ]
        paired_macro_f1 = [
            record["variants"][variant]["macro_f1"] - baseline_records[index]["macro_f1"]
            for index, record in enumerate(records)
        ]
        result[variant]["delta_vs_full"] = {
            "accuracy_mean": mean(paired_accuracy),
            "accuracy_seed_std": pstdev(paired_accuracy),
            "macro_f1_mean": mean(paired_macro_f1),
            "macro_f1_seed_std": pstdev(paired_macro_f1),
            "class_recall_mean": {
                name: mean([
                    record["variants"][variant]["class_recall"][name]
                    - baseline_records[index]["class_recall"][name]
                    for index, record in enumerate(records)
                ])
                for name in CLASS_NAMES
            },
        }
    return result


def run_experiment(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict:
    try:
        source = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read Experiment 006 metrics: {exc}") from exc

    seeds, train_levels, eval_levels, _ = experiment_008.validate_source(source)
    feature_names = experiment_008.load_feature_columns([])
    groups = build_groups()
    variants = {"full_42_features": feature_names.copy()}
    for group_name, members in groups.items():
        missing = [feature for feature in members if feature not in feature_names]
        if missing:
            raise ValueError(f"Unknown features in group {group_name}: {missing}")
        remaining = [feature for feature in feature_names if feature not in set(members)]
        if len(remaining) < 1:
            raise ValueError(f"Ablation {group_name} removed every feature.")
        variants[f"without_{group_name}"] = remaining

    records = []
    total = len(seeds) * len(train_levels) * len(eval_levels) * len(variants)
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
                    "Feature schema differs from Experiment 008's 42-feature schema."
                )

            trained_models = {}
            for variant_name, columns in variants.items():
                model = RandomForestClassifier(
                    n_estimators=300,
                    random_state=seed,
                    class_weight="balanced",
                    n_jobs=-1,
                )
                model.fit(
                    train_features[columns].astype(float),
                    train_features["label"].astype(int),
                )
                trained_models[variant_name] = model

            for eval_level in eval_levels:
                eval_features, y = eval_cache[eval_level]
                variant_metrics = {}
                for variant_name, columns in variants.items():
                    variant_metrics[variant_name] = score_model(
                        trained_models[variant_name], eval_features, columns, y
                    )
                    completed += 1
                    progress_bar(completed, total)

                records.append({
                    "seed": seed,
                    "training_diversity": train_level,
                    "evaluation_variation": eval_level,
                    "variants": variant_metrics,
                })

    variant_names = list(variants)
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
                "seeds": len(matching),
                "variants": aggregate_condition(matching, variant_names),
            }

    overall_records = {}
    for variant in variant_names:
        variant_runs = [record["variants"][variant] for record in records]
        overall_records[variant] = {
            "feature_count": len(variants[variant]),
            "accuracy_mean": mean(item["accuracy"] for item in variant_runs),
            "macro_f1_mean": mean(item["macro_f1"] for item in variant_runs),
        }
        if variant != "full_42_features":
            deltas = [
                record["variants"][variant]["macro_f1"]
                - record["variants"]["full_42_features"]["macro_f1"]
                for record in records
            ]
            accuracy_deltas = [
                record["variants"][variant]["accuracy"]
                - record["variants"]["full_42_features"]["accuracy"]
                for record in records
            ]
            overall_records[variant]["delta_vs_full"] = {
                "accuracy_mean": mean(accuracy_deltas),
                "accuracy_seed_condition_std": pstdev(accuracy_deltas),
                "macro_f1_mean": mean(deltas),
                "macro_f1_seed_condition_std": pstdev(deltas),
            }

    report = {
        "experiment": "synthetic_feature_redundancy_ablation_010",
        "warning": (
            "Synthetic-only software experiment. Results do not establish physical "
            "feature relevance, real sensor robustness, chainsaw behaviour, kickback "
            "detection, or safety performance."
        ),
        "source_experiment": "synthetic_dataset_diversity_006",
        "related_experiments": [
            "synthetic_feature_level_investigation_008",
            "synthetic_correlated_feature_groups_009",
        ],
        "design": {
            "seeds": seeds,
            "training_diversity_levels": train_levels,
            "evaluation_variation_levels": eval_levels,
            "classes": CLASS_NAMES,
            "full_feature_count": len(feature_names),
            "groups": groups,
            "variants": {
                name: {
                    "feature_count": len(columns),
                    "removed_features": (
                        [] if name == "full_42_features"
                        else [feature for feature in feature_names if feature not in columns]
                    ),
                }
                for name, columns in variants.items()
            },
            "models_trained": len(seeds) * len(train_levels) * len(variants),
            "evaluation_runs": len(records) * len(variants),
            "training_windows_per_class": 500,
            "evaluation_windows_per_class": 200,
            "model": (
                "RandomForestClassifier(n_estimators=300, class_weight='balanced', "
                "n_jobs=-1); random_state is the corresponding seed."
            ),
            "method": (
                "Train a fresh model from scratch for each feature subset. The full "
                "42-feature model is the paired reference. Each ablation removes all "
                "features in one predefined group; all models use identical generated "
                "training/evaluation corpora and model settings for a given seed and "
                "diversity condition."
            ),
            "group_overlap_note": (
                "The focused gyro_z_energy_range_rms group overlaps the full "
                "gyro_z_magnitude_bundle. Ablations are separate comparisons against "
                "the full model and are not additive."
            ),
        },
        "overall_summary": overall_records,
        "summary": summary,
        "runs": records,
        "interpretation_note": (
            "Ablation measures how performance changes after retraining without a "
            "feature group. A small drop can mean the remaining features compensate; "
            "it does not prove that the removed features are intrinsically redundant. "
            "Ablation outcomes depend on the synthetic generator, training procedure, "
            "model family, seeds, and evaluation conditions."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run feature-group ablation on the synthetic KICKGUARD-AI dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        report = run_experiment(args.input, args.output)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    design = report["design"]
    print("\nKICKGUARD-AI EXPERIMENT 010")
    print("--------------------------")
    print("Feature redundancy and ablation analysis")
    print(f"Training diversity levels: {len(design['training_diversity_levels'])}")
    print(f"Evaluation variation levels: {len(design['evaluation_variation_levels'])}")
    print(f"Seeds: {len(design['seeds'])}")
    print(f"Feature groups removed: {len(design['groups'])}")
    print(f"Model variants: {len(design['variants'])}")
    print(f"Models trained: {design['models_trained']}")
    print(f"Independent evaluation conditions: {design['evaluation_runs']}")
    print("\nMean macro-F1 change versus full 42-feature model:")
    for name, values in report["overall_summary"].items():
        if name == "full_42_features":
            print(
                f"  {name}: {values['macro_f1_mean']:.4f} "
                f"({values['feature_count']} features)"
            )
        else:
            delta = values["delta_vs_full"]["macro_f1_mean"]
            print(
                f"  {name}: {delta:+.4f} "
                f"({values['feature_count']} features)"
            )
    print(f"\nResults saved to: {args.output}")
    print("\nNOTE: Synthetic-only ablation; not physical or safety evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
