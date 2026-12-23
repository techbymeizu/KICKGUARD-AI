"""
KICKGUARD-AI Experiment 003: synthetic feature normalisation comparison.

Compares an unchanged-feature baseline, training-set StandardScaler, and
per-window per-channel centring/scaling. All methods use identical synthetic
windows, window-level splits, model settings, and evaluation perturbations.

Offline synthetic software research only. No physical sensor, machinery,
kickback, or safety-system behaviour is represented or validated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "normalisation_metrics.json"
DEFAULT_MODELS = ROOT / "machine-learning" / "models" / "normalisation_models.joblib"
SENSOR_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
]
IDENTIFIER_COLUMNS = {"window_id", "label", "class_name"}
EPSILON = 1e-8


def make_features(samples: pd.DataFrame) -> pd.DataFrame:
    """Extract the project's existing 42 statistical features per window."""
    from simulation.feature_extractor import extract_window_features

    rows = [
        extract_window_features(window)
        for _, window in samples.groupby("window_id", sort=True)
    ]
    return pd.DataFrame(rows)


def normalise_each_window(samples: pd.DataFrame) -> pd.DataFrame:
    """
    Centre and scale each window/channel independently before feature extraction.

    This deliberately removes per-channel mean and scale information. It is
    an experimental comparison, not a recommended sensor-processing recipe.
    """
    result = samples.copy()
    for _, indices in result.groupby("window_id", sort=False).groups.items():
        values = result.loc[indices, SENSOR_COLUMNS].to_numpy(dtype=float)
        means = values.mean(axis=0, keepdims=True)
        stds = values.std(axis=0, keepdims=True)
        stds = np.where(stds < EPSILON, 1.0, stds)
        result.loc[indices, SENSOR_COLUMNS] = (values - means) / stds
    return result


def perturb_samples(
    samples: pd.DataFrame,
    *,
    gain: float = 1.0,
    noise_std: float = 0.0,
    offset_std: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Apply the same abstract transformations used in Experiment 002."""
    if gain <= 0 or noise_std < 0 or offset_std < 0:
        raise ValueError("gain must be positive; noise and offset must be non-negative.")
    result = samples.copy()
    rng = np.random.default_rng(seed)
    values = result[SENSOR_COLUMNS].to_numpy(dtype=float) * gain
    if noise_std:
        values += rng.normal(0.0, noise_std, size=values.shape)
    if offset_std:
        values += rng.normal(0.0, offset_std, size=(1, len(SENSOR_COLUMNS)))
    result.loc[:, SENSOR_COLUMNS] = values
    return result


def make_classifier(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )


def score(model, features: pd.DataFrame, feature_columns: list[str],
          label_names: dict[int, str]) -> dict:
    X = features[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(features["label"], errors="coerce").astype(int)
    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Evaluation features contain missing or non-finite values.")
    labels = sorted(label_names)
    predictions = model.predict(X)
    names = [label_names[label] for label in labels]
    return {
        "windows": int(len(features)),
        "accuracy": float(accuracy_score(y, predictions)),
        "classification_report": classification_report(
            y, predictions, labels=labels, target_names=names,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y, predictions, labels=labels).tolist(),
        "confusion_matrix_labels": names,
    }


def run_experiment(output_path: Path = DEFAULT_OUTPUT,
                   models_path: Path = DEFAULT_MODELS,
                   seed: int = 42,
                   evaluation_seed: int = 2027,
                   windows_per_class: int = 500,
                   evaluation_windows_per_class: int = 300) -> dict:
    from simulation.sensor_generator import generate_dataset

    # Generate one reproducible training corpus, then split by whole window.
    training_samples = generate_dataset(windows_per_class=windows_per_class, seed=seed)
    raw_features = make_features(training_samples)
    feature_columns = [
        column for column in raw_features.columns
        if column not in IDENTIFIER_COLUMNS
    ]
    if len(feature_columns) != 42:
        raise ValueError(f"Expected 42 features, found {len(feature_columns)}.")
    if raw_features["window_id"].duplicated().any():
        raise ValueError("Expected one feature row per window.")

    labels_frame = raw_features[["window_id", "label"]]
    train_ids, test_ids = train_test_split(
        labels_frame["window_id"],
        test_size=0.2,
        random_state=seed,
        stratify=labels_frame["label"],
    )
    train_ids, test_ids = set(train_ids), set(test_ids)
    if train_ids & test_ids:
        raise RuntimeError("Window leakage detected.")

    label_names = {
        int(label): str(name)
        for label, name in raw_features[["label", "class_name"]]
        .drop_duplicates().itertuples(index=False, name=None)
    }
    if len(label_names) != 3:
        raise ValueError("Expected exactly three synthetic classes.")

    # The per-window strategy normalises raw samples independently before
    # calculating features; it does not use information from other windows.
    per_window_features = make_features(normalise_each_window(training_samples))

    variants = {
        "baseline": {
            "train_features": raw_features,
            "test_features": raw_features,
            "scaler": False,
            "description": "Original 42 features with no scaling.",
        },
        "standard_scaler": {
            "train_features": raw_features,
            "test_features": raw_features,
            "scaler": True,
            "description": "StandardScaler fitted on training windows only.",
        },
        "per_window_channel_standardisation": {
            "train_features": per_window_features,
            "test_features": per_window_features,
            "scaler": False,
            "description": (
                "Each window and channel is independently mean-centred and "
                "divided by its own standard deviation before feature extraction."
            ),
        },
    }

    models = {}
    results = {}
    for name, variant in variants.items():
        frame = variant["train_features"]
        train = frame[frame["window_id"].isin(train_ids)].copy()
        test = frame[frame["window_id"].isin(test_ids)].copy()
        X_train = train[feature_columns].astype(float)
        y_train = train["label"].astype(int)
        X_test = test[feature_columns].astype(float)
        y_test = test["label"].astype(int)

        if variant["scaler"]:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", make_classifier(seed)),
            ])
        else:
            model = make_classifier(seed)
        model.fit(X_train, y_train)

        holdout = score(model, test, feature_columns, label_names)
        results[name] = {
            "description": variant["description"],
            "holdout_clean": holdout,
            "distribution_shift": {},
        }
        models[name] = {
            "model": model,
            "feature_columns": feature_columns,
            "label_names": label_names,
            "preprocessing": name,
        }

    # A separate, shared evaluation corpus ensures all variants see the same
    # independent windows and exact same perturbation draws.
    evaluation_samples = generate_dataset(
        windows_per_class=evaluation_windows_per_class,
        seed=evaluation_seed,
    )
    scenarios = {
        "independent_clean": evaluation_samples,
        "gain_1_5": perturb_samples(evaluation_samples, gain=1.5, seed=evaluation_seed + 1),
        "added_noise_0_10": perturb_samples(
            evaluation_samples, noise_std=0.10, seed=evaluation_seed + 2
        ),
        "channel_offset_std_0_10": perturb_samples(
            evaluation_samples, offset_std=0.10, seed=evaluation_seed + 3
        ),
        "combined_perturbation": perturb_samples(
            evaluation_samples, gain=1.5, noise_std=0.10,
            offset_std=0.10, seed=evaluation_seed + 4,
        ),
    }

    for scenario_name, scenario_samples in scenarios.items():
        for variant_name, variant in variants.items():
            processed = (
                normalise_each_window(scenario_samples)
                if variant_name == "per_window_channel_standardisation"
                else scenario_samples
            )
            features = make_features(processed)
            results[variant_name]["distribution_shift"][scenario_name] = score(
                models[variant_name]["model"], features, feature_columns, label_names
            )

    report = {
        "experiment": "synthetic_feature_normalisation_003",
        "warning": (
            "Synthetic-only software experiment. Results do not measure real sensor "
            "robustness, chainsaw behaviour, kickback detection, or safety."
        ),
        "training_seed": seed,
        "evaluation_seed": evaluation_seed,
        "training_windows_per_class": windows_per_class,
        "evaluation_windows_per_class": evaluation_windows_per_class,
        "train_test_split": "stratified 80/20 split by unique window_id; same IDs for all variants",
        "features": feature_columns,
        "classes": {str(key): value for key, value in label_names.items()},
        "variants": results,
        "interpretation_note": (
            "StandardScaler statistics are fitted only on training data. Per-window "
            "channel standardisation removes each channel's within-window mean and "
            "scale, which may also remove class-discriminative amplitude information. "
            "All perturbations use arbitrary synthetic units."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(models, models_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare feature normalisation strategies on synthetic data."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-seed", type=int, default=2027)
    parser.add_argument("--windows-per-class", type=int, default=500)
    parser.add_argument("--evaluation-windows-per-class", type=int, default=300)
    args = parser.parse_args()
    if args.windows_per_class < 10 or args.evaluation_windows_per_class < 10:
        parser.error("Both window counts must be at least 10.")
    try:
        report = run_experiment(
            args.output, args.models, args.seed, args.evaluation_seed,
            args.windows_per_class, args.evaluation_windows_per_class,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print("KICKGUARD-AI EXPERIMENT 003")
    print("--------------------------")
    print("Three preprocessing variants; identical synthetic windows and split.")
    for name, result in report["variants"].items():
        print(f"{name:42s} holdout: {result['holdout_clean']['accuracy']:.3f}")
        for scenario, metrics in result["distribution_shift"].items():
            print(f"  {scenario:38s} {metrics['accuracy']:.3f}")
    print(f"Metrics saved to: {args.output}")
    print(f"Model bundles saved to: {args.models}")
    print("\nNOTE: Synthetic-only results; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
