"""
KICKGUARD-AI synthetic distribution-shift experiment.

Evaluates the saved baseline model on a separately generated synthetic
dataset, then applies controlled, abstract signal perturbations. This is
offline software research only; perturbations are not physical sensor
calibration, measured machinery behaviour, or safety-event simulations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_MODEL = ROOT / "machine-learning" / "models" / "random_forest.joblib"
DEFAULT_OUTPUT = ROOT / "machine-learning" / "models" / "robustness_metrics.json"
SENSOR_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
]


def make_features(samples: pd.DataFrame) -> pd.DataFrame:
    """Extract the same 42 statistical features from each synthetic window."""
    try:
        from simulation.feature_extractor import extract_window_features
    except ImportError:
        from feature_extractor import extract_window_features

    rows = [
        extract_window_features(window)
        for _, window in samples.groupby("window_id", sort=True)
    ]
    return pd.DataFrame(rows)


def perturb_samples(
    samples: pd.DataFrame,
    *,
    gain: float = 1.0,
    noise_std: float = 0.0,
    offset_std: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Apply global abstract feature-domain perturbations to synthetic channels."""
    if gain <= 0 or noise_std < 0 or offset_std < 0:
        raise ValueError("gain must be positive; noise and offset must be non-negative.")

    result = samples.copy()
    rng = np.random.default_rng(seed)
    values = result[SENSOR_COLUMNS].to_numpy(dtype=float)
    values = values * gain
    if noise_std:
        values += rng.normal(0.0, noise_std, size=values.shape)
    if offset_std:
        # One offset per channel, shared across the generated evaluation set.
        offsets = rng.normal(0.0, offset_std, size=(1, len(SENSOR_COLUMNS)))
        values += offsets
    result.loc[:, SENSOR_COLUMNS] = values
    return result


def score_scenario(
    model,
    features: pd.DataFrame,
    feature_columns: list[str],
    label_names: dict[int, str],
) -> dict:
    X = features[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(features["label"], errors="coerce").astype(int)
    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Generated evaluation features contain invalid values.")

    predictions = model.predict(X)
    labels = sorted(label_names)
    names = [label_names[label] for label in labels]
    report = classification_report(
        y, predictions, labels=labels, target_names=names,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(y, predictions, labels=labels)
    return {
        "windows": int(len(features)),
        "accuracy": float(accuracy_score(y, predictions)),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": names,
    }


def run_experiment(
    model_path: Path,
    output_path: Path,
    windows_per_class: int = 300,
    seed: int = 2027,
) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    try:
        from simulation.sensor_generator import generate_dataset
    except ImportError:
        from sensor_generator import generate_dataset

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or not {"model", "feature_columns", "label_names"} <= set(bundle):
        raise ValueError("Model file does not contain the expected model bundle.")

    feature_columns = list(bundle["feature_columns"])
    label_names = {int(key): str(value) for key, value in bundle["label_names"].items()}

    # New seed and new windows: these rows were not used by baseline training.
    independent_samples = generate_dataset(windows_per_class=windows_per_class, seed=seed)
    scenarios = {
        "independent_clean": independent_samples,
        "gain_1_5": perturb_samples(independent_samples, gain=1.5, seed=seed + 1),
        "added_noise_0_10": perturb_samples(independent_samples, noise_std=0.10, seed=seed + 2),
        "channel_offset_std_0_10": perturb_samples(independent_samples, offset_std=0.10, seed=seed + 3),
        "combined_perturbation": perturb_samples(
            independent_samples, gain=1.5, noise_std=0.10,
            offset_std=0.10, seed=seed + 4,
        ),
    }

    results = {}
    for name, samples in scenarios.items():
        features = make_features(samples)
        results[name] = score_scenario(
            bundle["model"], features, feature_columns, label_names
        )

    report = {
        "experiment": "synthetic_distribution_shift_002",
        "warning": (
            "Synthetic-only software stress test. These results do not measure "
            "real sensor robustness, chainsaw behaviour, kickback detection, or safety."
        ),
        "model": str(model_path),
        "generation_seed": seed,
        "windows_per_class": windows_per_class,
        "classes": label_names,
        "perturbation_units": (
            "All perturbations use arbitrary synthetic channel units, not calibrated "
            "physical units. Perturbations are applied uniformly across classes."
        ),
        "scenarios": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run offline synthetic distribution-shift checks."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--windows-per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if args.windows_per_class < 10:
        parser.error("--windows-per-class must be at least 10.")

    try:
        report = run_experiment(
            args.model, args.output, args.windows_per_class, args.seed
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print("KICKGUARD-AI EXPERIMENT 002")
    print("--------------------------")
    print("Independent synthetic evaluation; no training or model modification.")
    for name, result in report["scenarios"].items():
        print(f"{name:28s} accuracy: {result['accuracy']:.3f}")
    print(f"Results saved to: {args.output}")
    print("\nNOTE: Synthetic-only software stress test; not real-world safety performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
