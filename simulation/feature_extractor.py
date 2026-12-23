"""
KICKGUARD-AI feature extractor.

Converts each window of abstract synthetic IMU samples into one row of
statistical features for offline machine-learning experiments.

These features describe generated signals only. They are not validated
indicators of real chainsaw behaviour or safety events.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:  # Support direct script execution and package imports.
    from .config import OUTPUT_DIRECTORY, OUTPUT_FILENAME
except ImportError:
    from config import OUTPUT_DIRECTORY, OUTPUT_FILENAME


SENSOR_COLUMNS = [
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

IDENTIFIER_COLUMNS = ["window_id", "label", "class_name"]
FEATURE_NAMES = ["mean", "std", "min", "max", "rms", "range", "energy"]
REQUIRED_COLUMNS = [*IDENTIFIER_COLUMNS, *SENSOR_COLUMNS]


def extract_window_features(window: pd.DataFrame) -> dict[str, int | float | str]:
    """Return one feature dictionary for a single sensor window."""
    if window.empty:
        raise ValueError("Cannot extract features from an empty window.")

    labels = window["label"].unique()
    class_names = window["class_name"].unique()
    if len(labels) != 1 or len(class_names) != 1:
        raise ValueError("Each window must contain exactly one label and class_name.")

    result: dict[str, int | float | str] = {
        "window_id": int(window["window_id"].iloc[0]),
        "label": int(labels[0]),
        "class_name": str(class_names[0]),
    }

    for sensor in SENSOR_COLUMNS:
        values = pd.to_numeric(window[sensor], errors="coerce").to_numpy(dtype=float)

        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(
                f"Sensor column '{sensor}' contains no data or non-finite values."
            )

        mean = float(np.mean(values))
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        rms = float(np.sqrt(np.mean(np.square(values))))

        features = {
            "mean": mean,
            "std": float(np.std(values, ddof=0)),
            "min": minimum,
            "max": maximum,
            "rms": rms,
            "range": maximum - minimum,
            # Mean squared amplitude (rather than sum) keeps this
            # statistic independent of the number of samples in a window.
            "energy": float(np.mean(np.square(values))),
        }

        for feature_name, value in features.items():
            result[f"{sensor}_{feature_name}"] = value

    return result


def extract_features(input_path: str | Path) -> pd.DataFrame:
    """Load a sample-level CSV and return one feature row per window."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {path}")

    try:
        data = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read input CSV: {exc}") from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Input CSV is missing required columns: " + ", ".join(missing))

    if data.empty:
        raise ValueError("Input dataset is empty.")

    for column in ["window_id", "label", *SENSOR_COLUMNS]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    numeric = data[["window_id", "label", *SENSOR_COLUMNS]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Input contains missing, non-numeric, or infinite required values.")

    if not np.equal(data["window_id"], np.floor(data["window_id"])).all():
        raise ValueError("window_id values must be integers.")
    if not np.equal(data["label"], np.floor(data["label"])).all():
        raise ValueError("label values must be integers.")

    rows = []
    for _, window in data.groupby("window_id", sort=True):
        rows.append(extract_window_features(window))

    features = pd.DataFrame(rows)
    if features["window_id"].duplicated().any():
        raise ValueError("Feature output contains duplicate window IDs.")

    return features


def main() -> int:
    default_input = Path(OUTPUT_DIRECTORY) / OUTPUT_FILENAME
    default_output = Path(OUTPUT_DIRECTORY) / "imu_features.csv"

    parser = argparse.ArgumentParser(
        description="Extract statistical features from KICKGUARD-AI synthetic IMU windows."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=str(default_input),
        help=f"Sample-level input CSV (default: {default_input})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(default_output),
        help=f"Feature CSV output path (default: {default_output})",
    )
    args = parser.parse_args()

    try:
        features = extract_features(args.input_csv)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(output_path, index=False)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    feature_columns = [
        column for column in features.columns
        if column not in IDENTIFIER_COLUMNS
    ]

    print("KICKGUARD-AI FEATURE EXTRACTOR")
    print("------------------------------")
    print(f"Input windows: {len(features):,}")
    print(f"Features per window: {len(feature_columns)}")
    print(f"Total feature values: {len(features) * len(feature_columns):,}")
    print(f"Classes: {features['class_name'].nunique()}")
    print(f"Saved to: {output_path}")
    print("\nNOTE: Features describe abstract synthetic signals only.")
    print("They do not establish real-world detection or safety performance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
