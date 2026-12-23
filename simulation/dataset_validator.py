"""
KICKGUARD-AI dataset validator.

Checks the structure and basic integrity of the generated synthetic IMU CSV.
This validates file consistency only; it does not validate physical realism,
chainsaw behaviour, or safety performance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:  # Support both direct script execution and package imports.
    from .config import (
        CLASSES,
        OUTPUT_DIRECTORY,
        OUTPUT_FILENAME,
        SAMPLE_RATE_HZ,
        WINDOW_DURATION_SECONDS,
        WINDOWS_PER_CLASS,
    )
except ImportError:
    from config import (
        CLASSES,
        OUTPUT_DIRECTORY,
        OUTPUT_FILENAME,
        SAMPLE_RATE_HZ,
        WINDOW_DURATION_SECONDS,
        WINDOWS_PER_CLASS,
    )


SENSOR_COLUMNS = [
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

REQUIRED_COLUMNS = [
    "window_id",
    "sample_index",
    "timestamp_s",
    *SENSOR_COLUMNS,
    "label",
    "class_name",
]


def validate_dataset(
    csv_path: str | Path,
    expected_windows_per_class: int | None = WINDOWS_PER_CLASS,
) -> tuple[bool, list[str], list[str]]:
    """
    Validate a generated dataset.

    Returns (is_valid, errors, warnings). Warnings do not fail validation.
    Set expected_windows_per_class to None to skip the expected class-count
    check while retaining all other checks.
    """
    path = Path(csv_path)
    errors: list[str] = []
    warnings: list[str] = []

    if not path.is_file():
        return False, [f"Dataset file not found: {path}"], warnings

    try:
        data = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        return False, [f"Could not read CSV: {exc}"], warnings

    if data.empty:
        return False, ["Dataset is empty."], warnings

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        errors.append("Missing required columns: " + ", ".join(missing_columns))
        return False, errors, warnings

    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        errors.append("Duplicate column names: " + ", ".join(duplicates))

    numeric_columns = ["window_id", "sample_index", "timestamp_s", *SENSOR_COLUMNS, "label"]
    for column in numeric_columns:
        converted = pd.to_numeric(data[column], errors="coerce")
        if converted.isna().any():
            errors.append(f"Column '{column}' contains missing or non-numeric values.")
        elif not converted.map(lambda value: pd.notna(value) and abs(value) != float("inf")).all():
            errors.append(f"Column '{column}' contains infinite values.")

    if errors:
        return False, errors, warnings

    # Numeric conversions are safe after the checks above.
    data["window_id"] = pd.to_numeric(data["window_id"]).astype(int)
    data["sample_index"] = pd.to_numeric(data["sample_index"]).astype(int)
    data["label"] = pd.to_numeric(data["label"]).astype(int)
    data["timestamp_s"] = pd.to_numeric(data["timestamp_s"])

    expected_labels = set(CLASSES.keys())
    actual_labels = set(data["label"].unique())
    if actual_labels != expected_labels:
        errors.append(
            f"Label values do not match configuration. "
            f"Expected {sorted(expected_labels)}, found {sorted(actual_labels)}."
        )

    expected_names = data["label"].map(CLASSES)
    name_mismatch = data["class_name"].astype(str) != expected_names.astype(str)
    if name_mismatch.any():
        errors.append(f"{int(name_mismatch.sum())} class_name value(s) do not match their numeric labels.")

    if data["window_id"].lt(0).any():
        errors.append("window_id contains negative values.")
    if data["sample_index"].lt(0).any():
        errors.append("sample_index contains negative values.")

    samples_per_window = SAMPLE_RATE_HZ * WINDOW_DURATION_SECONDS
    windows = data.groupby("window_id", sort=False)

    if data.groupby("window_id")["label"].nunique().gt(1).any():
        errors.append("At least one window contains more than one label.")
    if data.groupby("window_id")["class_name"].nunique().gt(1).any():
        errors.append("At least one window contains more than one class_name.")

    for window_id, window in windows:
        if len(window) != samples_per_window:
            errors.append(
                f"Window {window_id} has {len(window)} samples; "
                f"expected {samples_per_window}."
            )
            continue

        indices = window["sample_index"].tolist()
        if indices != list(range(samples_per_window)):
            errors.append(f"Window {window_id} has missing, duplicated, or unordered sample_index values.")

        expected_timestamps = pd.Series(
            [index / SAMPLE_RATE_HZ for index in range(samples_per_window)],
            index=window.index,
        )
        if not (window["timestamp_s"].reset_index(drop=True).sub(
            expected_timestamps.reset_index(drop=True)
        ).abs() < 1e-8).all():
            errors.append(f"Window {window_id} has unexpected timestamp values.")

    if expected_windows_per_class is not None:
        counts = data.groupby("label")["window_id"].nunique().to_dict()
        for label, class_name in CLASSES.items():
            actual_count = counts.get(label, 0)
            if actual_count != expected_windows_per_class:
                errors.append(
                    f"Class '{class_name}' has {actual_count} windows; "
                    f"expected {expected_windows_per_class}."
                )

    if data["window_id"].nunique() != data.groupby("window_id").ngroups:
        errors.append("Window identifiers are not unique at the window level.")

    if data.duplicated(subset=["window_id", "sample_index"]).any():
        errors.append("Duplicate (window_id, sample_index) rows found.")

    if data[SENSOR_COLUMNS].abs().gt(1e6).any().any():
        warnings.append("Some synthetic sensor amplitudes exceed 1,000,000; inspect the generated data.")

    if not errors:
        warnings.append(
            "Structural checks passed. This does not establish physical realism "
            "or real-world safety performance."
        )

    return len(errors) == 0, errors, warnings


def main() -> int:
    default_path = Path(OUTPUT_DIRECTORY) / OUTPUT_FILENAME
    parser = argparse.ArgumentParser(
        description="Validate the structure of a KICKGUARD-AI synthetic IMU CSV."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(default_path),
        help=f"CSV file to validate (default: {default_path})",
    )
    parser.add_argument(
        "--skip-class-count",
        action="store_true",
        help="Do not require WINDOWS_PER_CLASS windows in every class.",
    )
    args = parser.parse_args()

    expected_count = None if args.skip_class_count else WINDOWS_PER_CLASS
    valid, errors, warnings = validate_dataset(args.csv_path, expected_count)

    print("KICKGUARD-AI DATASET VALIDATOR")
    print("------------------------------")
    print(f"File: {args.csv_path}")

    if errors:
        print("\nERRORS:")
        for error in errors:
            print(f"  [FAIL] {error}")

    if warnings:
        print("\nNOTES:")
        for warning in warnings:
            print(f"  [INFO] {warning}")

    if valid:
        print("\nRESULT: PASS")
        return 0

    print("\nRESULT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
