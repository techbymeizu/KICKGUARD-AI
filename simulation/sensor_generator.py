"""
KICKGUARD-AI synthetic six-axis IMU data generator.

Research-only synthetic data. The generated classes are abstract signal
patterns, not measured or physically validated chainsaw/kickback signatures.
"""

from pathlib import Path

import numpy as np
import pandas as pd

try:  # Supports both direct script execution and package imports.
    from .config import (
        CLASSES,
        OUTPUT_DIRECTORY,
        OUTPUT_FILENAME,
        RANDOM_SEED,
        SAMPLE_RATE_HZ,
        WINDOW_DURATION_SECONDS,
        WINDOWS_PER_CLASS,
    )
except ImportError:
    from config import (
        CLASSES,
        OUTPUT_DIRECTORY,
        OUTPUT_FILENAME,
        RANDOM_SEED,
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


def generate_window(class_id: int, window_id: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate one labelled, abstract six-channel signal window."""
    if class_id not in CLASSES:
        raise ValueError(f"Unknown class_id: {class_id}")

    sample_count = SAMPLE_RATE_HZ * WINDOW_DURATION_SECONDS
    time = np.arange(sample_count, dtype=float) / SAMPLE_RATE_HZ

    # Channel-specific offsets, amplitudes and noise prevent identical
    # copies of the same pattern appearing in every sensor axis.
    channel_scale = np.array([1.0, 0.85, 1.15, 0.7, 0.9, 0.8])
    noise = rng.normal(0.0, 0.12, size=(sample_count, 6)) * channel_scale
    signals = noise.copy()

    if class_id == 0:
        # Low-amplitude, slowly varying background movement.
        frequency = rng.uniform(0.4, 1.8)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=6)
        amplitudes = rng.uniform(0.04, 0.18, size=6)
        signals += amplitudes * np.sin(
            2.0 * np.pi * frequency * time[:, None] + phase
        )

    elif class_id == 1:
        # Repetitive oscillation with per-window frequency and phase variation.
        frequency = rng.uniform(5.0, 12.0)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=6)
        amplitudes = rng.uniform(0.15, 0.55, size=6)
        signals += amplitudes * np.sin(
            2.0 * np.pi * frequency * time[:, None] + phase
        )

    else:
        # Abstract, smooth transient anomaly. This is intentionally not
        # modelled on a real kickback event or a machine safety response.
        centre = rng.uniform(0.5, 1.5)
        width = rng.uniform(0.06, 0.18)
        envelope = np.exp(-0.5 * ((time - centre) / width) ** 2)
        direction = rng.normal(0.0, 1.0, size=6)
        direction /= np.linalg.norm(direction) + 1e-12
        magnitude = rng.uniform(0.35, 0.9)
        signals += magnitude * envelope[:, None] * direction[None, :]

    frame = pd.DataFrame(signals, columns=SENSOR_COLUMNS)
    frame.insert(0, "timestamp_s", time)
    frame.insert(0, "sample_index", np.arange(sample_count))
    frame.insert(0, "window_id", window_id)
    frame["label"] = class_id
    frame["class_name"] = CLASSES[class_id]
    return frame


def generate_dataset(
    windows_per_class: int = WINDOWS_PER_CLASS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a reproducible dataset containing all configured classes."""
    if windows_per_class <= 0:
        raise ValueError("windows_per_class must be greater than zero")

    rng = np.random.default_rng(seed)
    windows = []
    window_id = 0

    for class_id in CLASSES:
        for _ in range(windows_per_class):
            windows.append(generate_window(class_id, window_id, rng))
            window_id += 1

    return pd.concat(windows, ignore_index=True)


def main() -> None:
    dataset = generate_dataset()
    output_directory = Path(OUTPUT_DIRECTORY)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / OUTPUT_FILENAME
    dataset.to_csv(output_path, index=False)

    print("KICKGUARD-AI SYNTHETIC SENSOR GENERATOR")
    print("--------------------------------------")
    print(f"Classes: {len(CLASSES)}")
    print(f"Windows: {dataset['window_id'].nunique()}")
    print(f"Samples: {len(dataset):,}")
    print(f"Sampling rate: {SAMPLE_RATE_HZ} Hz")
    print(f"Window duration: {WINDOW_DURATION_SECONDS} s")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
