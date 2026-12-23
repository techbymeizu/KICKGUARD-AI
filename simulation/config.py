"""Configuration for KICKGUARD-AI synthetic IMU experiments."""

RANDOM_SEED = 42
SAMPLE_RATE_HZ = 100
WINDOW_DURATION_SECONDS = 2
WINDOWS_PER_CLASS = 500

CLASSES = {
    0: "normal",
    1: "vibration",
    2: "anomalous",
}

OUTPUT_DIRECTORY = "datasets/synthetic"
OUTPUT_FILENAME = "imu_dataset.csv"
