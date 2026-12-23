# Synthetic IMU generator

This module creates an abstract, reproducible six-channel dataset for offline
software experiments. It is not based on measured chainsaw data and must not be
interpreted as a kickback detector or a safety validation dataset.

## Setup

From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Generate the dataset

```bash
python simulation/sensor_generator.py
```

The generator writes:

`datasets/synthetic/imu_dataset.csv`

Default output contains 500 windows per class, with 200 samples per window
(100 Hz over 2 seconds). The CSV stores six abstract sensor channels, sample
indices, timestamps, numeric labels, and class names.

## Reproducibility

The default random seed is configured in `config.py`. Change it only when
intentionally generating a different synthetic dataset.

## Limitations

- Channel values are arbitrary synthetic amplitudes, not calibrated physical units.
- Classes are abstract patterns, not real chainsaw operating states.
- Strong results on this dataset say nothing about real-world safety performance.
- Keep all work offline and independent of real chainsaw operation and safety systems.
