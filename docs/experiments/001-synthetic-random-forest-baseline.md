# Experiment 001 — Synthetic Random Forest Baseline

**Date:** 2026-12-23  
**Status:** Completed  
**Dataset:** 1,500 synthetic six-axis IMU windows  
**Classes:** normal, vibration, anomalous  
**Window duration:** 2 seconds  
**Sampling rate:** 100 Hz  
**Features:** 42 statistical features (7 per sensor channel)

## Objective

Establish a reproducible first machine-learning baseline using the synthetic feature dataset. This experiment evaluates software pipeline behaviour only; it does not measure real-world chainsaw or kickback performance.

## Method

- Random Forest with 300 trees.
- Random state: 42.
- Stratified window-level train/test split.
- Training windows: 1,200.
- Holdout windows: 300.
- No samples from a single window are split across training and test sets because each feature row represents one complete window.

## Results

**Holdout accuracy: 0.990 (99.0%)**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9899 | 0.9800 | 0.9849 | 100 |
| Vibration | 1.0000 | 1.0000 | 1.0000 | 100 |
| Anomalous | 0.9802 | 0.9900 | 0.9851 | 100 |
| Macro average | 0.9900 | 0.9900 | 0.9900 | 300 |

### Confusion matrix

Rows are actual classes; columns are predicted classes, ordered normal, vibration, anomalous.

| Actual / Predicted | Normal | Vibration | Anomalous |
|---|---:|---:|---:|
| Normal | 98 | 0 | 2 |
| Vibration | 0 | 100 | 0 |
| Anomalous | 1 | 0 | 99 |

### Highest-ranked feature importances

| Feature | Importance |
|---|---:|
| accel_x_std | 0.0675 |
| gyro_x_std | 0.0574 |
| gyro_z_std | 0.0570 |
| gyro_y_std | 0.0512 |
| accel_y_std | 0.0493 |
| accel_z_std | 0.0480 |
| gyro_x_mean | 0.0437 |
| accel_y_mean | 0.0377 |
| accel_x_energy | 0.0331 |
| accel_x_rms | 0.0328 |

## Interpretation and limitations

The six highest-ranked features are standard deviations. This suggests that signal variability is useful for separating the current synthetic classes. It does not establish a physical relationship or identify a real kickback signature.

The generator currently defines clearly different abstract signal families: low-amplitude slow movement, higher-amplitude repetitive oscillation, and a smooth transient anomaly. The model may therefore be learning the generator's chosen amplitude and variability ranges. The perfect vibration score may reflect this synthetic separability rather than robust generalisation.

Random Forest impurity-based feature importance is not causal. Correlated features (for example standard deviation, RMS, and energy) can share or redistribute importance, so rankings should not be interpreted independently.

## Next experiment

**Experiment 002 — Synthetic distribution-shift and overlap study**

Investigate how the model behaves when the synthetic generator's parameter ranges are changed and class distributions overlap. Keep this as an explicitly synthetic software robustness experiment. Use independently generated evaluation data, document the changed parameters and random seeds, and compare per-class precision, recall, F1-score, and confusion matrices.

Do not describe any result as real-world chainsaw or kickback detection performance. Do not connect the model to operational machinery or safety controls.

## Safety statement

KICKGUARD-AI remains an experimental research project. These results do not validate a safety detector, establish braking effectiveness, or justify modifying or replacing manufacturer safety mechanisms.
