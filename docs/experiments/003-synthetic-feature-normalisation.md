# Experiment 003 — Synthetic Feature Normalisation Comparison

**Status:** Completed  
**Date:** 2026-12-23  
**Experiment:** `synthetic_feature_normalisation_003`

> **Safety and scope:** This is a synthetic-only software experiment. These results do not measure real sensor robustness, chainsaw behaviour, kickback detection, or safety. The generated values use arbitrary synthetic units and are not calibrated physical measurements. No operational machinery was involved.

## 1. Objective

Compare three preprocessing variants using the same generated training corpus, identical window-level train/test split, and identical independent evaluation scenarios:

1. **Baseline:** original 42 statistical features, with no scaling.
2. **StandardScaler:** feature-wise standardisation, with scaler statistics fitted only on the training split.
3. **Per-window channel standardisation:** independently mean-centre and divide each channel in each window by that window's own standard deviation before feature extraction.

The experiment evaluates whether preprocessing changes sensitivity to the synthetic transformations used in Experiment 002.

## 2. Method

- Training seed: `42`
- Independent evaluation seed: `2027`
- Training windows: 500 per class (1,500 total)
- Holdout: stratified 80/20 split by unique `window_id`; the same IDs were used for all variants
- Holdout size: 300 windows (100 per class)
- Independent evaluation: 300 windows per class (900 total)
- Features: 42 statistical features, comprising mean, standard deviation, minimum, maximum, RMS, range, and mean squared amplitude for each of six synthetic channels
- Class labels: `normal`, `vibration`, and `anomalous`
- Classifier: Random Forest with the experiment script's shared configuration

The independent evaluation scenarios were:

- `independent_clean`
- `gain_1_5`
- `added_noise_0_10`
- `channel_offset_std_0_10`
- `combined_perturbation`

All variants were evaluated against the same generated windows and perturbation scenarios. The original baseline model artifact was not overwritten.

## 3. Results

### 3.1 Accuracy comparison

| Evaluation | Baseline | StandardScaler | Per-window standardisation |
|---|---:|---:|---:|
| Clean holdout (300) | 99.0% | 99.0% | 84.3% |
| Independent clean (900) | 98.7% | 98.7% | 86.7% |
| Gain ×1.5 (900) | 33.7% | 33.7% | 86.7% |
| Added noise 0.10 (900) | 61.1% | 61.1% | 74.6% |
| Channel offset (900) | 66.7% | 66.7% | 86.7% |
| Combined perturbation (900) | 33.3% | 33.3% | 81.3% |

### 3.2 Per-window standardisation: class-level results

The following values are precision / recall / F1.

**Clean holdout**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| normal | 0.779 | 0.740 | 0.759 |
| vibration | 0.990 | 0.990 | 0.990 |
| anomalous | 0.762 | 0.800 | 0.780 |

Confusion matrix (actual rows, predicted columns; order: normal, vibration, anomalous):

```text
[[74,  1, 25],
 [ 1, 99,  0],
 [20,  0, 80]]
```

**Independent clean**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| normal | 0.821 | 0.767 | 0.793 |
| vibration | 1.000 | 1.000 | 1.000 |
| anomalous | 0.781 | 0.833 | 0.806 |

**Gain ×1.5**

Class-level metrics were identical to the independent-clean per-window results: normal recall 0.767, vibration recall 1.000, anomalous recall 0.833. Accuracy was 86.7%.

**Added noise 0.10**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| normal | 0.619 | 0.617 | 0.618 |
| vibration | 1.000 | 0.910 | 0.953 |
| anomalous | 0.649 | 0.710 | 0.678 |

**Channel offset**

Class-level metrics were identical to the independent-clean per-window results. Accuracy was 86.7%.

**Combined perturbation**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| normal | 0.753 | 0.660 | 0.703 |
| vibration | 1.000 | 0.980 | 0.990 |
| anomalous | 0.700 | 0.800 | 0.747 |

Confusion matrix (actual rows, predicted columns; order: normal, vibration, anomalous):

```text
[[198,   0, 102],
 [  5, 294,   1],
 [ 60,   0, 240]]
```

### 3.3 Baseline and StandardScaler

The baseline and StandardScaler variants produced identical reported holdout and distribution-shift metrics in this run. This is consistent with the general property of decision-tree models that monotonic feature scaling often leaves split ordering unchanged. It does not imply that scaling is universally ineffective for other models or datasets.

## 4. Interpretation

1. **StandardScaler did not change the measured results in this run.** The Random Forest produced the same reported scores for the unscaled and feature-standardised variants.
2. **Per-window standardisation improved scores under the tested synthetic shifts.** Relative to baseline, accuracy increased from 33.7% to 86.7% under gain ×1.5, from 61.1% to 74.6% under added noise, from 66.7% to 86.7% under channel offset, and from 33.3% to 81.3% under combined perturbation.
3. **The improvement came with a clean-data trade-off.** Holdout accuracy decreased from 99.0% to 84.3%, and independent-clean accuracy decreased from 98.7% to 86.7%.
4. **Normal and anomalous remained the more difficult classes for the per-window variant.** On the clean holdout their recalls were 74% and 80%. Under combined perturbation they were 66% and 80%.
5. **The transformation removes information as well as variation.** Per-window mean-centering and scaling removes each channel's absolute mean and amplitude scale. That can reduce sensitivity to gain and offset changes, but may also remove class-discriminative amplitude information.

The identical results for independent-clean, gain, and channel-offset scenarios in the per-window variant are consistent with the normalisation removing those particular transformations' effects in this generated dataset. This is an observation about this experiment's implementation and synthetic data, not a claim about real sensors.

## 5. Limitations

- All data are synthetic and generated from deliberately abstract class patterns.
- Perturbation magnitudes are arbitrary synthetic units, not calibrated sensor specifications.
- The evaluation covers only the specific transformations and random seeds used here.
- The experiment does not establish performance on physical sensors, tools, chainsaws, or real kickback events.
- Accuracy alone is insufficient to assess a safety-critical classifier; class-wise errors and independent validation would be essential even in a research setting.
- Neither preprocessing variant is selected or recommended for operational use by this experiment.

## 6. Conclusion

Within this synthetic experiment, per-window channel standardisation substantially improved tolerance to the selected gain, offset, and combined perturbations, while reducing clean-data accuracy. StandardScaler produced no measurable change relative to the baseline Random Forest.

The result supports further controlled investigation of what information is removed by per-window normalisation and how preprocessing choices affect the synthetic class boundaries. It does **not** establish real-world robustness or safety performance.

**Next research question:** Can the observed trade-off be characterised across multiple independent random seeds and a wider range of synthetic class overlap, without treating any result as evidence of real-world chainsaw detection?
