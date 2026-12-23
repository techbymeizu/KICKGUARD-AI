# Experiment 002 — Synthetic Distribution-Shift Testing

**Status:** Completed  
**Experiment ID:** `synthetic_distribution_shift_002`  
**Model:** Existing Random Forest baseline (`random_forest.joblib`)  
**Generation seed:** 2027  
**Windows:** 300 per class; 900 total per scenario

> **Safety and interpretation warning:** This is a synthetic-only software stress test. These results do not measure real sensor robustness, chainsaw behaviour, kickback detection, or safety. All signal values and perturbations use arbitrary synthetic channel units, not calibrated physical units. No operational machinery or safety systems are involved.

## 1. Research question

How does the existing baseline model perform on independently generated synthetic data when the input distribution is changed using controlled transformations?

The baseline model was evaluated without retraining or modification. An independently generated dataset was used for all scenarios, with the same underlying windows transformed for the perturbation comparisons.

## 2. Results

| Scenario | Accuracy | Correct / total |
|---|---:|---:|
| Independent clean | 98.67% | 888 / 900 |
| Gain × 1.5 | 33.67% | 303 / 900 |
| Added noise (sigma 0.10) | 61.11% | 550 / 900 |
| Channel offset (offset standard deviation 0.10) | 66.67% | 600 / 900 |
| Combined perturbation | 33.33% | 300 / 900 |

The clean scenario confirms that the baseline performs well on an independent sample from the original synthetic distribution. Performance falls substantially under each tested distribution shift.

## 3. Per-class results

Each scenario contains 300 windows per class. Confusion matrices use rows for actual classes and columns for predicted classes, in this order: normal, vibration, anomalous.

### 3.1 Independent clean

Confusion matrix:

| Actual \\ Predicted | Normal | Vibration | Anomalous |
|---|---:|---:|---:|
| Normal | 289 | 0 | 11 |
| Vibration | 0 | 300 | 0 |
| Anomalous | 1 | 0 | 299 |

The model correctly classified all vibration windows. Errors were limited to 11 normal windows predicted as anomalous and one anomalous window predicted as normal.

### 3.2 Gain × 1.5

| Actual \\ Predicted | Normal | Vibration | Anomalous |
|---|---:|---:|---:|
| Normal | 0 | 300 | 0 |
| Vibration | 0 | 300 | 0 |
| Anomalous | 0 | 297 | 3 |

The model predicted vibration for 897 of 900 windows. Normal recall fell to zero, while anomalous recall was 1%.

### 3.3 Added noise (sigma 0.10)

| Actual \\ Predicted | Normal | Vibration | Anomalous |
|---|---:|---:|---:|
| Normal | 137 | 161 | 2 |
| Vibration | 0 | 300 | 0 |
| Anomalous | 96 | 91 | 113 |

Vibration remained perfectly classified. Normal and anomalous recall fell to 45.67% and 37.67%, respectively. This suggests that this particular noise transformation makes those two synthetic classes harder for the current model to distinguish.

### 3.4 Channel offset

| Actual \\ Predicted | Normal | Vibration | Anomalous |
|---|---:|---:|---:|
| Normal | 0 | 0 | 300 |
| Vibration | 0 | 300 | 0 |
| Anomalous | 0 | 0 | 300 |

Every normal window was predicted as anomalous. Vibration and anomalous windows were classified correctly in this generated offset scenario.

### 3.5 Combined perturbation

| Actual \\ Predicted | Normal | Vibration | Anomalous |
|---|---:|---:|---:|
| Normal | 0 | 300 | 0 |
| Vibration | 0 | 300 | 0 |
| Anomalous | 0 | 300 | 0 |

The model predicted vibration for every window. Accuracy was 33.33%, equal to the majority-free chance level for three equally represented classes.

## 4. Interpretation

The strongest finding is that the baseline is highly dependent on the original synthetic feature distribution.

- **Amplitude sensitivity:** Multiplying all channels by 1.5 caused the model to classify almost everything as vibration.
- **Noise sensitivity:** Added noise substantially reduced the ability to distinguish normal from anomalous synthetic windows.
- **Offset sensitivity:** The selected channel-offset draw caused all normal windows to be predicted as anomalous.
- **Combined shift:** The model collapsed to a single predicted class.

The repeated prediction of vibration under gain and combined perturbation indicates a prediction-collapse failure mode for these particular synthetic transformations.

These results do not establish that the same effects occur with physical sensors. They also do not identify real sensor faults or real machinery signatures.

## 5. Limitations

1. The generator produces abstract synthetic patterns, not measured physical signals.
2. Perturbation magnitudes are arbitrary and are not sensor calibration specifications.
3. Results cover one independent generation seed and one draw of the random channel offsets.
4. The transformations are controlled software experiments and may not represent real measurement variation.
5. The model was not retrained, and no model-selection conclusions should be drawn from this single stress test.
6. Accuracy and class metrics describe only these generated datasets.

## 6. Conclusion

**Experiment 002 execution: PASS. Baseline robustness under the tested synthetic distribution shifts: WEAK.**

The experiment successfully demonstrates that the current Random Forest baseline performs well on independent clean synthetic data but is fragile under the selected gain, noise, offset, and combined transformations.

This is a useful software-research result: the clean baseline score alone is not sufficient to describe model behaviour. Future experiments should isolate individual transformations more systematically, repeat random offset/noise draws across multiple seeds, and investigate whether feature preprocessing changes the synthetic results. Any such work remains offline and synthetic-only.

No real-world chainsaw testing, kickback simulation, operational integration, or safety validation is implied or authorised by these findings.
