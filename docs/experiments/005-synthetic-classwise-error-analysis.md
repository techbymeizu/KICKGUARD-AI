# Experiment 005 — Class-wise Error Analysis

**Status:** Completed  
**Source:** Experiment 004 output, `class_overlap_metrics.json`  
**Scope:** Offline synthetic software research only.

## Objective

Examine how each of the three synthetic classes is classified as the controlled overlap level increases. This post-processing experiment reuses Experiment 004 confusion matrices; it does not retrain models or regenerate data.

## Method

- Five seeds and five overlap levels (0%, 25%, 50%, 75%, 90%).
- Compare baseline features with per-window channel standardisation.
- Aggregate independent evaluation confusion matrices across the five seeds.
- Calculate one-vs-rest class precision, recall, F1, false-positive rate and false-negative rate, alongside pooled confusion matrices and common misclassifications.

The console summary below reports pooled independent recall. The full local output contains the detailed metrics:
`machine-learning/models/classwise_error_metrics.json`.

## Results — pooled independent recall

| Overlap | Variant | Normal | Vibration | Anomalous |
|---:|---|---:|---:|---:|
| 0% | Baseline | 97.3% | 100.0% | 98.7% |
| 0% | Per-window standardisation | 81.1% | 99.8% | 82.2% |
| 25% | Baseline | 96.1% | 100.0% | 98.5% |
| 25% | Per-window standardisation | 77.4% | 99.7% | 80.2% |
| 50% | Baseline | 93.2% | 100.0% | 97.2% |
| 50% | Per-window standardisation | 62.1% | 97.6% | 66.4% |
| 75% | Baseline | 77.7% | 99.7% | 80.0% |
| 75% | Per-window standardisation | 37.8% | 66.4% | 39.3% |
| 90% | Baseline | 43.4% | 74.8% | 42.1% |
| 90% | Per-window standardisation | 34.5% | 33.4% | 31.3% |

## Interpretation

1. The baseline's vibration recall remained at or above 99.7% through 75% overlap, while normal and anomalous recall declined more noticeably.
2. At 90% overlap, baseline recall was 43.4% for normal, 74.8% for vibration, and 42.1% for anomalous.
3. Per-window standardisation had lower recall than baseline for all three classes at every tested overlap level.
4. At 90% overlap, per-window recall was close to the nominal 33.3% chance level for three balanced classes.
5. The similar decline in normal and anomalous recall suggests these two generated patterns become particularly difficult to distinguish under this overlap construction.

Recall is only one part of classifier performance. The generated JSON also contains precision, F1, false-positive and false-negative rates, and confusion matrices. Those should be inspected before making claims about the types of errors. The console summary alone does not establish which individual class pairs account for the errors.

## Limitations and safety

- All observations are from the abstract synthetic generator and its deliberately controlled Gaussian overlap operation.
- Channel values are arbitrary synthetic units, not calibrated physical measurements.
- The class labels do not represent validated chainsaw operating states or measured kickback signatures.
- Pooled recall is not a real-world detection rate. False-positive and false-negative rates here are synthetic one-vs-rest statistics only.
- These results do not demonstrate real sensor robustness, chainsaw behaviour, kickback detection, or safety effectiveness.
- No real chainsaw testing or operational integration was performed. Manufacturer safety mechanisms must remain independent and unmodified.

## Conclusion

Experiment 005 identifies a clear class-wise imbalance in the current synthetic task: the baseline recognises the generated vibration class more consistently than the normal and anomalous classes as overlap increases. Per-window standardisation performs worse across all three classes in this experiment.

The next step should investigate the detailed pooled confusion matrices and precision/F1 results, then consider whether the synthetic generator itself needs more varied and less trivially separable class patterns. Any conclusions remain limited to synthetic software research.
