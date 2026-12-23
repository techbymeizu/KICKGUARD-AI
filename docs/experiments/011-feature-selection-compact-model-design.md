# Experiment 011 — Feature selection and compact model design

## Objective

Experiment 011 investigates whether a smaller feature subset can retain the predictive performance of the full 42-feature Random Forest in the project's abstract synthetic dataset. It also records serialized model size and local prediction latency as software-level measurements.

This experiment is synthetic-only. It does not evaluate real sensors, chainsaw behaviour, kickback, embedded-device execution, or safety performance.

## Method

For each of five seeds and each of three training-diversity levels, a 300-tree Random Forest is fitted using the training data only. Its impurity-importance ranking selects the top 6, 12, 18, 24, 30, 36, or 42 features. A fresh Random Forest is then trained for each selected feature count.

The independent evaluation datasets are not used to select features. Four evaluation-variation levels are tested for every seed/training condition.

The design therefore includes five seeds, three training-diversity levels, four evaluation-variation levels, seven candidate feature counts, 15 feature-ranking models, 105 candidate models (120 Random Forest fits total), and 420 independent evaluation runs.

Model size is the uncompressed in-memory joblib serialization size. Prediction latency is measured on the host computer using full-batch predictions and reported per window. It is not an embedded-device or real-time benchmark.

## Recorded overall results

| Feature count | Mean macro-F1 | Mean model size | Mean prediction latency |
|---:|---:|---:|---:|
| 6 | 0.7639 | 11,749.9 KiB | 0.065153 ms/window |
| 12 | 0.7860 | 9,300.7 KiB | 0.063695 ms/window |
| 18 | 0.8065 | 8,188.4 KiB | 0.065313 ms/window |
| 24 | 0.8170 | 8,004.5 KiB | 0.065826 ms/window |
| 30 | 0.8254 | 7,579.7 KiB | 0.064751 ms/window |
| 36 | 0.8274 | 7,366.6 KiB | 0.062965 ms/window |
| 42 | 0.8269 | 7,498.9 KiB | 0.065857 ms/window |

## Interpretation

- Mean macro-F1 rises as the selected feature count increases from 6 to 36.
- The 36-feature variant has the highest reported overall mean macro-F1 (0.8274), narrowly above the 42-feature variant (0.8269).
- The 36-feature model's reported mean serialized size is approximately 132.3 KiB smaller than the 42-feature model.
- The 30-feature variant is close to the top result at 0.8254, although it has a lower mean macro-F1 than the 36-feature variant.
- The 6-feature model has the lowest mean macro-F1 and the largest reported serialized size in this run. Model size is not determined by feature count alone because the trained forest structure also affects serialization size.
- Mean prediction latency is very similar across variants on the tested host. These small differences should not be treated as evidence of a meaningful speed advantage without repeated hardware-controlled benchmarking.

The 0.0005 macro-F1 difference between the 36- and 42-feature variants is very small. The aggregate console output alone does not establish that the 36-feature variant is statistically or consistently superior. Per-seed paired differences, condition-level results, and class-wise metrics should be inspected before choosing a compact configuration.

## Limitations

The feature rankings and results depend on the abstract synthetic generator, its variation procedure, the selected Random Forest configuration, and the chosen seeds. Impurity-based feature ranking can be affected by correlated predictors. A high aggregate macro-F1 can also conceal weaker performance for a particular class or evaluation condition.

The reported latency is a local host-computer software measurement. It does not establish performance on an ESP32 or any other embedded target, and it is not a real-time guarantee. The serialized size is a joblib artifact measurement, not a complete embedded memory footprint.

No result in this experiment establishes physical feature relevance, real sensor robustness, chainsaw behaviour, kickback detection capability, or safety effectiveness.

## Output

The run writes detailed metrics, selected feature lists, class recalls, confusion matrices, and per-condition summaries to `machine-learning/models/feature_selection_metrics.json`.

The detailed JSON should be used for follow-up class-wise and paired-seed analysis; the console summary above is not sufficient to make a deployment or safety decision.
