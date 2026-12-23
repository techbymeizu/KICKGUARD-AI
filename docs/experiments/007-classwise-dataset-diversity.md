# Experiment 007 — Class-wise Dataset-Diversity Analysis

## Objective

Analyse the per-class behaviour behind Experiment 006's aggregate accuracy
results. This experiment reads the completed Experiment 006 output and
aggregates independent-evaluation confusion matrices across five seeds. It
does not retrain models or regenerate data.

All results are limited to the configured abstract synthetic generator and
variation mechanism. They are not measurements of real sensors, chainsaw
behaviour, kickback detection, or safety.

## Configuration

- Training diversity: 0%, 15%, 30%.
- Evaluation variation: 0%, 15%, 30%, 45%.
- Seeds: 11, 42, 73, 104, 2027.
- Classes: normal, vibration, anomalous.
- Five independent evaluation runs pooled for each configuration.
- Metrics: pooled class recall, pooled accuracy, and pooled macro F1.

## Results

Pooled independent class recall:

| Train diversity | Eval variation | Normal | Vibration | Anomalous | Accuracy | Macro F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0% | 97.0% | 100.0% | 99.1% | 0.987 | 0.987 |
| 0% | 15% | 66.9% | 100.0% | 98.0% | 0.883 | 0.880 |
| 0% | 30% | 11.1% | 98.7% | 98.8% | 0.695 | 0.624 |
| 0% | 45% | 1.2% | 96.2% | 98.2% | 0.652 | 0.547 |
| 15% | 0% | 97.0% | 100.0% | 96.7% | 0.979 | 0.979 |
| 15% | 15% | 91.2% | 100.0% | 95.2% | 0.955 | 0.955 |
| 15% | 30% | 47.9% | 99.8% | 93.7% | 0.805 | 0.793 |
| 15% | 45% | 13.8% | 99.0% | 94.2% | 0.690 | 0.627 |
| 30% | 0% | 97.1% | 99.9% | 89.1% | 0.954 | 0.954 |
| 30% | 15% | 94.6% | 99.9% | 86.5% | 0.937 | 0.937 |
| 30% | 30% | 81.7% | 99.9% | 83.8% | 0.885 | 0.885 |
| 30% | 45% | 48.2% | 99.3% | 82.7% | 0.767 | 0.759 |

## Interpretation

### 1. The classes respond differently

The vibration class retains very high recall across all tested configurations
(96.2% to 100.0%). This indicates that the current synthetic vibration class
remains comparatively easy for these models to identify under the chosen
variation mechanism. It does not imply real-world vibration recognition.

The normal class is highly sensitive to evaluation variation when the model
is trained with no added diversity: recall falls from 97.0% at 0% evaluation
variation to 1.2% at 45%.

Adding training diversity improves normal-class recall at higher evaluation
variation. At 45%, recall is 13.8% with 15% training diversity and 48.2% with
30% training diversity.

The anomalous class shows the opposite trade-off as training diversity
increases. At 0% evaluation variation, recall declines from 99.1% with no
training diversity to 89.1% with 30% diversity. At 45% evaluation variation,
it declines from 98.2% to 82.7%.

### 2. Aggregate accuracy hides the class trade-off

At 45% evaluation variation, the 30% training-diversity model has the best
overall accuracy (0.767) and macro F1 (0.759) among the three training
settings. However, its normal recall is 48.2% and anomalous recall is 82.7%.
The higher aggregate score should not be read as uniform improvement.

### 3. No single setting dominates every class and condition

The 0% training-diversity model performs best on anomalous recall across all
four evaluation levels, while 30% training diversity substantially improves
normal recall at the more varied evaluation levels. The 15% setting is
intermediate for several measures, but is not the top performer in every
condition.

These are descriptive comparisons of the supplied synthetic results. They
do not establish an optimal setting for physical sensors or operational use.

## Limitations

- All data and variation are synthetic and use arbitrary units.
- The evaluation uses the same family of transformations as the training
  diversity mechanism.
- Results pool five seeds; the table does not show seed-to-seed standard
  deviations or per-class precision.
- Recall alone does not describe false-positive counts. Confusion matrices
  and precision are needed to understand those errors.
- No real sensor recordings, chainsaw operation, kickback events, or safety
  performance were evaluated.

## Conclusion

Experiment 007 reveals a class-specific trade-off hidden by Experiment 006's
overall accuracy: broader training variation greatly improves normal-class
recall under stronger synthetic variation, while anomalous-class recall
declines as training diversity increases. Vibration recall remains high in
this particular synthetic setup.

The result supports further analysis of the confusion matrices and
precision/recall balance. It does not support selecting a model for real
chainsaw use or making any safety claim.
