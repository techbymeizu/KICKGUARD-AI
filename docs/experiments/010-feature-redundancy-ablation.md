# Experiment 010 — Feature Redundancy and Ablation Analysis

## Summary

Experiment 010 measured the effect of removing predefined feature groups and retraining the Random Forest model from scratch. It extends the individual feature investigation in Experiment 008 and correlated group permutation in Experiment 009.

The run used:

- 5 seeds
- 3 training-diversity levels
- 4 evaluation-variation levels
- 42 features in the full model
- 7 leave-one-group-out ablations
- 8 model variants including the full baseline
- 120 trained models
- 480 independent evaluation runs

The model configuration and generated datasets were held consistent between variants for each seed and diversity condition. The full 42-feature model was the paired reference.

## Aggregate results

The full model achieved mean macro-F1 of **0.8270** across the experiment's evaluation conditions.

Mean macro-F1 change relative to the full model:

| Model variant | Features retained | Mean macro-F1 change |
|---|---:|---:|
| Full 42-feature model | 42 | Reference: 0.8270 |
| Without accel_x magnitude bundle | 36 | -0.0036 |
| Without accel_y magnitude bundle | 36 | -0.0086 |
| Without accel_z magnitude bundle | 36 | -0.0013 |
| Without gyro_x magnitude bundle | 36 | -0.0173 |
| Without gyro_y magnitude bundle | 36 | -0.0061 |
| Without gyro_z magnitude bundle | 36 | -0.0110 |
| Without gyro_z_energy_range_rms | 39 | -0.0008 |

All seven ablations had a negative mean macro-F1 change, meaning that each reduced-feature model performed slightly worse on average than the full model in this experiment.

## Interpretation

### Gyro X bundle

Removing the six gyro X bundle features produced the largest mean reduction (-0.0173). This is consistent with Experiment 008's finding that gyro_x_std had the highest mean impurity importance across training-diversity levels. The agreement is interesting, but does not establish physical relevance: both experiments use the same abstract synthetic generator and Random Forest family.

### Gyro Z bundle and focused trio

Removing the full gyro Z bundle produced a mean reduction of -0.0110. By contrast, removing only gyro_z_energy, gyro_z_range, and gyro_z_rms produced a much smaller reduction of -0.0008.

This suggests that the model can largely compensate for the focused trio using other available features in this synthetic setup. It is also a useful reminder that permutation importance and retraining-based ablation measure different things: a feature group can be highly disruptive when shuffled, yet have a small effect when the model is retrained without it.

The focused trio is a subset of the full gyro Z bundle, so these two ablations overlap and must not be added together.

### Acceleration bundles

Removing accel_z features had the smallest observed mean effect (-0.0013), while removing accel_y features had a larger effect (-0.0086). These are aggregate results only. They do not show whether an effect is consistent across individual seeds, training-diversity levels, evaluation-variation levels, or classes.

## Limitations and next analysis

The console summary provides aggregate mean macro-F1 changes but not the full condition-by-condition results, per-seed paired differences, or class-wise recall changes. Therefore, the ranking should be treated as an initial summary rather than evidence that one group is universally more important.

The next analysis should inspect the saved `feature_ablation_metrics.json` output for:

1. Per-seed paired macro-F1 and accuracy differences.
2. Changes in normal, vibration, and anomalous recall.
3. Whether ablation effects change with training diversity and evaluation variation.
4. Confusion matrices for the full model and each reduced model.
5. Seed variability and the consistency of the observed ranking.

A small performance reduction after retraining does not prove that the removed features are intrinsically redundant. Remaining features may compensate, and results depend on the generator, feature definitions, model family, training procedure, seeds, and evaluation conditions.

## Conclusion

Experiment 010 adds a useful retraining-based complement to the permutation analyses in Experiments 008 and 009. The largest aggregate reduction occurred after removing the gyro X bundle (-0.0173), while removing the focused gyro Z trio had a very small mean effect (-0.0008). All ablations reduced average macro-F1 slightly.

These findings describe only the current synthetic software experiment. They do not establish physical feature relevance, real sensor robustness, chainsaw behaviour, kickback detection, or safety performance.
