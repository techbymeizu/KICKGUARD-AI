# Experiment 013 — Cross-Seed Feature-Selection Stability

## Objective

Measure how consistently Experiment 011 selects the same features across
five random seeds and three synthetic training-diversity levels. This is a
post-processing analysis of the feature lists already produced by Experiment
011; it does not retrain models or use independent evaluation results to
select features.

## Design

- Source: `machine-learning/models/feature_selection_metrics.json` from Experiment 011.
- Random seeds: 11, 42, 73, 104, 2027.
- Training-diversity levels: 0%, 15%, 30%.
- Evaluation-variation levels validated: 0%, 15%, 30%, 45%.
- Candidate feature-set sizes: 6, 12, 18, 24, 30, 36, 42.
- Unique selectors per feature size: 15 (five seeds × three training-diversity levels).
- Evaluation records validated: 60.

Each seed/training-diversity selector contributes once to the selection
frequency and set-stability calculations. Its four evaluation-variation
records are checked for consistency, but are not counted as four separate
selectors.

Pairwise Jaccard similarity is calculated between selected feature sets:

\[
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

A value of 1.0 means the two feature sets are identical; 0.0 means they have
no features in common.

## Results

### Feature-set similarity

| Selected features | Mean Jaccard | Minimum | Maximum |
|---:|---:|---:|---:|
| 6 | 0.5937 | 0.3333 | 1.0000 |
| 12 | 0.5091 | 0.2632 | 0.8462 |
| 18 | 0.6002 | 0.3846 | 0.8947 |
| 24 | 0.7209 | 0.5000 | 0.9200 |
| 30 | 0.8393 | 0.7143 | 1.0000 |
| 36 | 0.9225 | 0.8000 | 1.0000 |
| 42 | 1.0000 | 1.0000 | 1.0000 |

### Most frequently selected features

| Feature-set size | Features selected most frequently |
|---:|---|
| 6 | accel_y_std (15/15), gyro_x_std (15/15), gyro_y_std (15/15), gyro_z_std (14/15), accel_x_std (9/15) |
| 12 | accel_y_std (15/15), gyro_x_std (15/15), gyro_y_std (15/15), gyro_z_std (15/15), accel_x_std (13/15) |
| 18 | accel_x_std, accel_y_std, gyro_x_std, gyro_y_std, gyro_z_std (all 15/15) |
| 24 | accel_x_std, accel_y_energy, accel_y_std, accel_z_std, gyro_x_energy (all 15/15) |
| 30 | accel_x_energy, accel_x_rms, accel_x_std, accel_y_energy, accel_y_rms (all 15/15) |
| 36 | accel_x_energy, accel_x_mean, accel_x_rms, accel_x_std, accel_y_energy (all 15/15) |
| 42 | All 42 available features are selected by definition. |

## Interpretation

1. **The smallest feature sets are comparatively unstable.** The top-6
   selection has mean pairwise Jaccard similarity of 0.5937, while top-12 is
   lower at 0.5091. Different selector conditions often choose noticeably
   different compact subsets.
2. **Stability rises as more features are retained.** Mean Jaccard similarity
   reaches 0.8393 for top-30 and 0.9225 for top-36. The top-36 sets share a
   substantial common core across these 15 synthetic selector conditions.
3. **Several standard-deviation features form a recurring core.** In
   particular, accel_y_std, gyro_x_std and gyro_y_std occur in all 15 top-6
   selections. These are stable choices for this generator and this
   Random-Forest impurity-ranking procedure, not proven physical indicators.
4. **The top-42 result is a reference point, not evidence of selection
   stability.** Every selector contains all 42 features, so its Jaccard score
   is necessarily 1.0.
5. **This complements Experiment 012.** Experiment 012 found no meaningful
   predictive winner between the top-36 and top-42 models. Experiment 013
   adds that the top-36 selected set is relatively consistent across the
   tested selector conditions. Neither result establishes real-world
   generalisation or a reason to replace the full feature set in a safety
   application.

## Limitations

- All results come from the project's abstract synthetic data generator.
- The 15 selector conditions are combinations of five seeds and three
  training-diversity levels; they are not 15 independent real-world datasets.
- Feature rankings use Random-Forest impurity importance and may be affected
  by correlated or redundant features.
- Selection frequency and Jaccard similarity measure ranking consistency,
  not causal relevance, sensor observability, physical significance, or
  predictive safety performance.
- No physical sensors, machinery, chainsaws, kickback events, injury outcomes,
  brake systems, or power controls were tested.

## Conclusion

Within this synthetic experiment, compact selections become substantially
more consistent as the retained feature count increases. The top-36 set has
high overlap across the 15 selector conditions (mean Jaccard 0.9225), while
very small subsets are less consistent. Keep the 42-feature model as the
reference and treat top-36 as a compact research candidate only. Further
evaluation should inspect condition-level predictive metrics before drawing
any model-selection conclusion.

> **Safety and scope:** Synthetic-only software research. These results are
> not evidence of real chainsaw behaviour, kickback detection, injury
> prevention, or safety-system effectiveness. Any future work must remain
> offline and simulated; manufacturer safety mechanisms must remain
> independent and unmodified.
