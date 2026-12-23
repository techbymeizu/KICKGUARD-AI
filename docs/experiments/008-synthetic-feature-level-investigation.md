# Experiment 008 — Feature-level investigation

## Objective

Investigate which of the 42 statistical features are used by the Random Forest
models across the synthetic training-diversity experiment, and whether their
importance changes across independent synthetic evaluation variation levels.

This is an offline analysis of abstract generated signals. It does not evaluate
real sensors, machinery, chainsaw behaviour, kickback detection, or safety.

## Design

- Source experiment: Experiment 006.
- Training diversity: 0%, 15%, 30%.
- Evaluation variation: 0%, 15%, 30%, 45%.
- Random seeds: 11, 42, 73, 104, 2027.
- Classes: normal, vibration, anomalous.
- Features: 42 statistical summaries from six abstract channels.
- Models: Random Forest with 300 estimators and balanced class weights.
- Models trained: 15.
- Independent evaluation runs: 60.
- Permutation repeats: 1.

The script recreates the deterministic Experiment 006 generator, variation,
and model setup after checking that the source metrics file contains the
complete seed/level grid.

## Results

### Top mean impurity-importance features

| Training diversity | Top feature | Mean importance |
|---:|---|---:|
| 0% | gyro_x_std | 0.0673 |
| 15% | gyro_x_std | 0.0699 |
| 30% | gyro_x_std | 0.0706 |

The top five features at each level were:

**0% training diversity**
1. gyro_x_std — 0.0673
2. accel_y_std — 0.0590
3. gyro_y_std — 0.0585
4. gyro_z_std — 0.0506
5. accel_x_std — 0.0504

**15% training diversity**
1. gyro_x_std — 0.0699
2. gyro_z_std — 0.0562
3. gyro_y_std — 0.0560
4. accel_y_std — 0.0520
5. accel_x_std — 0.0471

**30% training diversity**
1. gyro_x_std — 0.0706
2. gyro_y_std — 0.0587
3. accel_y_std — 0.0585
4. gyro_z_std — 0.0561
5. accel_x_std — 0.0389

Standard-deviation features appear prominently in the impurity rankings.
This describes how these fitted forests partition this synthetic dataset;
it does not establish that variability is a physically meaningful indicator.

### Top permutation-importance features

The table shows the feature with the largest mean macro-F1 decrease after
shuffling one feature, for each training/evaluation condition.

| Train diversity | Eval variation | Top feature | Mean macro-F1 decrease |
|---:|---:|---|---:|
| 0% | 0% | gyro_z_mean | +0.0090 |
| 0% | 15% | gyro_x_max | +0.0185 |
| 0% | 30% | accel_x_rms | +0.0125 |
| 0% | 45% | gyro_z_std | +0.0062 |
| 15% | 0% | gyro_x_max | +0.0117 |
| 15% | 15% | gyro_x_max | +0.0243 |
| 15% | 30% | gyro_x_max | +0.0333 |
| 15% | 45% | gyro_x_max | +0.0172 |
| 30% | 0% | gyro_x_max | +0.0542 |
| 30% | 15% | gyro_x_max | +0.0360 |
| 30% | 30% | gyro_x_max | +0.0381 |
| 30% | 45% | gyro_x_max | +0.0266 |

At 30% training diversity, gyro_x_max ranks first in all four evaluation
conditions. Its largest observed mean macro-F1 decrease is 0.0542 at 0%
evaluation variation.

The leading permutation feature is not always the leading impurity feature.
This is plausible because feature correlations and interactions can affect
the two importance methods differently.

## Interpretation

1. **Impurity ranking is relatively consistent.** gyro_x_std is the leading
   impurity feature at all three training-diversity levels.
2. **Permutation ranking depends on the evaluation condition.** At 0%
   training diversity, the leading feature changes across all four evaluation
   conditions.
3. **gyro_x_max stands out in the more diverse models.** It leads the
   permutation ranking for all four evaluation conditions at 15% and 30%
   training diversity.
4. **The two importance methods answer different questions.** Impurity
   importance measures split contribution inside the forest; permutation
   importance measures performance dependence when one feature is shuffled.
5. **The results are preliminary.** Only one permutation repeat was used.
   More repeats are needed to assess ranking stability.

## Limitations

- All signals and values are abstract synthetic data in arbitrary units.
- Feature names such as gyro_x describe generator channel labels, not
  validated physical measurements.
- Feature importance is not causal evidence or physical relevance.
- Correlated features can share or mask importance.
- Permutation scores can be negative and depend on the evaluation distribution.
- One permutation repeat provides limited information about variability.
- No real sensor, machinery, chainsaw, kickback, or safety performance was
  tested or established.

## Output

The full machine-readable output is generated locally at:

`machine-learning/models/feature_investigation_metrics.json`

Re-run from the repository root:

```bash
python machine-learning/feature_investigation.py
```

For a more stable permutation estimate, increase the number of repeats:

```bash
python machine-learning/feature_investigation.py --repeats 3
```

This remains synthetic-only software research and is not a safety system or
evidence of real-world detection capability.
