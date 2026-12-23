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
- Permutation repeats in the latest run: 5.

The script recreates the deterministic Experiment 006 generator, variation,
and model setup after checking that the source metrics file contains the
complete seed/level grid. The optimisation caches deterministic evaluation
features and reuses them across the training-diversity models; it does not
change the experiment design.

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

### Top permutation-importance features — five repeats

The table shows the three largest mean macro-F1 decreases after shuffling
one feature at a time. Values are averaged over five permutation repeats
and the five evaluation seeds.

| Train diversity | Eval variation | Top feature | Macro-F1 decrease | Second | Decrease | Third | Decrease |
|---:|---:|---|---:|---|---:|---|---:|
| 0% | 0% | gyro_z_energy | +0.7514 | gyro_z_range | +0.7308 | gyro_z_rms | +0.7233 |
| 0% | 15% | gyro_z_energy | +0.6677 | gyro_z_range | +0.6541 | gyro_z_rms | +0.6468 |
| 0% | 30% | gyro_z_energy | +0.4219 | gyro_z_range | +0.4097 | gyro_z_rms | +0.4069 |
| 0% | 45% | gyro_z_energy | +0.3245 | gyro_z_range | +0.3118 | gyro_z_rms | +0.3060 |
| 15% | 0% | gyro_z_energy | +0.7509 | gyro_z_range | +0.7278 | gyro_z_rms | +0.7190 |
| 15% | 15% | gyro_z_energy | +0.7254 | gyro_z_range | +0.7076 | gyro_z_rms | +0.7003 |
| 15% | 30% | gyro_z_energy | +0.5513 | gyro_z_range | +0.5289 | gyro_z_rms | +0.5199 |
| 15% | 45% | gyro_z_energy | +0.3691 | gyro_z_range | +0.3509 | gyro_z_rms | +0.3453 |
| 30% | 0% | gyro_z_energy | +0.7154 | gyro_z_range | +0.6922 | gyro_z_rms | +0.6830 |
| 30% | 15% | gyro_z_energy | +0.6858 | gyro_z_range | +0.6631 | gyro_z_rms | +0.6592 |
| 30% | 30% | gyro_z_energy | +0.6212 | gyro_z_range | +0.5950 | gyro_z_rms | +0.5871 |
| 30% | 45% | gyro_z_energy | +0.5021 | gyro_z_range | +0.4771 | gyro_z_rms | +0.4702 |

The same three gyro_z features occupy the top three positions in every
training/evaluation condition. gyro_z_energy ranks first in all 12 conditions.

### Interpretation

1. **Two different rankings emerge.** gyro_x_std leads impurity importance,
   while gyro_z_energy, gyro_z_range, and gyro_z_rms dominate permutation
   importance. These methods measure different properties of a fitted model.
2. **The permutation result is highly consistent in this run.** The same
   three gyro_z-derived features rank first, second, and third in every one
   of the 12 conditions, across five repeats.
3. **The features are mathematically related.** Energy, RMS, and range all
   summarise signal magnitude or spread in related ways. Their strong
   permutation effects should not be interpreted as three independent
   sources of information. Shuffling one correlated feature at a time can
   also produce importance estimates that depend on the remaining features.
4. **Evaluation variation changes the size of the effect.** For the 0%
   training-diversity model, the top feature's macro-F1 decrease falls from
   0.7514 at 0% evaluation variation to 0.3245 at 45%. For 30% training
   diversity, it falls from 0.7154 to 0.5021. The pattern is not identical
   across training-diversity levels.
5. **The result is still generator-specific.** gyro_z is an abstract channel
   label in this simulation, not a validated physical axis or measurement.

## Limitations

- All signals and values are abstract synthetic data in arbitrary units.
- Feature names such as gyro_z describe generator channel labels, not
  validated physical measurements.
- Feature importance is not causal evidence or physical relevance.
- Correlated features can share or mask importance; individual permutation
  scores do not isolate independent contributions.
- Permutation scores depend on the evaluation distribution and shuffle method.
- Five repeats improve the repeatability of the permutation estimate but do
  not address limitations in the synthetic generator or model design.
- No real sensor, machinery, chainsaw, kickback, or safety performance was
  tested or established.

## Output

The full machine-readable output is generated locally at:

`machine-learning/models/feature_investigation_metrics.json`

Re-run from the repository root:

```bash
python machine-learning/feature_investigation.py --repeats 5
```

This remains synthetic-only software research and is not a safety system or
evidence of real-world detection capability.
