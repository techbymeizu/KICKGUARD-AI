# Synthetic IMU simulation

This module creates an abstract, reproducible six-channel dataset for offline
software experiments. It is not based on measured chainsaw data and must not be
interpreted as a kickback detector or a safety validation dataset.

## Setup

From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Generate the dataset

```bash
python simulation/sensor_generator.py
```

The generator writes:

`datasets/synthetic/imu_dataset.csv`

Default output contains 500 windows per class, with 200 samples per window
(100 Hz over 2 seconds). The CSV stores six abstract sensor channels, sample
indices, timestamps, numeric labels, and class names.

## Validate the dataset

```bash
python simulation/dataset_validator.py
```

## Extract statistical features

```bash
python simulation/feature_extractor.py
```

The extractor reads the sample-level CSV and writes:

`datasets/synthetic/imu_features.csv`

It creates one row per window and seven statistics for each of the six sensor
channels: mean, population standard deviation, minimum, maximum, RMS, range,
and mean squared amplitude (energy). The output therefore contains 42 feature
columns, plus the window ID and class labels.

You can choose a different input or output path:

```bash
python simulation/feature_extractor.py path/to/input.csv --output path/to/features.csv
```

## Reproducibility

The default random seed is configured in `config.py`. Change it only when
intentionally generating a different synthetic dataset.

## Limitations

- Channel values are arbitrary synthetic amplitudes, not calibrated physical units.
- Classes are abstract patterns, not real chainsaw operating states.
- Features and model scores from this dataset cannot establish real-world safety performance.
- Keep all work offline and independent of real chainsaw operation and safety systems.

## Train a baseline model

After generating, validating, and extracting features, run the baseline Random
Forest trainer from the repository root:

```bash
python machine-learning/train.py
```

The trainer reads `datasets/synthetic/imu_features.csv`, uses one row per
unique window, and creates a reproducible stratified 80/20 holdout split.
It checks that window IDs do not overlap between the training and test sets.

The trained model and holdout metrics are written locally to:

- `machine-learning/models/random_forest.joblib`
- `machine-learning/models/random_forest_metrics.json`

## Evaluate the saved model

Run the evaluation script from the repository root:

```bash
python machine-learning/evaluate.py
```

It recreates the deterministic stratified holdout split used during training,
evaluates the saved model on those test windows, and writes:

- `machine-learning/models/evaluation_metrics.json`
- `machine-learning/models/feature_importance.csv`

The feature-importance file ranks the model's input features by their
Random Forest importance scores. These scores describe the model's learned
synthetic-data patterns; they do not establish physical or causal importance.

These generated artifacts are local experiment outputs. Do not interpret
synthetic holdout scores as real-world chainsaw detection performance or
evidence of safety effectiveness. Reusing the same holdout is useful for
reproducible reporting, but it is not an independent external validation.

## Experiment 002 — Synthetic distribution shift

After training and evaluating the baseline, run the independent synthetic
stress-test script:

```bash
python machine-learning/robustness.py
```

This creates a fresh synthetic evaluation dataset using a different random
seed (default 2027), with 300 windows per class. It evaluates the saved model
without retraining or modifying it under five conditions:

- `independent_clean`: independently generated data using the original generator settings.
- `gain_1_5`: all six abstract channels multiplied by 1.5.
- `added_noise_0_10`: additional zero-mean synthetic noise.
- `channel_offset_std_0_10`: a fixed random offset per channel.
- `combined_perturbation`: gain, noise, and channel offsets together.

The perturbations use arbitrary synthetic channel units, not calibrated
physical units. They are applied uniformly across classes and are intended
only to probe software behaviour under controlled distribution changes.
They are not physical sensor calibration, measured machinery behaviour, or
kickback simulations.

Results are written to
`machine-learning/models/robustness_metrics.json`. Compare per-class
precision, recall, F1-score, and confusion matrices, not accuracy alone.
This remains synthetic-only research and does not establish real-world
sensor robustness or safety performance.

## Experiment 003 — Synthetic feature normalisation

Run the controlled preprocessing comparison from the repository root:

```bash
python machine-learning/normalisation_experiment.py
```

The script trains three separate Random Forest variants on the same generated
training corpus and identical stratified 80/20 window-level split:

1. `baseline`: original 42 features, without scaling.
2. `standard_scaler`: StandardScaler fitted only on training windows.
3. `per_window_channel_standardisation`: each synthetic window/channel is
   independently mean-centred and divided by its own standard deviation
   before feature extraction.

All variants use the same model settings and are evaluated on the same clean
holdout windows and the same independent synthetic evaluation windows. The
independent evaluation includes the five distribution-shift conditions from
Experiment 002. The original baseline model file is not overwritten.

Outputs are written locally to:

- `machine-learning/models/normalisation_metrics.json`
- `machine-learning/models/normalisation_models.joblib`

Per-window channel standardisation removes each channel's mean and scale. This
may also remove information that distinguishes the abstract classes, so it is
an experimental comparison rather than an assumed improvement. StandardScaler
must be fitted on training data only to avoid test-data leakage.

All results remain synthetic-only software research. They do not measure real
sensor robustness, chainsaw behaviour, kickback detection, or safety.


## Experiment 004 — Synthetic class overlap and repeatability

Run the multi-seed class-overlap comparison from the repository root:

```bash
python machine-learning/class_overlap_experiment.py
```

The experiment compares two preprocessing variants:

1. `baseline`: original 42 statistical features without scaling.
2. `per_window_channel_standardisation`: each synthetic window/channel is
   independently mean-centred and divided by its own standard deviation
   before feature extraction.

The default run uses five random seeds (`11, 42, 73, 104, 2027`) and five
synthetic overlap levels (`0.0, 0.25, 0.5, 0.75, 0.9`). It uses 500 training
windows per class and a separate evaluation corpus of 200 windows per class.
Each seed/overlap combination receives its own stratified 80/20 window-level
holdout split and independent evaluation dataset.

Overlap is an abstract software control. Each generated window is blended
with a class-independent Gaussian reference:

`(1 - overlap) * generated_signal + overlap * neutral_noise`

At overlap 0 the generated signal is unchanged; at overlap 1 the
class-dependent generated signal is fully replaced. This is not a physical
measurement, sensor fault model, or machinery simulation.

The script prints a console progress bar and reports mean independent
accuracy and standard deviation across seeds for each overlap level. The
complete per-run metrics, class-wise reports, confusion matrices, and
aggregate summaries are written to:

`machine-learning/models/class_overlap_metrics.json`

The default run performs 25 seed/overlap combinations and trains two
classifiers for each combination. You can customise the run, for example:

```bash
python machine-learning/class_overlap_experiment.py --seeds 11,42,73 --overlap-levels 0,0.5,0.9
```

Results are synthetic-only and describe only this chosen overlap construction,
seed set, and model configuration. They do not establish real-world sensor
robustness, chainsaw behaviour, kickback detection, or safety performance.


## Experiment 005 — Class-wise error analysis

After completing Experiment 004, run the class-wise analysis from the repository root:

```bash
python machine-learning/classwise_error_analysis.py
```

Experiment 005 consumes the completed
`machine-learning/models/class_overlap_metrics.json` output from Experiment
004. It does not retrain models, regenerate datasets, or modify model files.

For each overlap level and preprocessing variant, it aggregates the
independent and holdout confusion matrices across seeds. It reports per-class:

- Precision, recall, and F1.
- One-vs-rest false-positive and false-negative rates.
- True positives, false positives, false negatives, true negatives, and support.
- Mean and population standard deviation across seeds.
- Pooled confusion matrices, row-normalised confusion matrices, and the most
  common actual-to-predicted class confusions.

The default input and output are:

- Input: `machine-learning/models/class_overlap_metrics.json`
- Output: `machine-learning/models/classwise_error_metrics.json`

You can specify alternate paths:

```bash
python machine-learning/classwise_error_analysis.py --input path/to/class_overlap_metrics.json --output path/to/classwise_error_metrics.json
```

This is a post-processing analysis of Experiment 004's synthetic results.
False-positive and false-negative rates are calculated one-vs-rest from the
synthetic confusion matrices; they are not real-world event rates or safety
metrics. All findings remain limited to the configured abstract generator,
overlap mechanism, model variants, and seeds.


## Experiment 006 — Synthetic dataset diversity

Run the training-diversity comparison from the repository root:

```bash
python machine-learning/dataset_diversity_experiment.py
```

Experiment 006 trains separate Random Forest models using three levels of
class-independent, per-window synthetic variation (0%, 15%, and 30%). Each
model is evaluated on a separately generated synthetic corpus at four
variation levels (0%, 15%, 30%, and 45%). Five seeds are used by default.

For each window and channel, the variation control applies:

- A random gain uniformly sampled from `[1 - severity, 1 + severity]`.
- A per-window channel offset with standard deviation `0.12 * severity`.
- Per-sample additive noise with standard deviation `0.12 * severity`.

The same variation mechanism is used to create training diversity and
evaluation conditions, but independent random draws and a separate evaluation
dataset are used. The model is trained once per seed/training-diversity level
and then evaluated at each evaluation variation level.

The default run trains 15 models and performs 60 independent evaluation runs.
A console progress bar reports evaluation progress. Results are written to:

`machine-learning/models/dataset_diversity_metrics.json`

You can customise the run:

```bash
python machine-learning/dataset_diversity_experiment.py --seeds 11,42,73 --train-levels 0,0.15,0.3 --evaluation-levels 0,0.3,0.45
```

This experiment tests only whether exposure to broader class-independent
variation in this synthetic generator changes performance on separately
generated synthetic data. The severity values and transformations are
arbitrary software controls, not physical sensor units, calibration
procedures, measured machinery behaviour, or kickback simulations. Results
do not establish real-world robustness, detection capability, or safety.


## Experiment 007 — Class-wise dataset-diversity analysis

After completing Experiment 006, run:

```bash
python machine-learning/classwise_diversity_analysis.py
```

Experiment 007 reads
`machine-learning/models/dataset_diversity_metrics.json` from Experiment 006.
It does not retrain models, regenerate datasets, or modify model files.

For every training-diversity/evaluation-variation pair, it aggregates results
across seeds and reports per-class precision, recall, F1, one-vs-rest
false-positive and false-negative rates, pooled TP/FP/FN/TN counts, pooled
confusion matrices, row-normalised confusion matrices, and the most common
class confusions. It also reports pooled accuracy and macro F1.

The default output is:

`machine-learning/models/classwise_diversity_metrics.json`

You can specify alternate paths:

```bash
python machine-learning/classwise_diversity_analysis.py --input path/to/dataset_diversity_metrics.json --output path/to/classwise_diversity_metrics.json
```

All metrics are derived from Experiment 006's synthetic evaluation results.
They are not real-world event rates, physical sensor performance, kickback
detection metrics, or safety evidence.

## Experiment 008 — Feature-level investigation

After completing Experiment 006, run:

```bash
python machine-learning/feature_investigation.py
```

Experiment 008 verifies that the Experiment 006 results file contains the
complete seed/training-diversity/evaluation-variation grid, then recreates
the same synthetic datasets and Random Forest training setup. It does not
modify the saved baseline model or the Experiment 006 results.

It investigates the 42 statistical features in two ways:

1. Random Forest impurity importance, averaged across the five trained
   models at each training-diversity level.
2. Permutation importance on each independent synthetic evaluation set.
   One feature is shuffled at a time; the resulting decrease in accuracy,
   macro F1, and each class's recall is recorded and aggregated across seeds.

The default run trains 15 models and performs 60 evaluation runs. One
permutation repeat is used by default. You can request more repeats (up to
10) for a more stable but slower analysis:

```bash
python machine-learning/feature_investigation.py --repeats 3
```

Input and output:

- Input: `machine-learning/models/dataset_diversity_metrics.json`
- Output: `machine-learning/models/feature_investigation_metrics.json`

Impurity importance can be biased toward some feature types, while correlated
features can share or mask importance. Permutation importance measures
dependence of this fitted model on a feature under this particular synthetic
evaluation distribution; it is not causal evidence. Negative permutation
scores are possible. All results remain limited to the abstract synthetic
generator and software variation settings. They do not establish physical
feature relevance, real sensor robustness, chainsaw behaviour, kickback
detection, or safety performance.

Experiment 008 results and interpretation are documented in
[`docs/experiments/008-synthetic-feature-level-investigation.md`](../docs/experiments/008-synthetic-feature-level-investigation.md).
The latest recorded run uses five permutation repeats. This improves the repeatability of the permutation estimates within this synthetic setup, but does not validate the features physically or establish real-world performance.


## Experiment 009 — Correlated feature-group permutation

After completing Experiment 006, run:

```bash
python machine-learning/correlated_feature_groups.py --repeats 5
```

Experiment 009 recreates the deterministic datasets and Random Forest models
used in Experiment 008. It computes individual-feature permutation scores
using the Experiment 008 procedure, then measures grouped permutation
importance for seven predefined groups:

- Six per-channel magnitude bundles, each containing standard deviation,
  minimum, maximum, RMS, range, and energy.
- A focused `gyro_z_energy_range_rms` group containing the three features
  that ranked first, second, and third in every condition in the latest
  five-repeat Experiment 008 run.

For a group permutation, all columns in that group receive the same row
permutation. This preserves relationships among the group's features while
breaking their alignment with the class labels. Group scores are compared
with the individual scores of their member features. Group scores are not
the sum of individual scores, and overlapping groups must not be added.

The default run uses the five Experiment 006 seeds, three training-diversity
levels, four independent evaluation-variation levels, and five permutation
repeats. It trains 15 models and evaluates 60 seed/condition combinations.
Results are written to:

`machine-learning/models/correlated_feature_groups_metrics.json`

You can adjust the repeat count from 1 to 10:

```bash
python machine-learning/correlated_feature_groups.py --repeats 3
```

The experiment investigates model dependence within the abstract synthetic
generator only. It does not establish causal relationships, physical sensor
relevance, real-world machinery behaviour, kickback detection, or safety
performance.


Experiment 009 results and interpretation are documented in
[`docs/experiments/009-correlated-feature-group-permutation.md`](../docs/experiments/009-correlated-feature-group-permutation.md).
The recorded five-repeat run found the two gyro-Z groups ranked first and
second in all 12 training/evaluation conditions, with the gyro-Y magnitude
bundle third. The focused gyro-Z trio had scores close to the full gyro-Z
bundle. These are overlapping, synthetic-only measures of model dependence,
not causal or physical evidence.

## Experiment 010 — Feature redundancy and ablation analysis

Run:

```bash
python machine-learning/feature_ablation_experiment.py
```

Experiment 010 extends Experiments 008 and 009 by retraining Random Forest
models from scratch with selected feature groups removed. The full 42-feature
model is compared with seven leave-one-group-out variants:

- Six channel-specific magnitude bundles, each removing standard deviation,
  minimum, maximum, RMS, range, and energy for one abstract channel.
- A focused `gyro_z_energy_range_rms` ablation, removing those three features.

The default design uses the five Experiment 006 seeds, three training-diversity
levels, and four independent evaluation-variation levels. It trains 120 models
(15 seed/training-diversity combinations × 8 feature variants) and performs
480 independent evaluation runs. Every variant for a given seed and diversity
condition uses the same generated training and evaluation datasets.

Unlike permutation importance, this is a retraining-based ablation. It asks
whether a model trained without a feature group can recover similar performance
using the remaining features. A small performance drop may indicate that other
features compensate; it does not prove intrinsic redundancy.

Results are written to:

`machine-learning/models/feature_ablation_metrics.json`

The focused gyro-Z trio overlaps the full gyro-Z magnitude bundle. Each
ablation is a separate comparison against the full model; the effects are not
additive. Compare macro F1, accuracy, per-class recall, and confusion matrices
across all evaluation conditions rather than relying on one aggregate score.

All results remain limited to the abstract synthetic generator and chosen
Random Forest configuration. They do not establish physical feature relevance,
real sensor robustness, chainsaw behaviour, kickback detection, or safety
performance.

Experiment 010 results report:
`docs/experiments/010-feature-redundancy-ablation.md`

## Experiment 011 — Feature selection and compact model design

Run:

```bash
python machine-learning/feature_selection_experiment.py
```

Experiment 011 compares Random Forest models trained with the top 6, 12, 18,
24, 30, 36, and 42 features. For each seed and training-diversity level, a
full 42-feature Random Forest is first fitted on the training data only.
Its impurity-importance ranking selects the top K features, and a fresh model
is trained for each feature count. Independent evaluation data is not used
for feature selection.

The default design uses the five Experiment 006 seeds, three training-diversity
levels, and four evaluation-variation levels. It trains 120 Random Forests in total: 15 feature-ranking models (one per
seed/training-diversity condition) plus 105 candidate models (15 conditions
× 7 feature counts). It performs 420 independent evaluation runs.

The output includes accuracy, macro F1, per-class recall, pooled confusion
matrices, selected feature lists, serialized model size, and local prediction
latency. Model size is measured using uncompressed in-memory joblib
serialization. Prediction latency is measured on the host computer using
full-batch predictions and reported per window. It is not an embedded-device
benchmark or a real-time guarantee; timing depends on hardware, software
versions, and system load.

Results are written to:

`machine-learning/models/feature_selection_metrics.json`

You can change the feature counts and timing repeats:

```bash
python machine-learning/feature_selection_experiment.py --feature-sizes 6,12,24,42 --timing-repeats 5
```

Feature rankings are learned from training data only, separately for each
seed and training-diversity level. Compare performance across all evaluation
variation levels and all three classes, not only overall macro F1. The
experiment remains limited to the abstract synthetic generator and selected
Random Forest configuration. It does not establish physical feature
relevance, real sensor robustness, embedded deployment suitability, chainsaw
behaviour, kickback detection, or safety performance.

Experiment 011 results and interpretation are documented in
[`docs/experiments/011-feature-selection-compact-model-design.md`](../docs/experiments/011-feature-selection-compact-model-design.md).

## Experiment 012 — Feature selection stability analysis

After completing Experiment 011, run:

```bash
python machine-learning/feature_selection_stability.py
```

Experiment 012 post-processes `machine-learning/models/feature_selection_metrics.json`. It compares the top-36-feature and full 42-feature models using paired results from identical seeds, training-diversity levels, and independent evaluation-variation conditions.

It reports paired macro-F1 differences, compact-model wins/ties/losses, class-wise recall differences, results by seed and evaluation condition, and the frequency with which each feature is excluded by the top-36 selector. Exclusion frequencies count each unique seed/training-diversity selector once, not each repeated evaluation condition. No models are retrained and evaluation data is not used for feature selection.

Default output: `machine-learning/models/feature_selection_stability_metrics.json`

To compare another compact size:

```bash
python machine-learning/feature_selection_stability.py --compact-size 30 --full-size 42
```

A small average difference does not establish that one model is better. Inspect paired variability, class-wise changes, and condition-specific reversals. Feature exclusion frequency describes this synthetic training procedure only; it does not show that a feature is physically unnecessary.

All results remain synthetic-only software analysis. They do not establish physical feature relevance, real sensor robustness, chainsaw behaviour, kickback detection, embedded-device performance, or safety effectiveness.

Experiment 012 results and interpretation are documented in
[`docs/experiments/012-feature-selection-stability.md`](../docs/experiments/012-feature-selection-stability.md).
The recorded comparison found only a +0.00044 mean paired macro-F1
difference for the 36-feature model versus the full model, with 27 wins,
two ties, and 31 losses across 60 paired evaluations. This does not establish
a consistent compact-model advantage. The full 42-feature model remains
the reference; the 36-feature model remains a candidate for further
synthetic investigation.

## Experiment 013 — Cross-seed feature-selection stability

After completing Experiment 011, run:

```bash
python machine-learning/cross_seed_feature_stability.py
```

Experiment 013 analyses the feature lists selected by Experiment 011. For
each candidate model size, it calculates how frequently each feature appears
across the 15 unique seed/training-diversity selector conditions. It also
calculates pairwise Jaccard similarity between selected feature sets, both
overall and separately by seed and training-diversity level.

The script validates that the complete Experiment 011 evaluation grid is
present and that a selector's chosen feature list remains identical across
its evaluation-variation records. Each selector is counted once; repeated
evaluation conditions do not inflate selection frequencies.

Results are written to:

`machine-learning/models/cross_seed_feature_stability_metrics.json`

The analysis uses training-only feature rankings already stored by
Experiment 011. It does not retrain models or use independent evaluation
data to choose features. Jaccard similarity measures overlap between feature
sets, not predictive performance.

All results remain limited to the abstract synthetic generator and the
Random Forest impurity-ranking procedure. Feature selection frequency is not
causal or physical importance and does not establish real sensor robustness,
chainsaw behaviour, kickback detection, or safety performance.

### Experiment 013 results

The completed cross-seed feature-selection stability analysis is documented
in [Experiment 013 — Cross-Seed Feature-Selection Stability](../docs/experiments/013-cross-seed-feature-selection-stability.md).
It reports feature inclusion frequencies and pairwise Jaccard similarity
across the 15 unique seed/training-diversity selector conditions.


## Offline animated blind-event GUI

Launch the desktop demonstration from the repository root:

```bash
python simulation/gui.py
```

The GUI uses Tkinter, the existing abstract synthetic signal generator, the
feature extractor, and the locally trained Random Forest bundle at
`machine-learning/models/random_forest.joblib`. If the model bundle is
missing, first generate and extract the synthetic dataset, then train the
baseline model:

```bash
python simulation/sensor_generator.py
python simulation/feature_extractor.py
python machine-learning/train.py
python simulation/gui.py
```

The animated stage is a stylised illustration of a sensor unit and tree model.
It is not a realistic chainsaw animation and does not model tree felling,
kickback mechanics, physical injury, or machine controls.

Use **RUN PASS TRIAL** to generate a normal or repetitive-vibration synthetic
window, or **INJECT HIDDEN EVENT** to generate the existing abstract anomaly
class. The event ground-truth flag stays in the GUI/evaluator scope and is
never included in the feature frame sent to the classifier. The classifier
receives only the 42 generated statistical features. The evaluator reveals
PASS or INJURY (SIMULATED) after the prediction.

The brake and power indicators are illustrative dashboard states derived
from the classifier prediction only. They are not control outputs and do not
connect to hardware. INJURY is a synthetic outcome label, not a medical
assessment. The hidden anomaly is not a real kickback signature.

This GUI is an offline software demonstration only. It is not a chainsaw
simulator, kickback detector, injury predictor, certified safety system, or
evidence of safety effectiveness. Do not connect it to real machinery or
modify, bypass, or replace manufacturer safety mechanisms.


### Blind-event GUI outcome logic correction

The GUI keeps four concepts separate: hidden synthetic event ground truth,
the classifier prediction, the illustrative simulated response, and the
toy evaluator outcome. A no-event trial displays `PASS (NO EVENT)`. An
event trial displays `PASS (SIMULATED RESPONSE)` only when the classifier
predicts the anomalous class; otherwise it displays
`INJURY (SIMULATED MISS)`. The illustrative brake/power indicators activate
only for an event trial that the classifier flags. This deliberately simple
rule is for debugging the blind-test software flow only; it is not a model
of real injury, brake timing, or safety effectiveness.
