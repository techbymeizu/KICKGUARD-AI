# Experiment 009 — Correlated feature-group permutation

## Objective

Investigate whether the feature-importance patterns from Experiment 008 remain
when related features are permuted together rather than one at a time. Group
permutation breaks a group's relationship with the class labels while
preserving relationships among the features inside that group.

This is an offline analysis of abstract synthetic signals. It does not evaluate
real sensors, machinery, chainsaw behaviour, kickback detection, or safety.

## Design

- Source experiment: Experiment 006.
- Related feature analysis: Experiment 008.
- Training diversity: 0%, 15%, 30%.
- Evaluation variation: 0%, 15%, 30%, 45%.
- Random seeds: 11, 42, 73, 104, 2027.
- Classes: normal, vibration, anomalous.
- Features: 42 statistical summaries from six abstract channels.
- Feature groups: six channel-specific magnitude bundles plus one focused
  gyro-Z group.
- Models trained: 15.
- Independent evaluation conditions: 60.
- Permutation repeats: 5.

Each channel-specific magnitude bundle contains standard deviation, minimum,
maximum, RMS, range, and energy. The focused
`gyro_z_energy_range_rms` group contains the three gyro-Z features that
ranked highest in every condition in the five-repeat Experiment 008 run.

For each group permutation, one shared row permutation is applied to all
columns in the group. This preserves within-group relationships while
breaking their alignment with the labels. Individual-feature comparison
scores are recalculated using the Experiment 008 permutation procedure.

## Results

The following table reports the three highest-ranked groups by mean macro-F1
decrease across the five seeds. A larger positive decrease indicates greater
dependence of the fitted model on that group under the evaluated synthetic
distribution.

| Training diversity | Evaluation variation | Rank 1 | Rank 2 | Rank 3 |
|---:|---:|---|---|---|
| 0% | 0% | gyro_z_magnitude_bundle (+0.6409) | gyro_z_energy_range_rms (+0.6376) | gyro_y_magnitude_bundle (+0.5297) |
| 0% | 15% | gyro_z_energy_range_rms (+0.5795) | gyro_z_magnitude_bundle (+0.5792) | gyro_y_magnitude_bundle (+0.4840) |
| 0% | 30% | gyro_z_energy_range_rms (+0.3736) | gyro_z_magnitude_bundle (+0.3684) | gyro_y_magnitude_bundle (+0.2995) |
| 0% | 45% | gyro_z_energy_range_rms (+0.2932) | gyro_z_magnitude_bundle (+0.2927) | gyro_y_magnitude_bundle (+0.2304) |
| 15% | 0% | gyro_z_magnitude_bundle (+0.6439) | gyro_z_energy_range_rms (+0.6421) | gyro_y_magnitude_bundle (+0.5152) |
| 15% | 15% | gyro_z_energy_range_rms (+0.6268) | gyro_z_magnitude_bundle (+0.6244) | gyro_y_magnitude_bundle (+0.4993) |
| 15% | 30% | gyro_z_energy_range_rms (+0.4866) | gyro_z_magnitude_bundle (+0.4836) | gyro_y_magnitude_bundle (+0.3879) |
| 15% | 45% | gyro_z_energy_range_rms (+0.3563) | gyro_z_magnitude_bundle (+0.3510) | gyro_y_magnitude_bundle (+0.2818) |
| 30% | 0% | gyro_z_energy_range_rms (+0.6271) | gyro_z_magnitude_bundle (+0.6204) | gyro_y_magnitude_bundle (+0.4985) |
| 30% | 15% | gyro_z_energy_range_rms (+0.5939) | gyro_z_magnitude_bundle (+0.5891) | gyro_y_magnitude_bundle (+0.4638) |
| 30% | 30% | gyro_z_energy_range_rms (+0.5559) | gyro_z_magnitude_bundle (+0.5460) | gyro_y_magnitude_bundle (+0.4331) |
| 30% | 45% | gyro_z_energy_range_rms (+0.4541) | gyro_z_magnitude_bundle (+0.4520) | gyro_y_magnitude_bundle (+0.3609) |

## Interpretation

1. **The gyro-Z groups dominate consistently.** One of the two gyro-Z groups
   ranks first in all 12 conditions. The full six-feature
   `gyro_z_magnitude_bundle` and focused three-feature
   `gyro_z_energy_range_rms` group have very similar scores in every
   condition.
2. **The focused trio captures most of the measured group dependence in this
   setup.** Its score is close to the full gyro-Z bundle across the grid. This
   is consistent with Experiment 008, where energy, range, and RMS repeatedly
   ranked highly under individual permutation. It does not prove that the
   trio is sufficient in another dataset or model.
3. **The gyro-Y bundle is consistently third.** It is a substantial secondary
   group in these synthetic models, though its score is lower than the two
   gyro-Z groups in every condition.
4. **Evaluation variation changes group dependence.** For 0% training
   diversity, the leading gyro-Z group score declines from about 0.64 at 0%
   evaluation variation to about 0.29 at 45%. With 30% training diversity,
   the leading score remains about 0.45 at 45%. These are changes in
   permutation importance, not direct measures of model accuracy.
5. **Overlapping groups must not be added.** The focused gyro-Z trio is a
   subset of the full gyro-Z bundle. Their scores are alternative views of
   overlapping information, not independent contributions.

## Limitations

- All signals and values are abstract synthetic data in arbitrary units.
- Names such as gyro-Z are generator channel labels, not validated physical
  axes or measurements.
- Group permutation measures model dependence under this particular
  synthetic evaluation distribution; it is not causal evidence.
- The groups overlap, and their importance scores are not additive.
- Results depend on the generator, feature definitions, model settings,
  evaluation distribution, and permutation procedure.
- Five repeats and five seeds improve repeatability within this experiment
  but do not validate the synthetic generator or establish external validity.
- No real sensor, machinery, chainsaw, kickback, or safety performance was
  tested or established.

## Output and reproduction

The complete machine-readable results are generated locally at:

`machine-learning/models/correlated_feature_groups_metrics.json`

Run from the repository root:

```bash
python machine-learning/correlated_feature_groups.py --repeats 5
```

This remains synthetic-only software research. It is not a safety system or
evidence of real-world detection capability.
