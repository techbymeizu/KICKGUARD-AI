# Experiment 006 — Synthetic Dataset Diversity

## Objective

Test whether training with broader class-independent synthetic variation changes
performance on separately generated synthetic evaluation data.

This is an offline software experiment. All channels and perturbations use
arbitrary synthetic units. The transformations are not physical sensor models,
calibration procedures, measured machinery behaviour, or kickback simulations.

## Configuration

- Seeds: 11, 42, 73, 104, 2027 (5 total).
- Training diversity levels: 0%, 15%, 30%.
- Evaluation variation levels: 0%, 15%, 30%, 45%.
- 500 training windows per class and 200 evaluation windows per class.
- Three abstract classes: normal, vibration, anomalous.
- 42 statistical features from six abstract channels.
- Random Forest with 300 estimators and balanced class weights.
- Separate evaluation corpus for each seed; evaluation data is not used for training.
- 15 models trained and 60 evaluation runs completed.

## Results

Mean independent accuracy across five seeds:

| Training diversity | Eval 0% | Eval 15% | Eval 30% | Eval 45% |
|---:|---:|---:|---:|---:|
| 0% | 0.987 | 0.883 | 0.695 | 0.652 |
| 15% | 0.979 | 0.955 | 0.805 | 0.690 |
| 30% | 0.954 | 0.937 | 0.885 | 0.767 |

## Interpretation

Within this synthetic setup, increasing training diversity is associated with
better mean accuracy at the more varied evaluation levels:

- At 15% evaluation variation, 15% training diversity scored 0.955,
  compared with 0.883 for the 0% training-diversity model.
- At 30% evaluation variation, 30% training diversity scored 0.885,
  compared with 0.695 for the 0% model.
- At 45% evaluation variation, 30% training diversity scored 0.767,
  compared with 0.652 for the 0% model.

There is a trade-off on the unvaried evaluation data: mean accuracy decreased
from 0.987 at 0% training diversity to 0.954 at 30% training diversity.
The 15% training-diversity model retained 0.979 at 0% evaluation variation.

The results suggest that exposing this model to a broader range of the
experiment's own synthetic variations can improve performance under those
same types of generated variation, while slightly reducing performance on
the unvaried synthetic distribution. They do not establish that the same
relationship will hold for real sensors or machinery.

## Limitations

- All results come from one abstract synthetic generator and one chosen
  variation mechanism.
- Variation levels are software parameters, not physical quantities.
- The evaluation levels use the same family of transformations as training;
  this is not a test of arbitrary or real-world distribution shift.
- Only five seeds were used. The reported table contains means; it does not
  show confidence intervals or per-class error behaviour.
- Accuracy does not describe the distribution of false positives and false
  negatives between classes.
- No real sensor recordings, chainsaw operation, kickback events, or safety
  performance were evaluated.

## Conclusion

Experiment 006 supports a narrow synthetic finding: training with greater
class-independent variation improved average accuracy on the higher-variation
evaluation sets in this experiment, with a modest clean-distribution trade-off.
This is a research observation about the synthetic pipeline only, not evidence
of real-world detection capability or safety.
