# Experiment 004 — Synthetic Class Overlap and Repeatability

**Status:** Completed  
**Experiment:** `synthetic_class_overlap_repeatability_004`  
**Scope:** Offline synthetic software research only.

## Objective

Compare the existing baseline feature pipeline with per-window channel standardisation as synthetic class information is progressively obscured. Repeat each overlap condition across five random seeds to assess consistency.

## Method

- Random seeds: `11, 42, 73, 104, 2027`.
- Synthetic overlap levels: 0%, 25%, 50%, 75%, and 90%.
- 25 seed/overlap runs in total.
- 500 training windows per class and 200 independent evaluation windows per class for each run.
- 42 statistical features extracted from six abstract channels.
- Random Forest: 300 trees, balanced class weights, seed-specific random state.
- Training data was split into an 80/20 stratified holdout by window ID. A separately generated corpus was used for independent evaluation.
- The two variants were baseline features and per-window channel standardisation.

Overlap was implemented as an abstract blend:
`(1 - overlap) * generated_signal + overlap * neutral_noise`.

At 0%, the generated synthetic signal is unchanged. At 100%, the class-dependent signal is fully replaced by class-independent Gaussian noise. This overlap parameter is an experimental software control, not a physical measurement.

## Results

Mean independent accuracy across five seeds. The ± value is the population standard deviation across those seeds.

| Synthetic overlap | Baseline | Per-window standardisation |
|---:|---:|---:|
| 0% | 98.7% ± 0.3% | 87.7% ± 0.7% |
| 25% | 98.2% ± 0.5% | 85.8% ± 1.3% |
| 50% | 96.8% ± 0.5% | 75.4% ± 1.9% |
| 75% | 85.8% ± 1.8% | 47.8% ± 1.6% |
| 90% | 53.4% ± 1.7% | 33.1% ± 2.5% |

## Interpretation

1. The baseline achieved higher mean independent accuracy than per-window standardisation at every tested overlap level.
2. Baseline accuracy remained high through 50% overlap (96.8%), then declined to 85.8% at 75% and 53.4% at 90%.
3. Per-window standardisation started lower at 0% overlap (87.7%) and declined to 33.1% at 90%.
4. Standard deviations were relatively small across the five configured seeds, indicating consistent results within this particular synthetic experiment.
5. At 90% overlap, the per-window result is close to the 33.3% nominal chance level for three balanced classes. The baseline remains above that level, but is substantially degraded.

The results suggest that, for this generator and this particular overlap mechanism, retaining the original feature scale and mean information was more useful than independently standardising each window. They do not establish that either preprocessing method is preferable for real sensor data.

## Limitations and safety

- All data and transformations are synthetic and use arbitrary channel units.
- The overlap mechanism is a class-independent Gaussian blend, not a physical sensor, machinery, or chainsaw model.
- Five seeds measure repeatability only within the configured synthetic setup.
- Accuracy does not establish real-world detection capability, reliability, or safety.
- No real chainsaw testing, kickback validation, or operational integration was performed.
- This experiment does not validate KICKGUARD-AI as a safety system. Existing manufacturer safety mechanisms must remain independent and unmodified.

## Conclusion

Experiment 004 is complete. The baseline is the stronger of the two tested approaches across all five synthetic overlap levels. The next research step should be chosen using the full per-class reports and confusion matrices in `class_overlap_metrics.json`, rather than accuracy alone. Any future claims must remain limited to the synthetic environment until independently justified evidence exists.
