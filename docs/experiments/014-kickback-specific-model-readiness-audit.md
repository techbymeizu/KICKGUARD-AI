# Experiment 014 — Kickback-Specific Model Readiness Audit

**Status:** Completed repository audit  
**Scope:** Documentation and offline software review only  
**Outcome:** Not ready for kickback-specific model training

## 1. Objective

Determine whether the current KICKGUARD-AI repository contains the data and evidence needed to train or validate a model that recognises actual chainsaw kickback.

This experiment is an audit, not a new training run. It does not generate kickback-like signals, change model labels, retrain a classifier, or connect software to machinery.

## 2. Executive finding

**The current model is not a kickback detector.**

The repository contains an abstract synthetic three-class classification project:

- `normal`
- `vibration`
- `anomalous`

The third class is explicitly documented in `simulation/sensor_generator.py` as a smooth, randomly directed transient that is not modelled on a real kickback event. Renaming that class to `kickback` would create a false label, not new evidence.

The existing results from Experiments 001–013 describe how models learn and generalise within this synthetic generator and its software perturbations. They do not measure actual chainsaw kickback recognition, protective response effectiveness, or injury prevention.

## 3. Repository evidence reviewed

The audit reviewed the project architecture, research and safety documents; the synthetic generator and feature extractor; the simulation README; and the tracked dataset directory structure.

| Area | Finding | Status |
|---|---|---|
| Class labels | Normal, vibration, anomalous | Abstract labels only |
| Anomalous class | Smooth Gaussian-envelope transient with random direction and magnitude | Not a kickback signature |
| Sensor data | Generated six-channel signals | Synthetic |
| Physical units and calibration | Generator uses arbitrary values, with no documented physical calibration | Not established |
| Feature extraction | 42 statistical features per window | Software-defined |
| Evaluation | Separate generated datasets and seeds from the same generator family | Synthetic-only |
| Independent measured kickback data | No such dataset is present in the tracked repository tree inspected | Missing |
| Kickback event ground truth | No independently validated kickback labels or event annotations | Missing |
| Safety response evidence | No evidence that classification can safely or reliably activate a protective mechanism | Not established |

The tracked `datasets/synthetic` directory contains a placeholder rather than a committed measured dataset. Generated local CSV files are not evidence of independently measured kickback events.

## 4. Why the previous accuracy figures cannot answer the project question

A high score on a held-out split can still be misleading when training and evaluation data share the same artificial signal-generation rules.

The model can learn distinctions deliberately built into the generator. Experiments 002–013 explored sensitivity to synthetic transformations, overlap, feature importance, feature removal and selection stability. Those are useful software investigations, but none introduces independently labelled chainsaw kickback observations.

Consequently:

- The 99% baseline score is not a kickback-detection rate.
- Feature importance does not identify physically meaningful kickback indicators.
- Synthetic false-negative rates are not estimates of real-world missed-kickback rates.
- The GUI's hidden event is an abstract synthetic anomaly, not a kickback event.
- A simulated PASS/INJURY label is not evidence of a real protective response.

## 5. Readiness decision

| Requirement for a kickback-specific claim | Current status |
|---|---|
| Clearly defined, independently verified kickback labels | Not available |
| Representative measured sensor records | Not available in the repository |
| Documented measurement provenance and calibration | Not established |
| Independent evaluation evidence | Not available |
| Evidence of safe protective-system performance | Not available |

**Decision: NO-GO for claiming or training a validated kickback detector from the current dataset.**

Do not relabel the synthetic `anomalous` class as `kickback`. Do not present synthetic results as evidence that the project can prevent injuries or deaths.

## 6. Safe project boundary

KICKGUARD-AI's intended purpose is injury prevention. That objective requires a much higher standard of evidence than ordinary classification accuracy.

This repository remains an offline research project. Experimental software must not be connected to operational chainsaw controls, used to actuate a chain brake or power system, or treated as a replacement for manufacturer-provided protection. No deliberate kickback induction or operational machinery testing is part of this project.

Any future real-world safety assessment belongs with qualified machinery-safety researchers and the applicable formal standards and certification processes. ISO 9518 is an example of a dedicated standard for evaluating chainsaw kickback potential; an ML classification score is not a substitute for that engineering assessment.

## 7. Conclusion

Experiments 001–013 were not wasted: they exposed how easily a model can achieve strong results on an overly simplified synthetic task, and they provided useful practice in reproducible ML evaluation.

But the central project question remains unanswered:

**Can a system recognise actual chainsaw kickback reliably enough to contribute to injury prevention?**

The current repository cannot answer that question. Experiment 014 records this limitation explicitly so future project work does not mistake synthetic anomaly classification for kickback detection.

---

**Disclaimer:** This audit is a software and documentation review. It is not a chainsaw test, a kickback detector, a protective-system design, or evidence of safety effectiveness.
