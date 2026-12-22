# KICKGUARD AI – Safety Policy & Engineering Considerations

**Project:** KICKGUARD AI  
**Document:** Safety Policy  
**Version:** 0.1.0  
**Status:** Experimental – Not Certified

---

## 1. Purpose

This document defines the safety principles, limitations and engineering considerations associated with the KICKGUARD AI research project.

KICKGUARD AI investigates the potential use of inertial sensors and embedded machine learning to identify potentially dangerous movement patterns in powered cutting equipment.

Safety is a primary consideration throughout the development process.

## 2. Experimental Status

KICKGUARD AI is currently an experimental research project.

The system has not been:
- Independently safety-certified.
- Validated for real-world kickback detection.
- Approved for integration into commercial chainsaws.
- Tested as a replacement for existing chainsaw safety mechanisms.

No safety performance is guaranteed.

## 3. Existing Safety Mechanisms

KICKGUARD AI is intended to investigate supplementary detection technology.

It must never be considered a replacement for existing manufacturer-designed safety mechanisms, including:

- Mechanical chain brakes.
- Chain catchers.
- Hand guards.
- Other manufacturer-provided protective systems.

Existing safety mechanisms must remain independent of experimental KICKGUARD AI software.

## 4. Machine Learning Limitations

Machine-learning systems can produce incorrect classifications.

Potential limitations include:

- False positives: normal movement incorrectly classified as anomalous.
- False negatives: unusual movement incorrectly classified as normal.
- Sensor noise and measurement inaccuracies.
- Unexpected environmental conditions.
- Training dataset bias.
- Model overfitting.
- Hardware and software failures.

A successful classification result does not guarantee that a dangerous event has been detected.

## 5. Hardware Safety

Proposed development hardware includes:

- ESP32-S3 microcontroller.
- Three-axis accelerometer.
- Three-axis gyroscope.
- Experimental data-processing software.

Development and testing will initially be conducted using simulated sensor data and non-powered research hardware.

Experimental electronics must not interfere with operational machinery or its existing protective systems.

## 6. Software Safety

The research software will follow these principles:

- Clear separation between experimental classification and safety-critical control.
- No reliance on AI as the sole safety mechanism.
- Documented model limitations.
- Reproducible experiments.
- Version-controlled software.
- Explicit identification of experimental features.

## 7. Testing Policy

Permitted research activities include:

- Synthetic sensor-data generation.
- Offline machine-learning experiments.
- Software simulations.
- Non-powered sensor demonstrations.
- Model performance analysis.

Testing must not involve deliberately inducing chainsaw kickback, bypassing protective mechanisms or connecting experimental electronics to operational chainsaw controls.

## 8. Data Integrity

Research datasets must identify their origin.

Each dataset should be classified as:

- Synthetic.
- Simulated.
- Experimentally measured.

Synthetic measurements must never be presented as real-world chainsaw measurements.

## 9. Future Certification Considerations

Any future commercial implementation would require extensive independent engineering assessment.

Potential areas of assessment include:

- Functional safety.
- Hardware reliability.
- Sensor reliability.
- Software verification.
- Electromagnetic compatibility.
- Environmental resistance.
- Machinery safety compliance.
- Applicable European standards.

No certification or regulatory approval is currently claimed.

## 10. Responsible Development

KICKGUARD AI is being developed for research and educational purposes.

The project aims to explore whether embedded artificial intelligence could contribute to future improvements in machinery safety.

All development must prioritise human safety over performance, convenience or commercial objectives.

---

**Disclaimer:** KICKGUARD AI is an experimental research project, not a certified chainsaw safety device. It must not be used to modify, control or replace existing chainsaw safety systems.

**Last updated:** December 2026
