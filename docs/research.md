
# KICKGUARD AI – Research Documentation

**Project:** KICKGUARD AI  
**Research Version:** 0.1  
**Research Status:** Ongoing

## 1. Research Objective

The objective of KICKGUARD AI is to investigate whether machine learning can identify potentially dangerous movement patterns in powered cutting equipment using inertial measurement data.

The research focuses on combining accelerometer and gyroscope measurements with embedded artificial intelligence.

## 2. Research Question

Can a machine-learning model distinguish between ordinary movement, repetitive vibration and unusual movement patterns using simulated inertial sensor data?

A further research question is whether embedded machine learning could eventually offer advantages over conventional threshold-based detection.

## 3. Research Hypothesis

A machine-learning classifier may identify combinations of movement characteristics that are difficult to represent using individual fixed thresholds.

This hypothesis requires experimental evaluation and has not yet been established.

## 4. Research Methodology

Initial research will use entirely synthetic sensor datasets.

The datasets will contain six input channels:

- Accelerometer X.
- Accelerometer Y.
- Accelerometer Z.
- Gyroscope X.
- Gyroscope Y.
- Gyroscope Z.

The initial classification categories will be:

| Category | Description |
|---|---|
| Normal | Artificially generated ordinary movement |
| Vibration | Artificially generated repetitive movement |
| Anomalous | Artificially generated unusual movement |

## 5. Machine Learning Experiments

Initial models:

- Random Forest.
- Decision Tree.
- Lightweight neural network.

Models will be compared using consistent datasets and evaluation procedures.

## 6. Evaluation Metrics

The following metrics will be investigated:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- False-positive rate.
- False-negative rate.

Synthetic test performance will not be treated as evidence of real-world safety performance.

## 7. Research Limitations

Current research is simulation-based.

Important limitations include:

- Synthetic data may not represent actual chainsaw movement.
- Artificially generated classes may be too easy to distinguish.
- Real-world sensor noise is not fully represented.
- Actual kickback behaviour requires specialist, controlled research.
- Classification performance does not establish braking effectiveness.

## 8. Future Research

Potential future areas include:

1. Improved synthetic sensor modelling.
2. Comparison of traditional machine learning and neural networks.
3. Embedded model optimisation.
4. Sensor noise and environmental robustness.
5. Independent evaluation using appropriately collected research data.
6. Investigation of applicable machinery safety standards.

## 9. Research Disclaimer

KICKGUARD AI is an experimental research project.

It is not a certified safety device, does not guarantee kickback prevention and must not replace or interfere with existing chainsaw safety mechanisms.

No operational chainsaw testing or safety-system integration is part of the current research.

## 10. Research Status

**Current stage:** Initial concept and simulation development.

All findings will be documented as experiments progress.
