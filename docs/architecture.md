# KICKGUARD AI – System Architecture

**Project:** KICKGUARD AI  
**Version:** 0.1.0  
**Status:** Experimental Research  
**Platform:** ESP32-S3 (proposed)

## 1. Overview

KICKGUARD AI is an experimental embedded machine-learning research project exploring the use of inertial measurement sensors and artificial intelligence to identify potentially dangerous movement patterns in powered cutting equipment.

The proposed system combines accelerometer measurements, gyroscope measurements and machine-learning classification.

The primary research objective is to investigate whether machine learning can improve movement-pattern recognition compared with conventional threshold-based detection.

## 2. System Components

### 2.1 Inertial Measurement Unit (IMU)

The proposed sensor system consists of:

- Three-axis accelerometer.
- Three-axis gyroscope.

The accelerometer measures linear acceleration, while the gyroscope measures angular velocity.

### 2.2 Microcontroller

**Proposed platform:** ESP32-S3.

Responsibilities:
- Collect sensor measurements.
- Process incoming sensor data.
- Execute an embedded classification model.
- Record diagnostic information.

### 2.3 Machine Learning Model

The project will initially investigate Random Forest classification before exploring lightweight neural networks.

Proposed experimental classification categories:

- Normal movement.
- Repetitive vibration.
- Unusual movement.

These categories are research labels, not validated kickback classifications.

## 3. Software Architecture

Proposed processing pipeline:

1. Sensor data acquisition.
2. Data preprocessing.
3. Feature extraction.
4. Machine-learning classification.
5. Result logging and evaluation.

## 4. Data Processing

The system will investigate the use of:

- Acceleration measurements (X, Y, Z).
- Angular velocity measurements (X, Y, Z).
- Statistical signal features.
- Time-window analysis.

## 5. Machine Learning

Initial development will use Python and Scikit-learn.

Future research may investigate:
- TensorFlow Lite for Microcontrollers.
- Embedded neural networks.
- Model optimisation.
- Computational performance on ESP32-S3.

## 6. Safety Architecture

KICKGUARD AI is not a certified safety system.

The experimental classification model will remain independent of any operational chainsaw braking or engine-control system.

Existing manufacturer safety mechanisms must remain completely independent and unmodified.

## 7. Development Roadmap

- [ ] Initial software architecture.
- [ ] Synthetic dataset generation.
- [ ] Initial classification model.
- [ ] Model evaluation.
- [ ] IMU data acquisition research.
- [ ] Embedded inference demonstration.
- [ ] Independent research validation.

## 8. Limitations

Synthetic datasets cannot establish real-world kickback detection performance.

Further research, representative measurements, independent testing and formal safety assessment would be required before any practical safety claims could be made.
