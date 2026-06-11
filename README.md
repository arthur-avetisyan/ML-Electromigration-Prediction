# EM Violation Prediction using Machine Learning

## Project Overview

This project demonstrates how Machine Learning can be applied to semiconductor hardware reliability analysis, specifically Electromigration (EM) violation prediction.

The goal of the project is to predict whether a wire segment in an integrated circuit will pass or fail EM reliability checks using geometry, electrical, and thermal features.

The project implements a complete end-to-end ML pipeline including:

* Data exploration
* Feature engineering
* Model training
* Model evaluation
* Batch inference pipeline
* Prediction export system

# What is Electromigration (EM)?

Electromigration is a reliability failure mechanism caused by high current density inside metal interconnects.

As current flows through wires:

* electrons transfer momentum to metal atoms,
* atoms gradually migrate,
* voids or hillocks form,
* wires eventually fail.

EM reliability becomes increasingly important in advanced technology nodes due to:

* smaller metal dimensions,
* higher current densities,
* tighter routing constraints.

Traditional EM signoff tools perform detailed physics-based analysis, but these simulations can be computationally expensive.
This project explores how Machine Learning can assist by predicting likely EM violations early in the design flow.

# Machine Learning Objective

## Input Features

The model uses the following wire segment features:

| Feature             | Description           |
| ------------------- | --------------------- |
| width_um            | Wire width            |
| thickness_um        | Wire thickness        |
| current_ma          | Average current       |
| rms_current_ma      | RMS current           |
| peak_current_ma     | Peak current          |
| temperature_c       | Operating temperature |
| via_count           | Number of vias        |
| metal_layer_encoded | Encoded routing layer |
| resistance_ohm      | Wire resistance       |

## Engineered Features

Additional physics-aware features are generated:

| Feature                  | Formula               |
| ------------------------ | --------------------- |
| area                     | width × thickness     |
| current_density          | current / area        |
| current_per_via          | current / via_count   |
| temp_current_interaction | temperature × current |

## Output Label

Binary classification:
* Pass
* Fail

# ML Models Used

The following models were implemented and compared:

| Model                | Purpose                      |
| -------------------- | ---------------------------- |
| Decision Tree        | Interpretable baseline model |
| Random Forest        | Ensemble learning model      |
| XGBoost              | Gradient boosting model      |
| Neural Network (MLP) | Deep learning comparison     |


# Project Structure

```text
ML_Electromigration/

├── data/
│   ├── raw/
│   ├── processed/
│   └── inference/
│
├── models/
│
├── src/
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── inference.py
│
├── requirements.txt
├── requirements-full.txt
└── README.md
```

# Workflow

## 1. Feature Engineering

Raw EM data is transformed into physics-aware engineered features.

```bash
python src/feature_engineering.py
```

Output:

* engineered_em_dataset.csv

## 2. Model Training

Train all ML models.

```bash
python src/model_training.py
```

Trains:
* Decision Tree
* Random Forest
* XGBoost
* Neural Network

Generated artifacts:
* trained `.pkl` model files
* scaler
* label encoder
* test datasets

## 3. Model Evaluation

Evaluate model performance.

```bash
python src/model_evaluation.py
```

Outputs:

* accuracy metrics
* classification reports
* confusion matrices
* feature importance plots

## 4. Batch Inference Pipeline

Run prediction on new EM samples.

```bash
python src/inference.py
```

Input:

* `new_em_samples.csv`

Output:

* `em_predictions.csv`

# Key Engineering Insights

## Current Density Dominates EM

One of the most important engineered features is current density:

```text
Current Density = Current / Area
```

The models learn that:
* higher current density,
* higher temperature,
* fewer vias
increase EM risk.

# Why Explainability Matters
In semiconductor reliability analysis:
* engineers need to understand why a violation is predicted,
* false negatives are dangerous.

Therefore:
* feature importance,
* confusion matrix analysis,
* interpretability
are critical.

# Technologies Used

## Programming Language
* Python

## Data Science Libraries
* pandas
* numpy

## Machine Learning
* scikit-learn
* XGBoost

## Visualization
* matplotlib
* seaborn

# Future Improvements
Possible future extensions include:
* Multi-class EM severity prediction
* EM margin regression
* Automated fix recommendation
* Hyperparameter optimization
* SHAP explainability analysis
* CNN-based layout hotspot detection
* Graph Neural Networks (GNNs) for routing analysis
* Real EM signoff report integration

# Educational Value
This project demonstrates:
* Semiconductor reliability concepts
* Physics-aware ML feature engineering
* Classical ML vs Neural Networks
* Professional ML pipeline organization
* Batch inference workflows
* AI applications in EDA

# Disclaimer
This project is a simplified educational demonstration and does not replace industrial EM signoff tools.

Real EM analysis depends on:
* foundry technology rules,
* detailed extraction,
* process variation,
* current waveform analysis,
* thermal coupling,
* manufacturing constraints.

# License

This project is for educational purposes.
