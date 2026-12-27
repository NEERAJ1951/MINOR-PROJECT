# Project Overview — AI-Based Cybersecurity Breach Prediction

## Goal
Analyze network traffic flow logs using Machine Learning to detect abnormal/attack traffic, classify attack categories present in the dataset, assign transparent rule-based risk scores and severity levels, and generate actionable security reports and visualizations.

## Scope Completed (ML Pipeline)
1. **Data Validation & Cleaning** (`models/check_dataset.py`, `src/data_preprocessing.py`)
2. **Model Training** (`src/train_models.py`) — Decision Tree, Random Forest, Logistic Regression, XGBoost
3. **Evaluation & Feature Importance** (`src/evaluate_models.py`, `src/phase4_evaluation.py`)
4. **Final Model Selection** (`src/phase6_model_selection.py`) — selects best model by Macro F1 and per-class recall
5. **Prediction & Risk Assessment** (`src/predict.py`, `src/attack_analysis.py`, `src/risk_assessment.py`, `src/phase7_prediction_engine.py`)
6. **Security Analysis & Reporting** (`src/security_analysis.py`)
7. **Visualization & Analytics** (`src/visualization.py`)
8. **Integrated Pipeline** (`src/run_pipeline.py`)
9. **Testing & Validation** (`src/phase11_validation.py`)

## Key Outputs
- **Models**: `models/best_model.pkl`, `decision_tree.pkl`, `random_forest.pkl`, `logistic_regression.pkl`, `xgboost.pkl`, `preprocessor.pkl`, `label_encoder.pkl`
- **Results**: `results/predictions.csv`, `results/model_comparison.csv`, `results/classification_report.txt`, `results/security_summary.json`, `results/attack_analysis.csv`, `results/security_report.txt`, `results/analytics_summary.txt`, `results/final_validation_report.txt`
- **Charts**: `results/visualizations/*.png` (6 charts) and `results/*.png` (Phase 4 evaluation plots)
