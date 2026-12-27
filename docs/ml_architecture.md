# ML Architecture

## End-to-End Flow
```
Actual CSV Dataset (dataset/processed/combined_dataset.csv -> dataset/raw/*.csv -> dataset/cleaned_data.csv)
        │
        ▼
src/data_preprocessing.py
  • Strip headers, validate target column (Label / Attack Type)
  • Remove duplicates and identifier columns (IPs, Flow ID, Timestamp)
  • Replace ±inf with NaN, 80:20 stratified split (random_state=42)
  • Fit SimpleImputer(median) + StandardScaler + LabelEncoder ONLY on training split
  • Save models/preprocessor.pkl & models/label_encoder.pkl
        │
        ▼
src/train_models.py
  • Train Decision Tree, Random Forest, Logistic Regression, XGBoost
  • Balanced class weighting / balanced sample weights
  • Save models/*.pkl + reports/*
        │
        ▼
src/phase6_model_selection.py
  • Evaluate all available trained models on held-out test split (transform only)
  • Rank by Macro F1-score, mean class recall, min class recall, weighted F1
  • Save models/best_model.pkl + results/model_comparison.csv
        │
        ▼
src/phase7_prediction_engine.py (+ src/predict.py, src/risk_assessment.py, src/attack_analysis.py)
  • Batch prediction (no target label in features)
  • Classify into Normal / Suspicious / Attack
  • Deterministic rule-based Risk Score (0–100) and Severity
  • Save results/predictions.csv
        │
        ▼
src/security_analysis.py  ──►  results/security_summary.json, attack_analysis.csv, security_report.txt
        │
        ▼
src/visualization.py      ──►  results/visualizations/*.png, analytics_summary.txt
```

## Orchestrator
`src/run_pipeline.py` runs stages 1–10 in sequence without retraining, preserving up-to-date outputs unless `--force` is passed.

## Leakage Prevention
- Duplicate rows are removed before splitting.
- Imputer, scaler, all-NaN column drop, and `LabelEncoder` are fitted **only** on `X_train`/`y_train`.
- Target columns (`Label` / `Attack Type`) are explicitly asserted absent from `feature_names`.
- Exact row hash overlap between train and test splits is verified (`0` overlap).
