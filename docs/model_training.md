# Model Training

## Environment
- **Python interpreter**: `.\venv\Scripts\python.exe` (keep consistent across training and loading so `scikit-learn` pickle versions match)
- **Libraries**: `pandas`, `numpy`, `scikit-learn==1.10.0`, `xgboost==3.5.0`, `joblib`, `matplotlib`, `seaborn`

## Models Trained (`src/train_models.py`)
1. **Decision Tree Classifier** — `max_depth=20`, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`
2. **Random Forest Classifier** — `n_estimators=150`, `max_depth=20`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`, `random_state=42`, `n_jobs=-1`
3. **Logistic Regression** — `max_iter=1000`, `class_weight="balanced"`, `random_state=42`
4. **XGBoost Classifier** — `n_estimators=150`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, dynamic objective (`binary:logistic` for 2 classes / `multi:softprob` for 3+), `sample_weight=compute_sample_weight("balanced", y_train)`

## Saved Artifacts (`models/`)
- `decision_tree.pkl`, `random_forest.pkl`, `logistic_regression.pkl`, `xgboost.pkl`
- `preprocessor.pkl` (`SimpleImputer` + `StandardScaler` + `feature_names` + `target_col`)
- `label_encoder.pkl`
- `best_model.pkl` & `best_model_metadata.pkl`
- `model_comparison.csv`

## Command to Train (only when dataset changes)
```powershell
.\venv\Scripts\python.exe src\train_models.py
```
