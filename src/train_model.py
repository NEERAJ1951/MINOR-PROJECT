from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# ===============================
# 1. PROJECT PATHS
# ===============================

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "cleaned_data.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "cybersecurity_model.pkl"
FEATURES_PATH = MODELS_DIR / "features.pkl"


def resolve_target_column(columns: list[str]) -> str:
    """Use Label if present; otherwise use verified Attack Type column."""
    if "Label" in columns:
        return "Label"
    if "Attack Type" in columns:
        print(
            "Note: 'Label' column not found; using verified target column 'Attack Type'."
        )
        return "Attack Type"
    raise ValueError(
        "Neither 'Label' nor 'Attack Type' column was found in cleaned_data.csv. "
        f"Available columns: {columns}"
    )


def main() -> None:
    # ===============================
    # 2. LOAD CLEANED DATASET
    # ===============================
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at: {DATASET_PATH}\n"
            "Run 'python models/check_dataset.py' from the project root first."
        )

    print(f"Loading Cleaned Dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    df.columns = df.columns.str.strip()

    print("Dataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)

    # ===============================
    # 3. TARGET COLUMN CHECK
    # ===============================
    target_col = resolve_target_column(df.columns.tolist())

    # ===============================
    # 4. DEFENSIVE CLEANING
    # ===============================
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df.drop_duplicates()

    print("Verified Clean Dataset Shape:", df.shape)

    # ===============================
    # 5. FEATURES AND TARGET
    # ===============================
    X = df.drop(columns=[target_col]).select_dtypes(include=["number"])
    X = X.astype(np.float32)
    y = df[target_col].astype(str).str.strip()

    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns found in dataset.")

    class_counts = y.value_counts()
    print("Total Features:", X.shape[1])
    print(f"\nTarget Column: '{target_col}'")
    print("Attack Classes:")
    print(class_counts)

    if len(class_counts) < 2:
        raise ValueError(
            f"At least 2 target classes are required for training, found {len(class_counts)}."
        )

    min_class_count = int(class_counts.min())
    if min_class_count < 10:
        print(
            f"\nWarning: Rare class detected (minimum count = {min_class_count}). "
            "Metrics for rare classes will be based on very few samples."
        )

    # ===============================
    # 6. TRAIN TEST SPLIT
    # ===============================
    print("\nSplitting Dataset...")
    stratify_target = y if min_class_count >= 2 else None
    if stratify_target is None:
        print(
            "Warning: A class has fewer than 2 samples; proceeding without stratification."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify_target,
    )

    print("Training Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    # ===============================
    # 7. MODEL TRAINING
    # ===============================
    print("\nTraining Random Forest Model...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    print("Model Training Completed!")

    # ===============================
    # 8. MODEL EVALUATION
    # ===============================
    print("\nTesting Model...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    labels = sorted(y.unique().tolist())

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    print("Confusion Matrix (rows=true, cols=pred):")
    print("Labels:", labels)
    print(confusion_matrix(y_test, y_pred, labels=labels))

    # ===============================
    # 9. SAVE MODEL
    # ===============================
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(list(X.columns), FEATURES_PATH)

    print("\nModel Saved Successfully!")
    print(f"Model Location: {MODEL_PATH}")
    print(f"Features Location: {FEATURES_PATH}")


if __name__ == "__main__":
    main()
