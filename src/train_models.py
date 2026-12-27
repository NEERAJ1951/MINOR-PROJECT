"""Train, evaluate, compare, and save 4 ML models for cybersecurity breach prediction."""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import MODELS_DIR, preprocess_and_split
from src.evaluate_models import (
    REPORTS_DIR,
    build_comparison_dataframe,
    compute_metrics,
    print_evaluation,
    save_confusion_matrix_plot,
    save_text_report,
    select_best_model,
)

MODEL_FILES = {
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "XGBoost": "xgboost.pkl",
}


def build_models(num_classes: int) -> dict[str, Any]:
    """Instantiate the four required models with class-imbalance handling."""
    models: dict[str, Any] = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    }

    try:
        from xgboost import XGBClassifier

        xgb_objective = "binary:logistic" if num_classes == 2 else "multi:softprob"
        xgb_eval_metric = "logloss" if num_classes == 2 else "mlogloss"

        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective=xgb_objective,
            eval_metric=xgb_eval_metric,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
    except ImportError as exc:
        print(
            f"\n[ERROR] Could not import xgboost ({exc}). "
            "Install it with 'pip install xgboost'. Continuing with remaining models."
        )

    return models


def train_and_evaluate_all(strict: bool = False) -> None:
    """Execute preprocessing, model training, evaluation, comparison, and artifact saving."""
    data = preprocess_and_split(strict=strict, save_artifacts=True)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    label_encoder = data["label_encoder"]
    feature_names = data["feature_names"]
    target_col = data["target_col"]
    class_names = [str(c) for c in label_encoder.classes_]

    models = build_models(num_classes=len(class_names))
    balanced_sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    print("\n============================================================")
    print("4. MODEL TRAINING & EVALUATION")
    print("============================================================")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    evaluations: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    failures: list[tuple[str, str]] = []

    for model_name, model in models.items():
        print(f"\n[TRAINING] {model_name}...")
        start_time = time.perf_counter()

        try:
            if model_name == "XGBoost":
                model.fit(X_train, y_train, sample_weight=balanced_sample_weights)
            else:
                model.fit(X_train, y_train)

            train_time = time.perf_counter() - start_time
            y_pred = np.asarray(model.predict(X_test), dtype=int)

            eval_result = compute_metrics(
                model_name=model_name,
                y_true=y_test,
                y_pred=y_pred,
                class_names=class_names,
                train_time_sec=train_time,
            )
            print_evaluation(eval_result)

            filename = MODEL_FILES[model_name]
            save_path = MODELS_DIR / filename
            joblib.dump(model, save_path)
            print(f"[SAVED] {model_name} -> {save_path}")

            slug = Path(filename).stem
            save_text_report(eval_result, REPORTS_DIR / f"{slug}_report.txt")
            save_confusion_matrix_plot(
                cm=eval_result["confusion_matrix"],
                class_names=class_names,
                model_name=model_name,
                output_path=REPORTS_DIR / f"{slug}_confusion_matrix.png",
            )

            evaluations.append(eval_result)
            trained_models[model_name] = model

        except MemoryError as exc:
            msg = f"MemoryError during {model_name} training: {exc}"
            print(f"[ERROR] {msg}")
            failures.append((model_name, msg))
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[ERROR] Failed to train {model_name}: {msg}")
            traceback.print_exc(limit=3)
            failures.append((model_name, msg))

    if not evaluations:
        raise RuntimeError(
            "All models failed to train. Review the errors printed above."
        )

    print("\n============================================================")
    print("5. MODEL COMPARISON & BEST MODEL SELECTION")
    print("============================================================")

    comparison_df = build_comparison_dataframe(evaluations)
    print("\n" + comparison_df.to_string(index=False))

    comparison_path = MODELS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    best_result = select_best_model(evaluations)
    best_name = best_result["model_name"]
    best_model = trained_models[best_name]

    best_model_path = MODELS_DIR / "best_model.pkl"
    best_meta_path = MODELS_DIR / "best_model_metadata.pkl"
    joblib.dump(best_model, best_model_path)
    joblib.dump(
        {
            "best_model_name": best_name,
            "best_model_file": MODEL_FILES[best_name],
            "target_col": target_col,
            "feature_names": feature_names,
            "class_names": class_names,
            "accuracy": best_result["accuracy"],
            "macro_f1": best_result["macro_f1"],
            "mean_class_recall": best_result["mean_class_recall"],
            "min_class_recall": best_result["min_class_recall"],
            "per_class_recall": best_result["per_class_recall"],
            "source_paths": [str(p) for p in data["source_paths"]],
        },
        best_meta_path,
    )

    print(f"\nBest Performing Model  : {best_name}")
    print(
        f"Selection Basis        : Macro F1 = {best_result['macro_f1'] * 100:.2f}%, "
        f"Mean Class Recall = {best_result['mean_class_recall'] * 100:.2f}%, "
        f"Min Class Recall = {best_result['min_class_recall'] * 100:.2f}%"
    )
    print(f"Saved model comparison : {comparison_path}")
    print(f"Saved best model       : {best_model_path}")
    print(f"Saved best metadata    : {best_meta_path}")
    print(f"Saved reports/plots in : {REPORTS_DIR}")

    if failures:
        print("\n[WARNING] Some models failed:")
        for failed_name, err in failures:
            print(f"  - {failed_name}: {err}")

    print("\nTRAINING PIPELINE COMPLETED SUCCESSFULLY!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 4 ML models on CIC-IDS2017 dataset."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require dataset/processed/combined_dataset.csv or dataset/raw/*.csv.",
    )
    args = parser.parse_args()
    train_and_evaluate_all(strict=args.strict)


if __name__ == "__main__":
    main()
