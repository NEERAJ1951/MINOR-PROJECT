"""Phase 6: Model Performance Comparison and Final Model Selection.

- Evaluates all available trained models on the exact held-out test dataset.
- Does NOT retrain models and does NOT modify preprocessing, training, backend, or frontend.
- Selects the final best model strictly by Macro F1-score and per-class recall (not accuracy alone).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import (
    LABEL_ENCODER_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    detect_target_column,
    inspect_and_clean_dataframe,
    load_dataset,
)

RESULTS_DIR = ROOT / "results"
COMPARISON_CSV = RESULTS_DIR / "model_comparison.csv"
CONFUSION_PNG = RESULTS_DIR / "confusion_matrix.png"
REPORT_TXT = RESULTS_DIR / "classification_report.txt"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
BEST_META_PATH = MODELS_DIR / "best_model_metadata.pkl"

CANDIDATE_MODELS = [
    ("Decision Tree", "decision_tree.pkl"),
    ("Random Forest", "random_forest.pkl"),
    ("Logistic Regression", "logistic_regression.pkl"),
    ("XGBoost", "xgboost.pkl"),
]


def load_available_models() -> tuple[dict[str, tuple[Any, str]], Any, dict[str, Any]]:
    """Load preprocessor, label encoder, and every available trained model."""
    print("[1/5] Loading saved preprocessing artifacts and trained models...", flush=True)

    for required_path, label in (
        (PREPROCESSOR_PATH, "preprocessor"),
        (LABEL_ENCODER_PATH, "label encoder"),
    ):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required {label} artifact not found: {required_path}\n"
                "Run 'python src/train_models.py' first to generate preprocessing artifacts."
            )

    prep_bundle = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    loaded: dict[str, tuple[Any, str]] = {}
    for model_name, filename in CANDIDATE_MODELS:
        model_path = MODELS_DIR / filename
        if not model_path.is_file():
            print(
                f"  [SKIP] {model_name:<20} — file not found ({model_path})",
                flush=True,
            )
            continue
        try:
            loaded[model_name] = (joblib.load(model_path), filename)
            print(f"  [OK]   {model_name:<20} <- {model_path}", flush=True)
        except Exception as exc:
            print(
                f"  [ERROR] Could not load {model_name} ({model_path}): {type(exc).__name__}: {exc}",
                flush=True,
            )

    if not loaded:
        raise FileNotFoundError(
            f"No valid trained model files could be loaded from {MODELS_DIR}.\n"
            "Ensure at least one trained .pkl file exists and matches your Python/scikit-learn version."
        )

    return loaded, label_encoder, prep_bundle


def load_held_out_test_data(
    prep_bundle: dict[str, Any],
    label_encoder: Any,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str], Path, int]:
    """Recreate the held-out 80:20 test split and transform using saved preprocessor only."""
    print("\n[2/5] Loading held-out test dataset (transform only — no refitting)...", flush=True)

    df, _, source_paths = load_dataset(strict=False)
    target_col = detect_target_column(df)
    X_clean, y_clean, _, _ = inspect_and_clean_dataframe(df, target_col)

    min_class = int(y_clean.value_counts().min())
    stratify_y = y_clean if min_class >= 2 else None
    X_train_df, X_test_df, _, y_test_str = train_test_split(
        X_clean,
        y_clean,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_y,
    )

    train_hashes = set(pd.util.hash_pandas_object(X_train_df, index=False))
    test_hashes = set(pd.util.hash_pandas_object(X_test_df, index=False))
    overlap_count = len(train_hashes & test_hashes)

    feature_names: list[str] = list(prep_bundle["feature_names"])
    pipeline = prep_bundle["pipeline"]

    X_test_aligned = X_test_df.reindex(columns=feature_names)
    X_test = np.asarray(pipeline.transform(X_test_aligned), dtype=np.float32)

    known_classes = set(label_encoder.classes_)
    valid_mask = y_test_str.isin(known_classes)
    if not valid_mask.any():
        raise ValueError("Held-out test set contains no labels known to label_encoder.pkl.")

    X_test = X_test[valid_mask.to_numpy()]
    y_test = label_encoder.transform(y_test_str.loc[valid_mask])
    class_names = [str(c) for c in label_encoder.classes_]

    print(
        f"  [OK] Held-out test shape: {X_test.shape} | Classes: {class_names} | "
        f"Train-test overlap: {overlap_count}",
        flush=True,
    )
    return X_test, y_test, class_names, source_paths[0], overlap_count


def evaluate_models(
    loaded_models: dict[str, tuple[Any, str]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Evaluate every loaded model on the held-out test set."""
    print("\n[3/5] Evaluating available trained models...", flush=True)

    labels = np.arange(len(class_names))
    results: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    for model_name, (model, filename) in loaded_models.items():
        try:
            y_pred = np.asarray(model.predict(X_test), dtype=int)
        except Exception as exc:
            print(f"  [ERROR] Evaluation failed for {model_name}: {type(exc).__name__}: {exc}", flush=True)
            continue

        acc = float(accuracy_score(y_test, y_pred))
        prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        per_class_rec = recall_score(y_test, y_pred, labels=labels, average=None, zero_division=0)
        present_recalls = [float(per_class_rec[i]) for i in labels if np.any(y_test == i)]
        mean_class_rec = float(np.mean(present_recalls)) if present_recalls else 0.0
        min_class_rec = float(np.min(present_recalls)) if present_recalls else 0.0

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        report_text = classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0,
        )

        row: dict[str, Any] = {
            "Model": model_name,
            "Accuracy": round(acc, 6),
            "Precision": round(prec_w, 6),
            "Recall": round(rec_w, 6),
            "Weighted F1": round(f1_w, 6),
            "Macro F1-score": round(macro_f1, 6),
            "Mean Class Recall": round(mean_class_rec, 6),
            "Min Class Recall": round(min_class_rec, 6),
        }
        per_class_dict: dict[str, float] = {}
        for i, cls_name in enumerate(class_names):
            val = float(per_class_rec[i])
            per_class_dict[cls_name] = val
            row[f"Recall ({cls_name})"] = round(val, 6)

        table_rows.append(row)
        results.append(
            {
                "model_name": model_name,
                "filename": filename,
                "model": model,
                "accuracy": acc,
                "precision": prec_w,
                "recall": rec_w,
                "weighted_f1": f1_w,
                "macro_f1": macro_f1,
                "mean_class_recall": mean_class_rec,
                "min_class_recall": min_class_rec,
                "per_class_recall": per_class_dict,
                "cm": cm,
                "report": report_text,
            }
        )
        print(
            f"  [DONE] {model_name:<20} | Acc: {acc*100:6.2f}% | "
            f"Macro F1: {macro_f1*100:6.2f}% | Mean Recall: {mean_class_rec*100:6.2f}% | "
            f"Min Recall: {min_class_rec*100:6.2f}%",
            flush=True,
        )

    if not results:
        raise RuntimeError("Valid comparison could not be completed because all model evaluations failed.")

    comparison_df = pd.DataFrame(table_rows).sort_values(
        by=["Macro F1-score", "Mean Class Recall", "Min Class Recall", "Weighted F1"],
        ascending=False,
    ).reset_index(drop=True)
    return results, comparison_df


def save_confusion_matrix_grid(
    results: list[dict[str, Any]], class_names: list[str], output_path: Path
) -> None:
    """Save a readable heatmap grid of confusion matrices for all evaluated models."""
    count = len(results)
    cols = 2 if count > 1 else 1
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.8 * rows), squeeze=False)

    for idx, res in enumerate(results):
        ax = axes[idx // cols][idx % cols]
        sns.heatmap(
            res["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(
            f"{res['model_name']}\nMacro F1: {res['macro_f1']*100:.2f}% | "
            f"Min Recall: {res['min_class_recall']*100:.2f}%"
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.tick_params(axis="x", rotation=20)
        ax.tick_params(axis="y", rotation=0)

    for empty_idx in range(count, rows * cols):
        axes[empty_idx // cols][empty_idx % cols].axis("off")

    fig.suptitle("Phase 6 — Confusion Matrices (Held-Out Test Set)", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_classification_report_txt(
    comparison_df: pd.DataFrame,
    results: list[dict[str, Any]],
    best_res: dict[str, Any],
    dataset_path: Path,
    overlap_count: int,
    test_count: int,
    output_path: Path,
) -> None:
    """Save combined comparison table, selection rationale, and full classification reports."""
    lines = [
        "============================================================",
        "PHASE 6: MODEL PERFORMANCE COMPARISON & FINAL SELECTION",
        "============================================================",
        f"Dataset Source        : {dataset_path}",
        f"Held-Out Test Records : {test_count:,}",
        f"Train-Test Overlap    : {overlap_count}",
        "Selection Criterion   : Macro F1-score, then Mean & Min Per-Class Recall (NOT accuracy alone)",
        "",
        "MODEL COMPARISON TABLE:",
        comparison_df.to_string(index=False),
        "",
        f"SELECTED BEST MODEL   : {best_res['model_name']} ({best_res['filename']})",
        f"  Macro F1-score      : {best_res['macro_f1']*100:.2f}%",
        f"  Mean Class Recall   : {best_res['mean_class_recall']*100:.2f}%",
        f"  Min Class Recall    : {best_res['min_class_recall']*100:.2f}%",
        f"  Accuracy            : {best_res['accuracy']*100:.2f}%",
        "",
        "DETAILED CLASSIFICATION REPORTS & CONFUSION MATRICES:",
    ]
    for res in results:
        lines.extend(
            [
                "",
                f"---------- {res['model_name']} ----------",
                res["report"].rstrip(),
                "Confusion Matrix:",
                str(res["cm"]),
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        loaded_models, label_encoder, prep_bundle = load_available_models()
        X_test, y_test, class_names, dataset_path, overlap_count = load_held_out_test_data(
            prep_bundle, label_encoder
        )
        results, comparison_df = evaluate_models(loaded_models, X_test, y_test, class_names)

        print("\n[4/5] Model Comparison Table (sorted by Macro F1 & per-class recall):", flush=True)
        print("\n" + comparison_df.to_string(index=False), flush=True)

        # Select strictly by Macro F1-score and per-class recall (NOT accuracy alone).
        best_res = max(
            results,
            key=lambda r: (
                r["macro_f1"],
                r["mean_class_recall"],
                r["min_class_recall"],
                r["weighted_f1"],
            ),
        )
        print(f"\nSelected Best Model: {best_res['model_name']}", flush=True)
        print(
            f"  Basis: Macro F1 = {best_res['macro_f1']*100:.2f}%, "
            f"Mean Class Recall = {best_res['mean_class_recall']*100:.2f}%, "
            f"Min Class Recall = {best_res['min_class_recall']*100:.2f}% "
            f"(Accuracy = {best_res['accuracy']*100:.2f}%)",
            flush=True,
        )

        # Save outputs only after valid comparison succeeds.
        print("\n[5/5] Saving Phase 6 outputs and selected best model...", flush=True)
        comparison_df.to_csv(COMPARISON_CSV, index=False)
        save_confusion_matrix_grid(results, class_names, CONFUSION_PNG)
        save_classification_report_txt(
            comparison_df=comparison_df,
            results=results,
            best_res=best_res,
            dataset_path=dataset_path,
            overlap_count=overlap_count,
            test_count=len(y_test),
            output_path=REPORT_TXT,
        )

        joblib.dump(best_res["model"], BEST_MODEL_PATH)
        existing_meta = joblib.load(BEST_META_PATH) if BEST_META_PATH.is_file() else {}
        existing_meta.update(
            {
                "best_model_name": best_res["model_name"],
                "best_model_file": best_res["filename"],
                "accuracy": best_res["accuracy"],
                "macro_f1": best_res["macro_f1"],
                "mean_class_recall": best_res["mean_class_recall"],
                "min_class_recall": best_res["min_class_recall"],
                "per_class_recall": best_res["per_class_recall"],
                "class_names": class_names,
                "feature_names": list(prep_bundle["feature_names"]),
                "target_col": prep_bundle.get("target_col", "Label"),
            }
        )
        joblib.dump(existing_meta, BEST_META_PATH)

        for out_path in (COMPARISON_CSV, CONFUSION_PNG, REPORT_TXT, BEST_MODEL_PATH):
            print(f"  [SAVED] {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)

        print("\nPHASE 6 COMPLETED SUCCESSFULLY!", flush=True)

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[UNEXPECTED ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if "__cinit__" in str(exc) or "InconsistentVersionWarning" in str(exc):
            print(
                "[HINT] Saved model pickle version does not match your current scikit-learn. "
                "Use .\\venv\\Scripts\\python.exe consistently.",
                file=sys.stderr,
                flush=True,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
