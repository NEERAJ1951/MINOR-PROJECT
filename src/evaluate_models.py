"""Model evaluation, comparison, and reporting utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"


def compute_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    train_time_sec: float,
) -> dict[str, Any]:
    """Compute full classification metrics including Macro F1 and per-class recall."""
    labels = np.arange(len(class_names))

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    per_class_recall_arr = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class_recall = {
        str(class_names[i]): float(per_class_recall_arr[i]) for i in range(len(class_names))
    }
    present_recalls = [
        per_class_recall[class_names[i]]
        for i in range(len(class_names))
        if np.any(y_true == i)
    ]
    mean_class_recall = float(np.mean(present_recalls)) if present_recalls else 0.0
    min_class_recall = float(np.min(present_recalls)) if present_recalls else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[str(c) for c in class_names],
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision_weighted": precision_w,
        "recall_weighted": recall_w,
        "f1_weighted": f1_w,
        "macro_f1": macro_f1,
        "mean_class_recall": mean_class_recall,
        "min_class_recall": min_class_recall,
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
        "classification_report": report,
        "train_time_sec": float(train_time_sec),
    }


def print_evaluation(result: dict[str, Any]) -> None:
    """Display evaluation metrics, confusion matrix, and classification report."""
    print(f"\n---------- {result['model_name']} ----------")
    print(f"Accuracy            : {result['accuracy'] * 100:.2f}%")
    print(f"Precision (weighted): {result['precision_weighted'] * 100:.2f}%")
    print(f"Recall (weighted)   : {result['recall_weighted'] * 100:.2f}%")
    print(f"F1 Score (weighted) : {result['f1_weighted'] * 100:.2f}%")
    print(f"Macro F1 Score      : {result['macro_f1'] * 100:.2f}%")
    print(f"Mean Class Recall   : {result['mean_class_recall'] * 100:.2f}%")
    print(f"Min Class Recall    : {result['min_class_recall'] * 100:.2f}%")
    print(f"Training Time       : {result['train_time_sec']:.2f} s")

    print("\nPer-Class Recall:")
    for cls_name, rec in result["per_class_recall"].items():
        print(f"  - {cls_name:<25} {rec * 100:.2f}%")

    print("\nClassification Report:")
    print(result["classification_report"])

    print("Confusion Matrix:")
    print(result["confusion_matrix"])


def build_comparison_dataframe(evaluations: list[dict[str, Any]]) -> pd.DataFrame:
    """Build comparison table sorted by Macro F1, mean class recall, and min class recall."""
    rows: list[dict[str, Any]] = []
    for res in evaluations:
        row: dict[str, Any] = {
            "Model": res["model_name"],
            "Accuracy": round(res["accuracy"], 6),
            "Precision": round(res["precision_weighted"], 6),
            "Recall": round(res["recall_weighted"], 6),
            "F1 Score": round(res["f1_weighted"], 6),
            "Macro F1 Score": round(res["macro_f1"], 6),
            "Mean Class Recall": round(res["mean_class_recall"], 6),
            "Min Class Recall": round(res["min_class_recall"], 6),
            "Training Time (s)": round(res["train_time_sec"], 3),
        }
        for cls_name, rec in res["per_class_recall"].items():
            row[f"Recall ({cls_name})"] = round(rec, 6)
        rows.append(row)

    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["Macro F1 Score", "Mean Class Recall", "Min Class Recall", "F1 Score"],
        ascending=False,
    ).reset_index(drop=True)


def select_best_model(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best model by Macro F1 Score, then per-class recall (mean & min)."""
    if not evaluations:
        raise ValueError("No successful model evaluations available to select from.")

    return max(
        evaluations,
        key=lambda r: (
            r["macro_f1"],
            r["mean_class_recall"],
            r["min_class_recall"],
            r["f1_weighted"],
            -r["train_time_sec"],
        ),
    )


def save_confusion_matrix_plot(
    cm: np.ndarray, class_names: list[str], model_name: str, output_path: Path
) -> None:
    """Save a readable confusion matrix PNG image without requiring a GUI display."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(6, min(14, len(class_names) * 1.6 + 2))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"{model_name} - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_text_report(result: dict[str, Any], output_path: Path) -> None:
    """Save classification report and summary metrics to a UTF-8 text file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Model: {result['model_name']}",
        f"Accuracy            : {result['accuracy'] * 100:.2f}%",
        f"Precision (weighted): {result['precision_weighted'] * 100:.2f}%",
        f"Recall (weighted)   : {result['recall_weighted'] * 100:.2f}%",
        f"F1 Score (weighted) : {result['f1_weighted'] * 100:.2f}%",
        f"Macro F1 Score      : {result['macro_f1'] * 100:.2f}%",
        f"Mean Class Recall   : {result['mean_class_recall'] * 100:.2f}%",
        f"Min Class Recall    : {result['min_class_recall'] * 100:.2f}%",
        f"Training Time (s)   : {result['train_time_sec']:.3f}",
        "",
        "Per-Class Recall:",
        *[f"  - {k}: {v * 100:.2f}%" for k, v in result["per_class_recall"].items()],
        "",
        "Classification Report:",
        result["classification_report"],
        "Confusion Matrix:",
        str(result["confusion_matrix"]),
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display saved model evaluation comparison table."
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        default=COMPARISON_CSV,
        help="Path to model_comparison.csv",
    )
    args = parser.parse_args()

    if not args.comparison.is_file():
        raise FileNotFoundError(
            f"Comparison file not found: {args.comparison}\n"
            "Run 'python src/train_models.py' from the project root first."
        )

    df = pd.read_csv(args.comparison)
    print("\n========== SAVED MODEL COMPARISON ==========")
    print(df.to_string(index=False))

    meta_path = MODELS_DIR / "best_model_metadata.pkl"
    if meta_path.is_file():
        meta = joblib.load(meta_path)
        print(f"\nSelected Best Model : {meta.get('best_model_name')}")
        print(f"Macro F1 Score      : {meta.get('macro_f1', 0.0) * 100:.2f}%")
        print(f"Mean Class Recall   : {meta.get('mean_class_recall', 0.0) * 100:.2f}%")
        print(f"Target Column       : {meta.get('target_col')}")


if __name__ == "__main__":
    main()
