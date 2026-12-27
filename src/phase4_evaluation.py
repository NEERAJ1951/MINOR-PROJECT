"""Phase 4: Model Evaluation, Attack Detection Testing, Feature Importance & Visualization.

Strictly ML-only module: does not touch backend, frontend, API, database, or login code.
Reuses the saved leak-free preprocessor and label encoder without refitting on test data.
"""

from __future__ import annotations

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
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
BEST_META_PATH = MODELS_DIR / "best_model_metadata.pkl"

MODEL_SPECS = [
    ("Decision Tree", "decision_tree.pkl"),
    ("Random Forest", "random_forest.pkl"),
    ("Logistic Regression", "logistic_regression.pkl"),
    ("XGBoost", "xgboost.pkl"),
]

sns.set_theme(style="whitegrid", context="notebook")


def is_benign_label(label: str) -> bool:
    norm = str(label).strip().lower()
    return norm == "benign" or norm.startswith("normal")


def load_trained_models() -> tuple[dict[str, Any], Any, dict[str, Any], Any, dict[str, Any]]:
    """Load all four trained models, label encoder, saved preprocessor, and best model."""
    print("\n============================================================")
    print("TASK 1A: LOADING TRAINED MODELS & PREPROCESSING ARTIFACTS")
    print("============================================================")

    for req_path in (PREPROCESSOR_PATH, LABEL_ENCODER_PATH, BEST_MODEL_PATH):
        if not req_path.is_file():
            raise FileNotFoundError(
                f"Required artifact missing: {req_path}. Run src/train_models.py first."
            )

    prep_bundle = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    best_model = joblib.load(BEST_MODEL_PATH)
    best_meta = joblib.load(BEST_META_PATH) if BEST_META_PATH.is_file() else {}

    loaded_models: dict[str, Any] = {}
    for model_name, filename in MODEL_SPECS:
        path = MODELS_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Trained model file not found: {path}")
        loaded_models[model_name] = joblib.load(path)
        print(f"  [OK] Loaded {model_name:<20} <- {path}")

    print(f"  [OK] Loaded Best Model          <- {BEST_MODEL_PATH} ({best_meta.get('best_model_name')})")
    print(f"  [OK] Loaded Preprocessor        <- {PREPROCESSOR_PATH}")
    print(f"  [OK] Loaded Label Encoder       <- {LABEL_ENCODER_PATH}")
    return loaded_models, label_encoder, prep_bundle, best_model, best_meta


def recreate_held_out_split(
    prep_bundle: dict[str, Any],
    label_encoder: Any,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Recreate the exact 80:20 held-out test split and verify zero train-test overlap."""
    df, _, source_paths = load_dataset(strict=False)
    target_col = detect_target_column(df)
    X_clean, y_clean, _, _ = inspect_and_clean_dataframe(df, target_col)

    min_class = int(y_clean.value_counts().min())
    stratify_y = y_clean if min_class >= 2 else None

    X_train_df, X_test_df, y_train_str, y_test_str = train_test_split(
        X_clean,
        y_clean,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_y,
    )

    # Leakage verification: check exact row hash overlap between train and test splits.
    train_hashes = set(pd.util.hash_pandas_object(X_train_df, index=False))
    test_hashes = set(pd.util.hash_pandas_object(X_test_df, index=False))
    overlap_count = len(train_hashes & test_hashes)

    print("\n============================================================")
    print("DATA LEAKAGE VERIFICATION")
    print("============================================================")
    print(f"Train rows                  : {len(X_train_df):,}")
    print(f"Test rows                   : {len(X_test_df):,}")
    print(f"Identical row overlap       : {overlap_count}")
    if overlap_count > 0:
        print(
            "[WARNING] Duplicate feature rows with differing labels exist across "
            "train/test splits; inspect dataset labeling."
        )
    else:
        print("[OK] Zero feature-row overlap between training and test sets.")

    feature_names: list[str] = list(prep_bundle["feature_names"])
    pipeline = prep_bundle["pipeline"]

    X_test_aligned = X_test_df.reindex(columns=feature_names)
    # Transform ONLY — never call fit() or fit_transform() on test data!
    X_test = np.asarray(pipeline.transform(X_test_aligned), dtype=np.float32)

    known_classes = set(label_encoder.classes_)
    valid_mask = y_test_str.isin(known_classes)
    X_test = X_test[valid_mask.to_numpy()]
    X_test_raw = X_test_df.loc[valid_mask].reset_index(drop=True)
    y_test_str = y_test_str.loc[valid_mask].reset_index(drop=True)
    y_test = label_encoder.transform(y_test_str)

    return {
        "X_test": X_test,
        "X_test_raw": X_test_raw,
        "y_test": y_test,
        "y_test_str": y_test_str,
        "y_full_str": y_clean,
        "feature_names": feature_names,
        "target_col": target_col,
        "source_paths": source_paths,
        "overlap_count": overlap_count,
    }


def evaluate_all_models(
    models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Evaluate all four models on the held-out test split."""
    print("\n============================================================")
    print("TASK 1B: MODEL EVALUATION ON HELD-OUT TEST DATASET")
    print("============================================================")

    labels = np.arange(len(class_names))
    results: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []

    for model_name, model in models.items():
        y_pred = np.asarray(model.predict(X_test), dtype=int)

        acc = float(accuracy_score(y_test, y_pred))
        prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        prec_m = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_m = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        per_class_rec = recall_score(y_test, y_pred, labels=labels, average=None, zero_division=0)
        present_rec = [float(per_class_rec[i]) for i in labels if np.any(y_test == i)]
        mean_class_rec = float(np.mean(present_rec)) if present_rec else 0.0
        min_class_rec = float(np.min(present_rec)) if present_rec else 0.0

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        report_text = classification_report(
            y_test, y_pred, labels=labels, target_names=class_names, zero_division=0
        )
        report_dict = classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        )

        print(f"\n---------- {model_name} ----------")
        print(f"Accuracy            : {acc * 100:.2f}%")
        print(f"Precision (weighted): {prec_w * 100:.2f}%")
        print(f"Recall (weighted)   : {rec_w * 100:.2f}%")
        print(f"F1 Score (weighted) : {f1_w * 100:.2f}%")
        print(f"Macro F1 Score      : {macro_f1 * 100:.2f}%")
        print(f"Mean Class Recall   : {mean_class_rec * 100:.2f}%")
        print(f"Min Class Recall    : {min_class_rec * 100:.2f}%")
        print("\nClassification Report:")
        print(report_text)
        print("Confusion Matrix:")
        print(cm)

        row: dict[str, Any] = {
            "Model": model_name,
            "Accuracy": round(acc, 6),
            "Precision (Weighted)": round(prec_w, 6),
            "Recall (Weighted)": round(rec_w, 6),
            "F1 Score (Weighted)": round(f1_w, 6),
            "Precision (Macro)": round(prec_m, 6),
            "Recall (Macro)": round(rec_m, 6),
            "Macro F1 Score": round(macro_f1, 6),
            "Mean Class Recall": round(mean_class_rec, 6),
            "Min Class Recall": round(min_class_rec, 6),
        }
        for i, cls_name in enumerate(class_names):
            row[f"Recall ({cls_name})"] = round(float(per_class_rec[i]), 6)
        eval_rows.append(row)

        for label_key, metrics in report_dict.items():
            if isinstance(metrics, dict):
                report_rows.append(
                    {
                        "Model": model_name,
                        "Class": label_key,
                        "Precision": round(float(metrics.get("precision", 0.0)), 6),
                        "Recall": round(float(metrics.get("recall", 0.0)), 6),
                        "F1-Score": round(float(metrics.get("f1-score", 0.0)), 6),
                        "Support": int(metrics.get("support", 0)),
                    }
                )
            else:
                report_rows.append(
                    {
                        "Model": model_name,
                        "Class": label_key,
                        "Precision": round(float(metrics), 6),
                        "Recall": round(float(metrics), 6),
                        "F1-Score": round(float(metrics), 6),
                        "Support": int(len(y_test)),
                    }
                )

        results.append(
            {
                "model_name": model_name,
                "accuracy": acc,
                "precision_w": prec_w,
                "recall_w": rec_w,
                "f1_w": f1_w,
                "macro_f1": macro_f1,
                "mean_class_recall": mean_class_rec,
                "min_class_recall": min_class_rec,
                "cm": cm,
            }
        )

    eval_df = pd.DataFrame(eval_rows).sort_values(
        by=["Macro F1 Score", "Mean Class Recall", "Min Class Recall", "F1 Score (Weighted)"],
        ascending=False,
    ).reset_index(drop=True)
    report_df = pd.DataFrame(report_rows)
    return results, eval_df, report_df


def run_attack_detection_tests(
    best_model: Any,
    best_model_name: str,
    label_encoder: Any,
    X_test: np.ndarray,
    y_test_str: pd.Series,
    X_test_raw: pd.DataFrame,
) -> None:
    """Test the best model on real held-out test records across all actual categories."""
    print("\n============================================================")
    print(f"TASK 2: ATTACK DETECTION TESTING ({best_model_name})")
    print("============================================================")

    actual_categories = sorted(y_test_str.unique().tolist())
    print(f"Actual categories present in test set: {actual_categories}")

    sample_indices: list[int] = []
    for cat in actual_categories:
        idxs = y_test_str.index[y_test_str == cat].tolist()
        # Pick up to 3 real held-out records per available class.
        sample_indices.extend(idxs[:3])

    X_sub = X_test[sample_indices]
    pred_idx = np.asarray(best_model.predict(X_sub), dtype=int)
    pred_labels = label_encoder.inverse_transform(pred_idx)
    probs = best_model.predict_proba(X_sub) if hasattr(best_model, "predict_proba") else None

    correct = 0
    for pos, row_i in enumerate(sample_indices):
        actual = str(y_test_str.iloc[row_i])
        predicted = str(pred_labels[pos])
        status = "Normal" if is_benign_label(predicted) else "Attack"
        conf = float(np.max(probs[pos])) * 100.0 if probs is not None else float("nan")
        dst_port = (
            X_test_raw.iloc[row_i]["Destination Port"]
            if "Destination Port" in X_test_raw.columns
            else "N/A"
        )
        matched = actual == predicted
        if matched:
            correct += 1
        print(
            f"  Test Record #{row_i:<4} | Dst Port: {str(dst_port):<6} | "
            f"Actual: {actual:<16} | Predicted: {predicted:<16} ({status:<6}) | "
            f"Confidence: {conf:6.2f}% | Match: {'YES' if matched else 'NO'}"
        )

    print(f"\nSample Test Records Matched: {correct}/{len(sample_indices)}")


def plot_confusion_matrices(
    results: list[dict[str, Any]], class_names: list[str], output_path: Path
) -> None:
    """Save 2x2 confusion matrix heatmap figure for all four models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, res in zip(axes.flat, results):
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
            f"{res['model_name']}\nAcc: {res['accuracy']*100:.2f}% | Macro F1: {res['macro_f1']*100:.2f}%"
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.tick_params(axis="x", rotation=20)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Confusion Matrices — All 4 ML Models (Held-Out Test Set)", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_model_comparison(eval_df: pd.DataFrame, output_path: Path) -> None:
    """Save model Accuracy/Macro F1 and Precision/Recall comparison charts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    models = eval_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.36

    # Panel 1: Accuracy vs Macro F1
    b1 = ax1.bar(x - width / 2, eval_df["Accuracy"] * 100, width, label="Accuracy (%)", color="#2563eb")
    b2 = ax1.bar(
        x + width / 2, eval_df["Macro F1 Score"] * 100, width, label="Macro F1 (%)", color="#10b981"
    )
    ax1.set_title("Model Accuracy vs Macro F1 Comparison")
    ax1.set_ylabel("Score (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15)
    ax1.set_ylim(0, 112)
    ax1.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8)

    # Panel 2: Precision vs Recall (Weighted)
    p1 = ax2.bar(
        x - width / 2,
        eval_df["Precision (Weighted)"] * 100,
        width,
        label="Precision (Weighted %)",
        color="#f59e0b",
    )
    p2 = ax2.bar(
        x + width / 2,
        eval_df["Recall (Weighted)"] * 100,
        width,
        label="Recall (Weighted %)",
        color="#8b5cf6",
    )
    ax2.set_title("Model Precision vs Recall Comparison")
    ax2.set_ylabel("Score (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15)
    ax2.set_ylim(0, 112)
    ax2.legend()
    for bars in (p1, p2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8)

    fig.suptitle("Phase 4 — ML Model Comparison (Held-Out Test Set)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_feature_importance(
    models: dict[str, Any],
    feature_names: list[str],
    output_path: Path,
    top_n: int = 15,
) -> None:
    """Compute and plot Top-N feature importances for Random Forest and XGBoost."""
    print("\n============================================================")
    print("TASK 4: FEATURE IMPORTANCE (RANDOM FOREST & XGBOOST)")
    print("============================================================")

    targets = [("Random Forest", "#0ea5e9"), ("XGBoost", "#f97316")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    for ax, (name, color) in zip(axes, targets):
        model = models.get(name)
        if model is None or not hasattr(model, "feature_importances_"):
            ax.set_title(f"{name}: feature_importances_ unavailable")
            ax.axis("off")
            continue

        importances = np.asarray(model.feature_importances_, dtype=float)
        imp_df = (
            pd.DataFrame({"Feature": feature_names, "Importance": importances})
            .sort_values(by="Importance", ascending=False)
            .head(top_n)
        )

        print(f"\nTop {top_n} Important Features — {name}:")
        for _, row in imp_df.iterrows():
            print(f"  - {row['Feature']:<32} {row['Importance']:.5f}")

        plot_df = imp_df.iloc[::-1]
        ax.barh(plot_df["Feature"], plot_df["Importance"], color=color)
        ax.set_title(f"Top {top_n} Features — {name}")
        ax.set_xlabel("Importance Score")

    fig.suptitle("Network Traffic Feature Importance Analysis", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_attack_distribution(
    y_full_str: pd.Series, y_test_str: pd.Series, output_path: Path
) -> None:
    """Plot actual attack category distribution for full dataset and test split."""
    full_counts = y_full_str.value_counts()
    test_counts = y_test_str.value_counts().reindex(full_counts.index, fill_value=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Full dataset (log scale so rare attacks remain clearly visible)
    bars1 = ax1.bar(full_counts.index.astype(str), full_counts.values, color="#3b82f6")
    ax1.set_yscale("log")
    ax1.set_title("Full Dataset Distribution (log scale)")
    ax1.set_ylabel("Record Count (log scale)")
    ax1.tick_params(axis="x", rotation=20)
    total_full = max(1, int(full_counts.sum()))
    for bar, cnt in zip(bars1, full_counts.values):
        pct = cnt / total_full * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            cnt * 1.18,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            fontsize=8.5,
        )
    ax1.set_ylim(0.5, max(full_counts.values) * 4)

    # Held-out test split (log scale)
    bars2 = ax2.bar(test_counts.index.astype(str), test_counts.values, color="#14b8a6")
    ax2.set_yscale("log")
    ax2.set_title("Held-Out Test Split Distribution (log scale)")
    ax2.set_ylabel("Record Count (log scale)")
    ax2.tick_params(axis="x", rotation=20)
    total_test = max(1, int(test_counts.sum()))
    for bar, cnt in zip(bars2, test_counts.values):
        pct = cnt / total_test * 100
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            max(cnt, 0.5) * 1.18,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            fontsize=8.5,
        )
    ax2.set_ylim(0.5, max(test_counts.values) * 4)

    fig.suptitle("Actual Attack Category Distribution (CIC-IDS2017 Dataset)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models, label_encoder, prep_bundle, best_model, _ = load_trained_models()
    split_data = recreate_held_out_split(prep_bundle, label_encoder)
    class_names = [str(c) for c in label_encoder.classes_]

    results, eval_df, report_df = evaluate_all_models(
        models=models,
        X_test=split_data["X_test"],
        y_test=split_data["y_test"],
        class_names=class_names,
    )

    print("\n============================================================")
    print("TASK 3: MODEL COMPARISON & BEST MODEL SELECTION")
    print("============================================================")
    print("\n" + eval_df.to_string(index=False))

    best_row = eval_df.iloc[0]
    selected_best_name = str(best_row["Model"])
    print(f"\nSelected Best Model : {selected_best_name}")
    print(
        f"Selection Basis     : Macro F1 = {best_row['Macro F1 Score']*100:.2f}%, "
        f"Mean Class Recall = {best_row['Mean Class Recall']*100:.2f}%, "
        f"Min Class Recall = {best_row['Min Class Recall']*100:.2f}%"
    )

    run_attack_detection_tests(
        best_model=models[selected_best_name],
        best_model_name=selected_best_name,
        label_encoder=label_encoder,
        X_test=split_data["X_test"],
        y_test_str=split_data["y_test_str"],
        X_test_raw=split_data["X_test_raw"],
    )

    # Save CSV outputs
    eval_csv_path = RESULTS_DIR / "model_evaluation.csv"
    report_csv_path = RESULTS_DIR / "classification_report.csv"
    eval_df.to_csv(eval_csv_path, index=False)
    report_df.to_csv(report_csv_path, index=False)

    # Generate all required charts
    cm_png_path = RESULTS_DIR / "confusion_matrix.png"
    comp_png_path = RESULTS_DIR / "model_comparison.png"
    fi_png_path = RESULTS_DIR / "feature_importance.png"
    dist_png_path = RESULTS_DIR / "attack_distribution.png"

    plot_confusion_matrices(results, class_names, cm_png_path)
    plot_model_comparison(eval_df, comp_png_path)
    plot_feature_importance(models, split_data["feature_names"], fi_png_path, top_n=15)
    plot_attack_distribution(split_data["y_full_str"], split_data["y_test_str"], dist_png_path)

    print("\n============================================================")
    print("TASK 6: SAVED PHASE 4 OUTPUTS")
    print("============================================================")
    for out in (
        eval_csv_path,
        report_csv_path,
        cm_png_path,
        comp_png_path,
        fi_png_path,
        dist_png_path,
    ):
        print(f"  [SAVED] {out} ({out.stat().st_size:,} bytes)")

    print("\nPHASE 4 EVALUATION & ATTACK DETECTION TESTING COMPLETED!")


if __name__ == "__main__":
    main()
