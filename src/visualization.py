"""Phase 9: Security Data Visualization and Analytics.

- Reads actual saved prediction and evaluation files from results/.
- Uses Matplotlib (non-interactive Agg backend) to generate all 6 charts.
- Does NOT retrain models, does NOT modify existing ML modules, does NOT generate fake data.
- Saves charts in results/visualizations/ and summary in results/analytics_summary.txt.
"""

from __future__ import annotations

import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
VIZ_DIR = RESULTS_DIR / "visualizations"

PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
ATTACK_ANALYSIS_CSV = RESULTS_DIR / "attack_analysis.csv"
MODEL_COMPARISON_CSV = RESULTS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORT_TXT = RESULTS_DIR / "classification_report.txt"
ANALYTICS_SUMMARY_TXT = RESULTS_DIR / "analytics_summary.txt"


def _load_validated_csv(path: Path, required_cols: list[str]) -> pd.DataFrame:
    """Safely load a CSV, validate it is non-empty, and verify required columns exist."""
    if not path.is_file():
        raise FileNotFoundError(f"Required result file not found: {path}")

    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Result file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV format in {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Result file contains 0 rows: {path}")

    df.columns = df.columns.astype(str).str.strip()
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) in {path}: {missing}. "
            f"Found columns: {df.columns.tolist()}"
        )
    return df


def plot_attack_distribution_pie(pred_df: pd.DataFrame, output_path: Path) -> dict[str, int]:
    """Chart 1: Attack Distribution Pie Chart (Normal, Suspicious, Attack)."""
    order = ["Normal", "Suspicious", "Attack"]
    colors = ["#22c55e", "#f59e0b", "#ef4444"]
    counts = {
        label: int((pred_df["Predicted Class"].astype(str).str.strip() == label).sum())
        for label in order
    }
    total = max(1, sum(counts.values()))

    nonzero_labels = [k for k in order if counts[k] > 0]
    nonzero_values = [counts[k] for k in nonzero_labels]
    nonzero_colors = [colors[order.index(k)] for k in nonzero_labels]

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, _ = ax.pie(
        nonzero_values,
        colors=nonzero_colors,
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.2},
    )
    legend_labels = [
        f"{lbl}: {counts[lbl]:,} ({counts[lbl] / total * 100:.2f}%)"
        for lbl in order
    ]
    ax.legend(
        wedges + [plt.Line2D([0], [0], color="none")] * (len(order) - len(wedges)),
        legend_labels,
        title="Traffic Classification",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    ax.set_title("Attack Distribution (Normal vs Suspicious vs Attack)", fontsize=13, pad=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return counts


def plot_risk_level_bar(pred_df: pd.DataFrame, output_path: Path) -> dict[str, int]:
    """Chart 2: Risk Level Bar Chart (Low, Medium, High, Critical)."""
    order = ["Low", "Medium", "High", "Critical"]
    colors = ["#22c55e", "#eab308", "#f97316", "#ef4444"]
    sev_series = pred_df["Severity"].astype(str).str.strip().str.title()
    counts = {lvl: int((sev_series == lvl).sum()) for lvl in order}
    total = max(1, len(pred_df))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars = ax.bar(order, [counts[k] for k in order], color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_title("Risk Level Distribution", fontsize=13, pad=12)
    ax.set_xlabel("Severity Level")
    ax.set_ylabel("Number of Records")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    max_val = max(counts.values()) if counts else 1
    ax.set_ylim(0, max(10, max_val * 1.18))
    for bar, lvl in zip(bars, order):
        cnt = counts[lvl]
        pct = cnt / total * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + max_val * 0.02,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return counts


def plot_attack_category_distribution(
    attack_df: pd.DataFrame, output_path: Path
) -> list[tuple[str, int]]:
    """Chart 3: Attack Category Distribution Chart (log scale for rare-class visibility)."""
    df_sorted = attack_df.sort_values(by="Number of Detected Records", ascending=False)
    categories = df_sorted["Attack Category"].astype(str).tolist()
    counts = df_sorted["Number of Detected Records"].astype(int).tolist()
    total = max(1, sum(counts))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(categories, counts, color="#3b82f6", edgecolor="#1e293b", linewidth=0.6)
    if max(counts) > 0 and min(c for c in counts if c > 0) < max(counts) / 20:
        ax.set_yscale("log")
        ax.set_ylabel("Number of Records (log scale)")
        ax.set_ylim(0.5, max(counts) * 5)
        for bar, cnt in zip(bars, counts):
            pct = cnt / total * 100.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(cnt, 0.5) * 1.2,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        ax.set_ylabel("Number of Records")
        ax.set_ylim(0, max(1, max(counts) * 1.2))
        for bar, cnt in zip(bars, counts):
            pct = cnt / total * 100.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                cnt + max(counts) * 0.02,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title("Attack Category Distribution (Actual Detected Labels)", fontsize=13, pad=12)
    ax.set_xlabel("Attack Category")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return list(zip(categories, counts))


def plot_model_performance_comparison(comp_df: pd.DataFrame, output_path: Path) -> None:
    """Chart 4: Model Performance Comparison (Accuracy, Precision, Recall, Macro F1-score)."""
    metrics = [
        ("Accuracy", "#2563eb"),
        ("Precision", "#f59e0b"),
        ("Recall", "#8b5cf6"),
        ("Macro F1-score", "#10b981"),
    ]
    models = comp_df["Model"].astype(str).tolist()
    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11.5, 6))
    for i, (col, color) in enumerate(metrics):
        vals = pd.to_numeric(comp_df[col], errors="coerce").fillna(0.0).to_numpy() * 100.0
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=col, color=color, edgecolor="#1e293b", linewidth=0.4)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    ax.set_title("Model Performance Comparison (Held-Out Test Evaluation)", fontsize=13, pad=12)
    ax.set_xlabel("ML Model")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", ncol=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_risk_score_histogram(pred_df: pd.DataFrame, output_path: Path) -> dict[str, float]:
    """Chart 5: Risk Score Distribution Histogram (0-100)."""
    scores = pd.to_numeric(pred_df["Risk Score"], errors="coerce").dropna()
    if scores.empty:
        raise ValueError("No valid numeric Risk Score values found for histogram.")

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bins = np.arange(0, 105, 5)
    ax.hist(scores, bins=bins, color="#0ea5e9", edgecolor="#0f172a", alpha=0.88)

    # Mark 4-tier severity boundaries
    for boundary, label in ((25, "Low | Med"), (50, "Med | High"), (75, "High | Crit")):
        ax.axvline(boundary, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(boundary + 0.8, 0.92, label, transform=ax.get_xaxis_transform(), fontsize=8, color="#b91c1c")

    ax.set_title("Risk Score Distribution Histogram (0–100)", fontsize=13, pad=12)
    ax.set_xlabel("Risk Score (0–100)")
    ax.set_ylabel("Number of Records")
    ax.set_xlim(-1, 101)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return {
        "mean": float(scores.mean()),
        "median": float(scores.median()),
        "min": float(scores.min()),
        "max": float(scores.max()),
    }


def _parse_confusion_matrices(report_path: Path) -> tuple[list[tuple[str, np.ndarray]], list[str]]:
    """Parse actual confusion matrices and class names from results/classification_report.txt."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Classification report not found: {report_path}")

    text = report_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Classification report is empty: {report_path}")

    pattern = re.compile(
        r"----------\s+(.+?)\s+----------\s*\n(.*?)Confusion Matrix:\s*\n(\[\[.*?\]\])",
        re.DOTALL,
    )
    parsed: list[tuple[str, np.ndarray]] = []
    class_names: list[str] = []

    for match in pattern.finditer(text):
        model_name = match.group(1).strip()
        report_block = match.group(2)
        matrix_str = match.group(3)

        if not class_names:
            for line in report_block.splitlines():
                line_s = line.strip()
                if not line_s or line_s.startswith(("precision", "accuracy", "macro avg", "weighted avg")):
                    continue
                parts = re.split(r"\s{2,}", line_s)
                if len(parts) >= 5:
                    class_names.append(parts[0].strip())

        row_matches = re.findall(r"\[([0-9\s]+)\]", matrix_str)
        matrix = np.array([[int(x) for x in r.split()] for r in row_matches], dtype=int)
        parsed.append((model_name, matrix))

    if not parsed:
        raise ValueError(f"No confusion matrices could be parsed from {report_path}")

    if not class_names:
        n_cls = parsed[0][1].shape[0]
        class_names = [f"Class {i}" for i in range(n_cls)]

    return parsed, class_names


def plot_confusion_matrix_heatmap(report_path: Path, output_path: Path) -> list[str]:
    """Chart 6: Confusion Matrix Heatmap from actual evaluation results."""
    matrices, class_names = _parse_confusion_matrices(report_path)
    count = len(matrices)
    cols = 2 if count > 1 else 1
    rows = math.ceil(count / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.9 * rows), squeeze=False)
    for idx, (model_name, cm) in enumerate(matrices):
        ax = axes[idx // cols][idx % cols]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        vmax = max(1, int(cm.max()))
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                txt_color = "white" if val > vmax * 0.55 else "#0f172a"
                ax.text(c, r, f"{val:,}", ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")

        ax.set_title(f"{model_name}", fontsize=11, pad=8)
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=15)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for empty_idx in range(count, rows * cols):
        axes[empty_idx // cols][empty_idx % cols].axis("off")

    fig.suptitle("Confusion Matrix Heatmaps (Actual Evaluation Results)", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return [name for name, _ in matrices]


def main() -> None:
    try:
        VIZ_DIR.mkdir(parents=True, exist_ok=True)
        generated_files: list[Path] = []
        skipped_notes: list[str] = []

        print("============================================================", flush=True)
        print("PHASE 9: SECURITY DATA VISUALIZATION AND ANALYTICS", flush=True)
        print("============================================================", flush=True)

        # Load and validate predictions.csv
        print("[1/7] Loading and validating saved result files...", flush=True)
        pred_df = _load_validated_csv(
            PREDICTIONS_CSV,
            ["Record ID", "Predicted Class", "Attack Category", "Risk Score", "Severity"],
        )
        attack_df = _load_validated_csv(
            ATTACK_ANALYSIS_CSV,
            ["Attack Category", "Number of Detected Records", "Average Risk Score", "Highest Severity"],
        )
        comp_df = _load_validated_csv(
            MODEL_COMPARISON_CSV,
            ["Model", "Accuracy", "Precision", "Recall", "Macro F1-score"],
        )

        # Chart 1: Attack Distribution Pie Chart
        print("[2/7] Generating Attack Distribution Pie Chart...", flush=True)
        pie_path = VIZ_DIR / "attack_distribution_pie.png"
        class_counts = plot_attack_distribution_pie(pred_df, pie_path)
        generated_files.append(pie_path)

        # Chart 2: Risk Level Bar Chart
        print("[3/7] Generating Risk Level Bar Chart...", flush=True)
        risk_bar_path = VIZ_DIR / "risk_level_bar.png"
        sev_counts = plot_risk_level_bar(pred_df, risk_bar_path)
        generated_files.append(risk_bar_path)

        # Chart 3: Attack Category Distribution Chart
        print("[4/7] Generating Attack Category Distribution Chart...", flush=True)
        cat_path = VIZ_DIR / "attack_category_distribution.png"
        cat_counts = plot_attack_category_distribution(attack_df, cat_path)
        generated_files.append(cat_path)

        # Chart 4: Model Performance Comparison Chart
        print("[5/7] Generating Model Performance Comparison Chart...", flush=True)
        model_path = VIZ_DIR / "model_performance_comparison.png"
        plot_model_performance_comparison(comp_df, model_path)
        generated_files.append(model_path)

        # Chart 5: Risk Score Distribution Histogram
        print("[6/7] Generating Risk Score Distribution Histogram...", flush=True)
        hist_path = VIZ_DIR / "risk_score_histogram.png"
        risk_stats = plot_risk_score_histogram(pred_df, hist_path)
        generated_files.append(hist_path)

        # Chart 6: Confusion Matrix Heatmap
        print("[7/7] Generating Confusion Matrix Heatmap...", flush=True)
        cm_path = VIZ_DIR / "confusion_matrix_heatmap.png"
        cm_models: list[str] = []
        try:
            cm_models = plot_confusion_matrix_heatmap(CLASSIFICATION_REPORT_TXT, cm_path)
            generated_files.append(cm_path)
        except (FileNotFoundError, ValueError) as exc:
            skipped_notes.append(f"Confusion Matrix Heatmap skipped: {exc}")
            print(f"  [WARNING] {exc}", flush=True)

        # Generate analytics_summary.txt
        best_row = comp_df.iloc[0]
        summary_lines = [
            "============================================================",
            "PHASE 9: SECURITY ANALYTICS & VISUALIZATION SUMMARY",
            "============================================================",
            f"Generated At           : {datetime.now(timezone.utc).isoformat()}",
            f"Total Records Analyzed : {len(pred_df):,}",
            "",
            "SOURCE FILES READ:",
            f"  - {PREDICTIONS_CSV}",
            f"  - {ATTACK_ANALYSIS_CSV}",
            f"  - {MODEL_COMPARISON_CSV}",
            f"  - {CLASSIFICATION_REPORT_TXT}",
            "",
            "TRAFFIC CLASSIFICATION COUNTS:",
            *[f"  - {k:<12}: {v:,}" for k, v in class_counts.items()],
            "",
            "RISK LEVEL COUNTS:",
            *[f"  - {k:<10}: {v:,}" for k, v in sev_counts.items()],
            "",
            "RISK SCORE STATISTICS:",
            f"  - Mean   : {risk_stats['mean']:.4f}",
            f"  - Median : {risk_stats['median']:.4f}",
            f"  - Min    : {risk_stats['min']:.4f}",
            f"  - Max    : {risk_stats['max']:.4f}",
            "",
            "ATTACK CATEGORIES:",
            *[f"  - {cat:<20}: {cnt:,}" for cat, cnt in cat_counts],
            "",
            "TOP MODEL FROM COMPARISON:",
            f"  - Model         : {best_row['Model']}",
            f"  - Accuracy      : {float(best_row['Accuracy']) * 100:.2f}%",
            f"  - Precision     : {float(best_row['Precision']) * 100:.2f}%",
            f"  - Recall        : {float(best_row['Recall']) * 100:.2f}%",
            f"  - Macro F1-score: {float(best_row['Macro F1-score']) * 100:.2f}%",
            "",
            f"CONFUSION MATRICES PLOTTED: {cm_models}",
            "",
            "GENERATED VISUALIZATION FILES:",
            *[f"  - {p} ({p.stat().st_size:,} bytes)" for p in generated_files],
        ]
        if skipped_notes:
            summary_lines.extend(["", "WARNINGS:", *[f"  - {n}" for n in skipped_notes]])

        ANALYTICS_SUMMARY_TXT.write_text("\n".join(summary_lines), encoding="utf-8")

        print("\nGenerated Files:", flush=True)
        for p in generated_files:
            print(f"  [SAVED] {p} ({p.stat().st_size:,} bytes)", flush=True)
        print(f"  [SAVED] {ANALYTICS_SUMMARY_TXT} ({ANALYTICS_SUMMARY_TXT.stat().st_size:,} bytes)", flush=True)
        print("\nPHASE 9 VISUALIZATION COMPLETED SUCCESSFULLY!", flush=True)

    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
