"""Phase 5: Batch Attack Analysis & Risk Reporting Engine.

Automatically analyzes records from the existing preloaded CIC-IDS2017 dataset in
batches using the best trained model and exact saved preprocessing pipeline.

Modes:
- test (default): Unbiased evaluation on the exact held-out 80:20 test split (0 leakage).
- full: Broader dataset analysis (CLEARLY labeled as model predictions including training
  rows — NOT an unbiased evaluation).

Strictly ML/prediction logic only: does not modify backend, frontend, API, DB, or login.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import (
    detect_target_column,
    inspect_and_clean_dataframe,
    load_dataset,
)
from src.predict import load_artifacts, predict_dataframe_in_batches
from src.risk_assessment import SEVERITY_BANDS, is_benign_label

PREDICTIONS_DIR = ROOT / "results" / "predictions"
PREDICTIONS_CSV = PREDICTIONS_DIR / "attack_predictions.csv"
SUMMARY_CSV = PREDICTIONS_DIR / "attack_summary.csv"
RISK_CSV = PREDICTIONS_DIR / "risk_analysis.csv"
REPORT_TXT = PREDICTIONS_DIR / "prediction_report.txt"
STATE_JSON = PREDICTIONS_DIR / ".analysis_state.json"

PREDICTION_COLUMNS = [
    "Record ID",
    "Actual Label",
    "Predicted Label",
    "Traffic Status",
    "Attack Category",
    "Prediction Confidence",
    "Risk Score",
    "Severity Level",
    "Recommended Action",
]


def _compute_reference_thresholds(df: pd.DataFrame) -> dict[str, float]:
    """Compute 99th-percentile traffic rate thresholds strictly from input training/ref data."""
    thresholds: dict[str, float] = {}
    for col in ("Flow Packets/s", "Flow Bytes/s"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not vals.empty:
                thresholds[f"{col}_p99"] = float(np.percentile(vals, 99))
    return thresholds


def _outputs_up_to_date(
    dataset_path: Path, model_path: Path, mode: str, batch_size: int
) -> bool:
    """Avoid repeatedly analyzing the same dataset when nothing has changed."""
    required = (PREDICTIONS_CSV, SUMMARY_CSV, RISK_CSV, REPORT_TXT, STATE_JSON)
    if not all(p.is_file() for p in required):
        return False

    try:
        state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    except Exception:
        return False

    return (
        state.get("dataset_path") == str(dataset_path)
        and abs(float(state.get("dataset_mtime", -1)) - dataset_path.stat().st_mtime) < 1e-6
        and state.get("model_path") == str(model_path)
        and abs(float(state.get("model_mtime", -1)) - model_path.stat().st_mtime) < 1e-6
        and state.get("mode") == mode
        and state.get("batch_size") == batch_size
    )


def run_attack_analysis(
    mode: str = "test",
    batch_size: int = 500,
    model_spec: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute Phase 5 batch prediction, risk assessment, and report generation."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = load_artifacts(model_path=model_spec)
    df, source_type, source_paths = load_dataset(strict=False)
    primary_dataset_path = source_paths[0]

    if not force and _outputs_up_to_date(
        primary_dataset_path, bundle["model_path"], mode, batch_size
    ):
        print("\n[CACHE] Predictions are already up to date for this dataset, model, and mode.")
        print(f"Dataset Loaded       : {primary_dataset_path}")
        print(f"Best Model Loaded    : {bundle['best_model_name']}")
        print(f"Cached Outputs In    : {PREDICTIONS_DIR}")
        print("Use --force to re-run batch predictions.")
        return json.loads(STATE_JSON.read_text(encoding="utf-8"))

    target_col = detect_target_column(df)
    X_clean, y_clean, _, _ = inspect_and_clean_dataframe(df, target_col)

    min_class = int(y_clean.value_counts().min())
    stratify_y = y_clean if min_class >= 2 else None
    X_train_df, X_test_df, _, y_test_str = train_test_split(
        X_clean, y_clean, test_size=0.20, random_state=42, stratify=stratify_y
    )

    # Verify zero feature-row leakage between train and test splits.
    train_hashes = set(pd.util.hash_pandas_object(X_train_df, index=False))
    test_hashes = set(pd.util.hash_pandas_object(X_test_df, index=False))
    overlap_count = len(train_hashes & test_hashes)

    # Derive traffic rate thresholds strictly from training split (no test leakage!).
    feature_thresholds = _compute_reference_thresholds(X_train_df)

    if mode == "test":
        eval_note = "UNBIASED HELD-OUT TEST SPLIT (80:20 split, ground-truth labels included)"
        target_df = X_test_df.reset_index(drop=True)
        actual_series = y_test_str.reset_index(drop=True)
        record_ids = [f"TEST-{idx:05d}" for idx in range(len(target_df))]
    elif mode == "full":
        eval_note = (
            "FULL DATASET MODEL PREDICTIONS (includes training rows — NOT an unbiased evaluation)"
        )
        target_df = X_clean.reset_index(drop=True)
        actual_series = None  # Keep ground truth separate from broader prediction mode.
        record_ids = [f"REC-{idx:05d}" for idx in range(len(target_df))]
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'test' or 'full'.")

    print("\n============================================================")
    print("PHASE 5: ATTACK PREDICTION ENGINE")
    print("============================================================")
    print(f"Dataset Loaded        : {primary_dataset_path} ({source_type})")
    print(f"Best Model Loaded     : {bundle['best_model_name']} ({bundle['model_path']})")
    print(f"Available Categories  : {bundle['class_names']}")
    print(f"Analysis Mode         : {eval_note}")
    print(f"Batch Size            : {batch_size}")
    print(f"Train-Test Row Overlap: {overlap_count}")

    predictions = predict_dataframe_in_batches(
        df=target_df,
        bundle=bundle,
        batch_size=batch_size,
        actual_labels=actual_series,
        record_ids=record_ids,
        feature_thresholds=feature_thresholds,
    )

    # Build attack_predictions.csv with all required columns.
    pred_rows = [
        {
            "Record ID": p["record_id"],
            "Actual Label": p["actual_label"] if p["actual_label"] is not None else "N/A (prediction mode)",
            "Predicted Label": p["predicted_label"],
            "Traffic Status": p["traffic_status"],
            "Attack Category": p["attack_category"],
            "Prediction Confidence": p["prediction_confidence"],
            "Risk Score": p["risk_score"],
            "Severity Level": p["severity_level"],
            "Recommended Action": p["recommended_action"],
        }
        for p in predictions
    ]
    pred_df = pd.DataFrame(pred_rows, columns=PREDICTION_COLUMNS)
    pred_df.to_csv(PREDICTIONS_CSV, index=False)

    # Build attack_summary.csv grouped by predicted category (using actual categories present).
    total_records = len(pred_df)
    normal_records = int((pred_df["Traffic Status"] == "Normal").sum())
    attack_records = int((pred_df["Traffic Status"] == "Attack").sum())

    summary_rows: list[dict[str, Any]] = []
    for cat in bundle["class_names"]:
        sub = pred_df.loc[pred_df["Attack Category"] == cat]
        count = int(len(sub))
        pct = (count / total_records * 100.0) if total_records else 0.0
        conf_vals = pd.to_numeric(sub["Prediction Confidence"], errors="coerce").dropna()
        risk_vals = pd.to_numeric(sub["Risk Score"], errors="coerce").dropna()
        summary_rows.append(
            {
                "Attack Category": cat,
                "Traffic Status": "Normal" if is_benign_label(cat) else "Attack",
                "Predicted Count": count,
                "Percentage (%)": round(pct, 4),
                "Avg Confidence": round(float(conf_vals.mean()), 6) if not conf_vals.empty else None,
                "Min Confidence": round(float(conf_vals.min()), 6) if not conf_vals.empty else None,
                "Max Confidence": round(float(conf_vals.max()), 6) if not conf_vals.empty else None,
                "Avg Risk Score": round(float(risk_vals.mean()), 2) if not risk_vals.empty else 0.0,
                "Max Risk Score": round(float(risk_vals.max()), 2) if not risk_vals.empty else 0.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    # Build risk_analysis.csv for all 5 severity levels.
    risk_rows: list[dict[str, Any]] = []
    for low, high, sev in SEVERITY_BANDS:
        sub = pred_df.loc[pred_df["Severity Level"] == sev]
        cnt = int(len(sub))
        pct = (cnt / total_records * 100.0) if total_records else 0.0
        risk_rows.append(
            {
                "Severity Level": sev,
                "Score Range": f"{low}-{high}",
                "Record Count": cnt,
                "Percentage (%)": round(pct, 4),
                "Normal Count": int((sub["Traffic Status"] == "Normal").sum()),
                "Attack Count": int((sub["Traffic Status"] == "Attack").sum()),
            }
        )
    risk_df = pd.DataFrame(risk_rows)
    risk_df.to_csv(RISK_CSV, index=False)

    # Confidence summary & sanity checks.
    conf_all = pd.to_numeric(pred_df["Prediction Confidence"], errors="coerce").dropna()
    avg_conf = float(conf_all.mean()) if not conf_all.empty else 0.0
    min_conf = float(conf_all.min()) if not conf_all.empty else 0.0
    max_conf = float(conf_all.max()) if not conf_all.empty else 0.0

    # Verify all risk scores are strictly inside [0, 100].
    risk_min = float(pred_df["Risk Score"].min())
    risk_max = float(pred_df["Risk Score"].max())
    if risk_min < 0.0 or risk_max > 100.0:
        raise RuntimeError(f"Risk score out of [0, 100] bounds: min={risk_min}, max={risk_max}")

    accuracy_note = ""
    if mode == "test":
        exact_matches = int((pred_df["Actual Label"] == pred_df["Predicted Label"]).sum())
        accuracy_note = (
            f"Held-out test exact matches: {exact_matches}/{total_records} "
            f"({exact_matches / max(1, total_records) * 100:.2f}%)"
        )

    # Build human-readable prediction_report.txt
    timestamp = datetime.now(timezone.utc).isoformat()
    report_lines = [
        "============================================================",
        "PHASE 5: ATTACK PREDICTION ENGINE REPORT",
        "============================================================",
        f"Generated At          : {timestamp}",
        f"Dataset Loaded        : {primary_dataset_path}",
        f"Best Model Loaded     : {bundle['best_model_name']}",
        f"Model File            : {bundle['model_path']}",
        f"Feature Count         : {len(bundle['feature_names'])}",
        f"Analysis Mode         : {eval_note}",
        f"Train-Test Row Overlap: {overlap_count}",
        f"Total Records Analyzed: {total_records:,}",
        f"Normal Records        : {normal_records:,}",
        f"Attack Records        : {attack_records:,}",
        f"Risk Score Range      : {risk_min:.2f} - {risk_max:.2f} (verified within 0-100)",
        f"Prediction Confidence : avg={avg_conf*100:.2f}%, min={min_conf*100:.2f}%, max={max_conf*100:.2f}%",
        "NOTE: Prediction confidence reflects classifier certainty, NOT actual breach probability.",
        "NOTE: Detection does not mean prevention; follow recommended actions to investigate/respond.",
    ]
    if accuracy_note:
        report_lines.append(accuracy_note)

    report_lines.extend(
        [
            "",
            "ATTACK CATEGORIES (from trained label encoder):",
            summary_df.to_string(index=False),
            "",
            "RISK DISTRIBUTION:",
            risk_df.to_string(index=False),
            "",
            "SAMPLE PREDICTIONS (All detected attacks up to 5 + first 3 normal):",
        ]
    )

    sample_attacks = pred_df.loc[pred_df["Traffic Status"] == "Attack"].head(5)
    sample_normals = pred_df.loc[pred_df["Traffic Status"] == "Normal"].head(3)
    sample_preview = pd.concat([sample_normals, sample_attacks], ignore_index=True)
    report_lines.append(sample_preview.to_string(index=False))

    REPORT_TXT.write_text("\n".join(report_lines), encoding="utf-8")

    state = {
        "generated_at": timestamp,
        "dataset_path": str(primary_dataset_path),
        "dataset_mtime": primary_dataset_path.stat().st_mtime,
        "model_path": str(bundle["model_path"]),
        "model_mtime": bundle["model_path"].stat().st_mtime,
        "best_model_name": bundle["best_model_name"],
        "mode": mode,
        "batch_size": batch_size,
        "total_records": total_records,
        "normal_records": normal_records,
        "attack_records": attack_records,
        "overlap_count": overlap_count,
        "avg_confidence": round(avg_conf, 6),
        "min_confidence": round(min_conf, 6),
        "max_confidence": round(max_conf, 6),
    }
    STATE_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Required terminal summary
    print("\n============================================================")
    print("PHASE 5 SUMMARY")
    print("============================================================")
    print(f"Dataset Loaded        : {primary_dataset_path}")
    print(f"Best Model Loaded     : {bundle['best_model_name']}")
    print(f"Total Records Analyzed: {total_records:,}")
    print(f"Normal Records        : {normal_records:,}")
    print(f"Attack Records        : {attack_records:,}")
    print("Attack Categories     :")
    for _, row in summary_df.iterrows():
        print(
            f"  - {row['Attack Category']:<20} {int(row['Predicted Count']):>7,} "
            f"({row['Percentage (%)']:6.2f}%)"
        )
    print("Risk Distribution     :")
    for _, row in risk_df.iterrows():
        print(
            f"  - {row['Severity Level']:<10} ({row['Score Range']:<6}) "
            f"{int(row['Record Count']):>7,} ({row['Percentage (%)']:6.2f}%)"
        )
    print(
        f"Prediction Confidence : avg={avg_conf*100:.2f}%, "
        f"min={min_conf*100:.2f}%, max={max_conf*100:.2f}%"
    )
    if accuracy_note:
        print(f"Evaluation Check      : {accuracy_note}")
    print("\nSaved Output Files:")
    for out in (PREDICTIONS_CSV, SUMMARY_CSV, RISK_CSV, REPORT_TXT):
        print(f"  - {out} ({out.stat().st_size:,} bytes)")
    print("\nPrediction Completed")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 5 batch attack prediction and risk analysis."
    )
    parser.add_argument(
        "--mode",
        choices=("test", "full"),
        default="test",
        help="Use 'test' for unbiased held-out split (default) or 'full' for all records.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Number of records processed per batch (default: 500).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name or .pkl path (defaults to models/best_model.pkl).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-analysis even if cached outputs match current dataset and model.",
    )
    args = parser.parse_args()
    run_attack_analysis(
        mode=args.mode,
        batch_size=args.batch_size,
        model_spec=args.model,
        force=args.force,
    )


if __name__ == "__main__":
    main()
