"""Phase 7: Final ML Prediction Engine.

- Loads the already-trained best model (models/best_model.pkl) without retraining.
- Uses the exact saved preprocessing pipeline and feature columns (never target labels).
- Reuses separate modules: src/risk_assessment.py and src/attack_analysis.py.
- Classifies real records into: Normal, Suspicious, Attack.
- Saves results/predictions.csv (no CSV upload, no frontend, no backend, no fake data).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attack_analysis import _compute_reference_thresholds
from src.data_preprocessing import (
    LABEL_ENCODER_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    detect_target_column,
    inspect_and_clean_dataframe,
    load_dataset,
)
from src.predict import align_and_sanitize
from src.risk_assessment import (
    compute_record_risk,
    is_benign_label,
    score_to_severity_4tier,
)

RESULTS_DIR = ROOT / "results"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
BEST_META_PATH = MODELS_DIR / "best_model_metadata.pkl"
OUTPUT_CSV = RESULTS_DIR / "predictions.csv"

BATCH_SIZE = 1000
LOW_CONF_NORMAL_THRESHOLD = 0.85
LOW_CONF_ATTACK_THRESHOLD = 0.65

OUTPUT_COLUMNS = [
    "Record ID",
    "Predicted Class",
    "Attack Category",
    "Model Confidence",
    "Risk Score",
    "Severity",
]


def load_phase7_artifacts() -> dict[str, Any]:
    """Load best trained model, exact saved preprocessor, and label encoder."""
    print("[1/4] Loading best model and saved preprocessing artifacts...", flush=True)

    missing = [
        str(p)
        for p in (BEST_MODEL_PATH, PREPROCESSOR_PATH, LABEL_ENCODER_PATH)
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required model artifacts:\n  - "
            + "\n  - ".join(missing)
            + "\nRun training/selection first using .\\venv\\Scripts\\python.exe."
        )

    best_model = joblib.load(BEST_MODEL_PATH)
    prep_bundle = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    metadata = joblib.load(BEST_META_PATH) if BEST_META_PATH.is_file() else {}

    best_name = metadata.get("best_model_name", type(best_model).__name__)
    feature_names = list(prep_bundle["feature_names"])
    target_col = str(prep_bundle.get("target_col", "Label"))

    # Safety check: guarantee target label is never part of model input features.
    if target_col in feature_names or "Label" in feature_names or "Attack Type" in feature_names:
        raise RuntimeError(
            "Target label column detected inside preprocessor feature_names — refusing to predict."
        )

    print(f"  [OK] Best Model   : {best_name} ({BEST_MODEL_PATH})", flush=True)
    print(f"  [OK] Features     : {len(feature_names)} numeric columns (target excluded)", flush=True)
    print(f"  [OK] Known Labels : {list(label_encoder.classes_)}", flush=True)

    return {
        "model": best_model,
        "best_model_name": best_name,
        "pipeline": prep_bundle["pipeline"],
        "feature_names": feature_names,
        "target_col": target_col,
        "label_encoder": label_encoder,
    }


def classify_record(
    predicted_label: str,
    confidence: float | None,
    is_rate_anomaly: bool,
) -> str:
    """Classify a single record into Normal, Suspicious, or Attack.

    Transparent rules:
    - Predicted benign + confidence >= 0.85 + no rate anomaly -> Normal
    - Predicted benign + (low confidence < 0.85 OR extreme rate anomaly >= p99) -> Suspicious
    - Predicted attack + low confidence < 0.65 -> Suspicious
    - Predicted attack + confidence >= 0.65 (or model lacks predict_proba) -> Attack
    """
    if is_benign_label(predicted_label):
        if is_rate_anomaly or (confidence is not None and confidence < LOW_CONF_NORMAL_THRESHOLD):
            return "Suspicious"
        return "Normal"

    if confidence is not None and confidence < LOW_CONF_ATTACK_THRESHOLD:
        return "Suspicious"
    return "Attack"


def run_phase7_prediction(batch_size: int = BATCH_SIZE) -> Path:
    """Execute Phase 7 prediction over the existing preloaded processed dataset."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_phase7_artifacts()

    print("\n[2/4] Loading existing preloaded processed dataset...", flush=True)
    df, source_type, source_paths = load_dataset(strict=False)
    target_col = detect_target_column(df)
    X_clean, y_clean, _, _ = inspect_and_clean_dataframe(df, target_col)

    # Compute anomaly reference thresholds strictly from the training split (no leakage).
    min_class = int(y_clean.value_counts().min())
    stratify_y = y_clean if min_class >= 2 else None
    X_train_df, _, _, _ = train_test_split(
        X_clean, y_clean, test_size=0.20, random_state=42, stratify=stratify_y
    )
    thresholds = _compute_reference_thresholds(X_train_df)

    # Explicitly exclude target label before sending features to the pipeline/model.
    feature_names: list[str] = bundle["feature_names"]
    pipeline = bundle["pipeline"]
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    supports_proba = hasattr(model, "predict_proba")

    total_records = len(X_clean)
    print(
        f"\n[3/4] Running batch predictions on {total_records:,} actual records "
        f"(batch_size={batch_size}, source={source_type})...",
        flush=True,
    )
    print(
        "  NOTE: These are MODEL PREDICTIONS (not ground-truth labels). "
        "Dataset includes rows used during training; use Phase 4/6 for unbiased evaluation.",
        flush=True,
    )

    pkts_p99 = thresholds.get("Flow Packets/s_p99")
    bytes_p99 = thresholds.get("Flow Bytes/s_p99")

    rows: list[dict[str, Any]] = []
    missing_total = 0
    invalid_total = 0

    for start in range(0, total_records, batch_size):
        end = min(start + batch_size, total_records)
        batch_df = X_clean.iloc[start:end]

        X_aligned, missing_cols, invalid_cells = align_and_sanitize(batch_df, feature_names)
        missing_total = max(missing_total, len(missing_cols))
        invalid_total += invalid_cells

        X_proc = np.asarray(pipeline.transform(X_aligned), dtype=np.float32)
        pred_idx = np.asarray(model.predict(X_proc), dtype=int)
        pred_labels = label_encoder.inverse_transform(pred_idx)
        probs = model.predict_proba(X_proc) if supports_proba else None

        for i in range(len(batch_df)):
            global_idx = start + i
            category = str(pred_labels[i])
            conf: float | None = float(np.max(probs[i])) if probs is not None else None

            flow_pkts = batch_df.iloc[i].get("Flow Packets/s") if "Flow Packets/s" in batch_df.columns else None
            flow_bytes = batch_df.iloc[i].get("Flow Bytes/s") if "Flow Bytes/s" in batch_df.columns else None

            is_rate_anomaly = False
            if flow_pkts is not None and pd.notna(flow_pkts) and pkts_p99 and pkts_p99 > 0:
                if float(flow_pkts) >= pkts_p99:
                    is_rate_anomaly = True
            if flow_bytes is not None and pd.notna(flow_bytes) and bytes_p99 and bytes_p99 > 0:
                if float(flow_bytes) >= bytes_p99:
                    is_rate_anomaly = True

            pred_class = classify_record(category, conf, is_rate_anomaly)
            risk_info = compute_record_risk(
                predicted_label=category,
                model_confidence=conf,
                is_suspicious_anomaly=is_rate_anomaly,
                traffic_features={
                    "Flow Packets/s": flow_pkts,
                    "Flow Bytes/s": flow_bytes,
                },
                feature_thresholds=thresholds,
            )
            risk_score = float(risk_info["risk_score"])
            severity = score_to_severity_4tier(risk_score)

            rows.append(
                {
                    "Record ID": f"REC-{global_idx:05d}",
                    "Predicted Class": pred_class,
                    "Attack Category": category,
                    "Model Confidence": round(conf, 6) if conf is not None else "N/A",
                    "Risk Score": round(risk_score, 2),
                    "Severity": severity,
                }
            )

    out_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    # Sanity check: all risk scores strictly inside [0, 100].
    if float(out_df["Risk Score"].min()) < 0.0 or float(out_df["Risk Score"].max()) > 100.0:
        raise RuntimeError("Computed risk score fell outside valid [0, 100] range.")

    out_df.to_csv(OUTPUT_CSV, index=False)

    normal_count = int((out_df["Predicted Class"] == "Normal").sum())
    suspicious_count = int((out_df["Predicted Class"] == "Suspicious").sum())
    attack_count = int((out_df["Predicted Class"] == "Attack").sum())
    high_risk_count = int((out_df["Severity"] == "High").sum())
    critical_risk_count = int((out_df["Severity"] == "Critical").sum())

    print("\n[4/4] Phase 7 Prediction Summary", flush=True)
    print("============================================================", flush=True)
    print(f"Dataset Source         : {source_paths[0]}", flush=True)
    print(f"Best Model Used        : {bundle['best_model_name']}", flush=True)
    print(f"Missing Feature Columns: {missing_total}", flush=True)
    print(f"Invalid/Inf Cells Fixed: {invalid_total}", flush=True)
    print(f"Total Records Analyzed : {total_records:,}", flush=True)
    print(f"Normal Records         : {normal_count:,}", flush=True)
    print(f"Suspicious Records     : {suspicious_count:,}", flush=True)
    print(f"Detected Attacks       : {attack_count:,}", flush=True)
    print(f"High Risk Records      : {high_risk_count:,}", flush=True)
    print(f"Critical Risk Records  : {critical_risk_count:,}", flush=True)
    print(f"Saved Output           : {OUTPUT_CSV} ({OUTPUT_CSV.stat().st_size:,} bytes)", flush=True)
    print("============================================================", flush=True)
    print(
        "TECHNICAL NOTES:\n"
        "- Model confidence reflects classifier certainty, NOT guaranteed attack probability.\n"
        "- Predictions are distinct from ground-truth labels.\n"
        "- Zero-day or unseen future attacks are NOT guaranteed to be detected.",
        flush=True,
    )
    print("\nPHASE 7 PREDICTION ENGINE COMPLETED SUCCESSFULLY!", flush=True)
    return OUTPUT_CSV


def main() -> None:
    try:
        run_phase7_prediction()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[UNEXPECTED ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if "__cinit__" in str(exc) or "InconsistentVersionWarning" in str(exc):
            print(
                "[HINT] Saved model pickle version does not match current scikit-learn. "
                "Use .\\venv\\Scripts\\python.exe consistently.",
                file=sys.stderr,
                flush=True,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
