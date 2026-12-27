"""Attack prediction engine supporting Random Forest, XGBoost, Decision Tree, and Logistic Regression.

Loads the best-performing trained model selected during evaluation along with the exact
saved preprocessing pipeline, feature names, and label encoder used during training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.risk_assessment import compute_record_risk, is_benign_label

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
BEST_META_PATH = MODELS_DIR / "best_model_metadata.pkl"
EVAL_CSV_PATH = RESULTS_DIR / "model_evaluation.csv"

SUPPORTED_MODELS = {
    "random forest": "random_forest.pkl",
    "random_forest": "random_forest.pkl",
    "xgboost": "xgboost.pkl",
    "decision tree": "decision_tree.pkl",
    "decision_tree": "decision_tree.pkl",
    "logistic regression": "logistic_regression.pkl",
    "logistic_regression": "logistic_regression.pkl",
    "best": "best_model.pkl",
}


def resolve_model_path(model_spec: str | Path | None = None) -> Path:
    """Resolve a model name or explicit path to a trained .pkl artifact in models/."""
    if model_spec is None:
        return DEFAULT_MODEL_PATH

    if isinstance(model_spec, Path):
        return model_spec

    raw = str(model_spec).strip()
    key = raw.lower()
    if key in SUPPORTED_MODELS:
        return MODELS_DIR / SUPPORTED_MODELS[key]

    candidate = Path(raw)
    if candidate.is_file():
        return candidate

    in_models = MODELS_DIR / raw
    if in_models.is_file():
        return in_models

    raise FileNotFoundError(
        f"Could not resolve model '{model_spec}'. Supported names: "
        "Random Forest, XGBoost, Decision Tree, Logistic Regression, or a valid .pkl path."
    )


def load_artifacts(model_path: str | Path | None = None) -> dict[str, Any]:
    """Load trained model, exact saved preprocessing pipeline, label encoder, and metadata."""
    resolved_model_path = resolve_model_path(model_path)
    required = {
        "model": resolved_model_path,
        "preprocessor": PREPROCESSOR_PATH,
        "label_encoder": LABEL_ENCODER_PATH,
    }
    missing = [f"{name} ({path})" for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required trained artifacts:\n  - "
            + "\n  - ".join(missing)
            + "\nRun 'python src/train_models.py' from the project root first."
        )

    model = joblib.load(resolved_model_path)
    prep_bundle = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    metadata = joblib.load(BEST_META_PATH) if BEST_META_PATH.is_file() else {}

    best_model_name = metadata.get("best_model_name")
    if not best_model_name and EVAL_CSV_PATH.is_file():
        eval_df = pd.read_csv(EVAL_CSV_PATH)
        if not eval_df.empty and "Model" in eval_df.columns:
            best_model_name = str(eval_df.iloc[0]["Model"])

    return {
        "model": model,
        "model_path": resolved_model_path,
        "best_model_name": best_model_name or type(model).__name__,
        "pipeline": prep_bundle["pipeline"],
        "feature_names": list(prep_bundle["feature_names"]),
        "target_col": prep_bundle.get("target_col", "Label"),
        "label_encoder": label_encoder,
        "class_names": [str(c) for c in label_encoder.classes_],
        "metadata": metadata,
    }


def _to_dataframe(records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Normalize supported record input types to a pandas DataFrame."""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    elif isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, list):
        if not records or not all(isinstance(r, dict) for r in records):
            raise ValueError("List input must be a non-empty list of record dictionaries.")
        df = pd.DataFrame(records)
    else:
        raise TypeError(
            "records must be a dict, list[dict], or pandas.DataFrame; "
            f"got {type(records).__name__}."
        )

    if df.empty:
        raise ValueError("Input contains 0 records to predict.")

    df.columns = df.columns.astype(str).str.strip()
    return df


def align_and_sanitize(
    df: pd.DataFrame, feature_names: list[str]
) -> tuple[pd.DataFrame, list[str], int]:
    """Align columns to exact training order and safely coerce invalid/infinite values to NaN."""
    missing_features = [col for col in feature_names if col not in df.columns]
    aligned: dict[str, pd.Series] = {}
    invalid_cells = 0

    for col in feature_names:
        if col not in df.columns:
            aligned[col] = pd.Series(np.nan, index=df.index, dtype=np.float64)
            continue

        raw_series = df[col]
        numeric = pd.to_numeric(raw_series, errors="coerce")
        newly_invalid = int((raw_series.notna() & numeric.isna()).sum())
        inf_mask = np.isinf(numeric.to_numpy(dtype=np.float64, na_value=np.nan))
        invalid_cells += newly_invalid + int(inf_mask.sum())
        aligned[col] = numeric.replace([np.inf, -np.inf], np.nan)

    return pd.DataFrame(aligned, index=df.index), missing_features, invalid_cells


def predict_records(
    records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    model_path: str | Path | None = None,
    actual_labels: list[str] | pd.Series | None = None,
    record_ids: list[Any] | None = None,
    feature_thresholds: dict[str, float] | None = None,
    bundle: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Predict traffic status, attack category, confidence, risk score, severity, and action."""
    art = bundle if bundle is not None else load_artifacts(model_path=model_path)
    df = _to_dataframe(records)

    feature_names: list[str] = art["feature_names"]
    pipeline = art["pipeline"]
    model = art["model"]
    label_encoder = art["label_encoder"]
    class_names: list[str] = art["class_names"]

    X_aligned, missing_features, invalid_cells = align_and_sanitize(df, feature_names)
    X_processed = np.asarray(pipeline.transform(X_aligned), dtype=np.float32)

    pred_indices = np.asarray(model.predict(X_processed), dtype=int)
    pred_labels = label_encoder.inverse_transform(pred_indices)
    probabilities = model.predict_proba(X_processed) if hasattr(model, "predict_proba") else None

    if actual_labels is not None:
        actual_list = list(actual_labels)
        if len(actual_list) != len(df):
            raise ValueError("actual_labels length must match number of records.")
    else:
        actual_list = [None] * len(df)

    if record_ids is not None:
        id_list = list(record_ids)
        if len(id_list) != len(df):
            raise ValueError("record_ids length must match number of records.")
    else:
        id_list = list(range(len(df)))

    results: list[dict[str, Any]] = []
    for i in range(len(df)):
        category = str(pred_labels[i])
        status = "Normal" if is_benign_label(category) else "Attack"
        confidence: float | None = None
        class_probs: dict[str, float] = {}

        if probabilities is not None:
            row_probs = probabilities[i]
            confidence = float(np.max(row_probs))
            class_probs = {
                class_names[j]: round(float(row_probs[j]), 6)
                for j in range(len(class_names))
            }

        traffic_feats = {
            col: df.iloc[i][col]
            for col in ("Flow Packets/s", "Flow Bytes/s", "Destination Port")
            if col in df.columns
        }
        risk = compute_record_risk(
            predicted_label=category,
            model_confidence=confidence,
            traffic_features=traffic_feats,
            feature_thresholds=feature_thresholds,
        )

        results.append(
            {
                "record_id": id_list[i],
                "actual_label": None if actual_list[i] is None else str(actual_list[i]),
                "predicted_label": category,
                "traffic_status": status,
                "attack_category": category,
                "prediction_confidence": round(confidence, 6) if confidence is not None else None,
                "risk_score": risk["risk_score"],
                "severity_level": risk["severity_level"],
                "recommended_action": risk["recommended_action"],
                "probabilities": class_probs,
                "missing_feature_count": len(missing_features),
                "invalid_cell_count": invalid_cells,
            }
        )

    return results


def predict_dataframe_in_batches(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    batch_size: int = 500,
    actual_labels: pd.Series | None = None,
    record_ids: list[Any] | None = None,
    feature_thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Run memory-safe batch predictions over a DataFrame using a preloaded artifact bundle."""
    if df.empty:
        raise ValueError("Cannot run batch prediction on an empty DataFrame.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    total = len(df)
    all_results: list[dict[str, Any]] = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_df = df.iloc[start:end]
        batch_actual = actual_labels.iloc[start:end] if actual_labels is not None else None
        batch_ids = record_ids[start:end] if record_ids is not None else list(range(start, end))
        all_results.extend(
            predict_records(
                records=batch_df,
                actual_labels=batch_actual,
                record_ids=batch_ids,
                feature_thresholds=feature_thresholds,
                bundle=bundle,
            )
        )
    return all_results


def _run_demo_from_real_dataset(model_path: str | Path | None = None) -> None:
    """Run predictions on real records (one per class present) from the actual dataset."""
    bundle = load_artifacts(model_path=model_path)
    source_paths = bundle["metadata"].get("source_paths", [])
    target_col = bundle["target_col"]

    dataset_path = Path(source_paths[0]) if source_paths else ROOT / "dataset" / "cleaned_data.csv"
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found for --demo: {dataset_path}. Pass --csv or --json."
        )

    df = pd.read_csv(dataset_path, low_memory=False)
    df.columns = df.columns.str.strip()

    if target_col in df.columns:
        samples = [grp.iloc[[0]] for _, grp in df.groupby(df[target_col].astype(str).str.strip())]
        sample_df = pd.concat(samples, ignore_index=True)
        actual = sample_df[target_col].astype(str).str.strip()
        features_df = sample_df.drop(columns=[target_col])
    else:
        features_df = df.head(2)
        actual = None

    print(f"Best Model Loaded: {bundle['best_model_name']} ({bundle['model_path']})")
    print(f"Dataset Loaded   : {dataset_path}")
    print(f"Actual Classes   : {bundle['class_names']}")

    preds = predict_records(features_df, actual_labels=actual, bundle=bundle)
    for p in preds:
        conf_txt = (
            f"{p['prediction_confidence'] * 100:.2f}%"
            if p["prediction_confidence"] is not None
            else "N/A"
        )
        print(
            f"\nRecord ID: {p['record_id']} | Actual: {p['actual_label']}\n"
            f"  Predicted Label : {p['predicted_label']} ({p['traffic_status']})\n"
            f"  Attack Category : {p['attack_category']}\n"
            f"  Confidence      : {conf_txt}\n"
            f"  Risk Score      : {p['risk_score']}/100 ({p['severity_level']})\n"
            f"  Action          : {p['recommended_action']}"
        )


def _run_default_prediction(model_spec: str | None = None, batch_size: int = 500) -> None:
    """Default mode when running `python src/predict.py` with no flags:
    verify model/dataset, analyze actual held-out test records, display sample
    predictions, and save prediction reports to results/predictions/.
    """
    from src.attack_analysis import (
        PREDICTIONS_CSV,
        REPORT_TXT,
        RISK_CSV,
        SUMMARY_CSV,
        run_attack_analysis,
    )

    print("============================================================", flush=True)
    print("STARTING ATTACK PREDICTION ENGINE (src/predict.py)", flush=True)
    print("============================================================", flush=True)
    print("[1/3] Checking trained model and preloaded dataset...", flush=True)

    run_attack_analysis(
        mode="test",
        batch_size=batch_size,
        model_spec=model_spec,
        force=False,
    )

    print("\n[2/3] Sample predictions from saved actual test records:", flush=True)
    if PREDICTIONS_CSV.is_file():
        pred_df = pd.read_csv(PREDICTIONS_CSV)
        normal_samples = pred_df.loc[pred_df["Traffic Status"] == "Normal"].head(3)
        attack_samples = pred_df.loc[pred_df["Traffic Status"] == "Attack"].head(5)
        preview = pd.concat([normal_samples, attack_samples], ignore_index=True)
        print(preview.to_string(index=False), flush=True)
    else:
        print("  (No attack_predictions.csv found.)", flush=True)

    print("\n[3/3] Prediction reports verified in results/predictions/:", flush=True)
    for out_path in (PREDICTIONS_CSV, SUMMARY_CSV, RISK_CSV, REPORT_TXT):
        status = "OK" if out_path.is_file() else "MISSING"
        size = f"{out_path.stat().st_size:,} bytes" if out_path.is_file() else "—"
        print(f"  [{status}] {out_path} ({size})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Attack Prediction Engine CLI.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (Random Forest, XGBoost, Decision Tree, Logistic Regression) or .pkl path.",
    )
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--json", type=str, help="JSON string of a record dict or list of dicts.")
    group.add_argument("--csv", type=Path, help="Path to a CSV file of network traffic records.")
    group.add_argument(
        "--demo",
        action="store_true",
        help="Predict on one real record per class available in the actual dataset.",
    )
    parser.add_argument("--limit", type=int, default=5, help="Max rows to read from --csv.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Batch size used in default prediction mode (default: 500).",
    )
    args = parser.parse_args()

    try:
        if not args.json and not args.csv and not args.demo:
            _run_default_prediction(model_spec=args.model, batch_size=args.batch_size)
            return

        if args.demo:
            print("[START] Running real-dataset demo prediction...", flush=True)
            _run_demo_from_real_dataset(model_path=args.model)
            return

        if args.json:
            print("[START] Running prediction on JSON input...", flush=True)
            payload = json.loads(args.json)
            preds = predict_records(payload, model_path=args.model)
        else:
            if not args.csv.is_file():
                raise FileNotFoundError(f"CSV file not found: {args.csv}")
            print(f"[START] Running prediction on CSV: {args.csv}", flush=True)
            df = pd.read_csv(args.csv, nrows=args.limit, low_memory=False)
            preds = predict_records(df, model_path=args.model)

        print(json.dumps(preds, indent=2), flush=True)

    except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[UNEXPECTED ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if "__cinit__" in str(exc) or "InconsistentVersionWarning" in str(exc):
            print(
                "[HINT] Saved model pickle version does not match your current scikit-learn. "
                "Re-run training with the same interpreter: .\\venv\\Scripts\\python.exe src\\train_models.py",
                file=sys.stderr,
                flush=True,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
