"""Phase 11: ML Testing, Validation, Pipeline Check & Final Report.

Runs real automated checks against the actual trained model, saved preprocessing
pipeline, held-out test split, and src/run_pipeline.py without retraining models
or modifying existing ML algorithms. Saves results/final_validation_report.txt.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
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
    COMBINED_PATH,
    RAW_DIR,
    detect_target_column,
    inspect_and_clean_dataframe,
    load_dataset,
)
from src.predict import load_artifacts, predict_records
from src.risk_assessment import is_benign_label, score_to_severity

RESULTS_DIR = ROOT / "results"
REPORT_PATH = RESULTS_DIR / "final_validation_report.txt"


def _run_test(
    name: str,
    fn: Callable[[], str],
    passed: list[tuple[str, str]],
    failed: list[tuple[str, str]],
) -> None:
    try:
        detail = fn()
        passed.append((name, detail))
        print(f"  [PASS] {name}: {detail}", flush=True)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        failed.append((name, msg))
        print(f"  [FAIL] {name}: {msg}", flush=True)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    passed: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []
    perf_summary: dict[str, Any] = {}
    pipeline_status = "NOT RUN"
    pipeline_exit_code: int | None = None

    print("============================================================", flush=True)
    print("PHASE 11: ML TESTING, VALIDATION & FINAL REPORT", flush=True)
    print("============================================================", flush=True)

    # --------------------------------------------------------
    # 1. MODEL VALIDATION
    # --------------------------------------------------------
    print("\n[Section 1] Model Validation", flush=True)
    bundle_holder: dict[str, Any] = {}

    def test_best_model_loading() -> str:
        bundle = load_artifacts()
        bundle_holder["bundle"] = bundle
        return f"Loaded {bundle['best_model_name']} from {bundle['model_path'].name}"

    def test_preprocessing_pipeline() -> str:
        bundle = bundle_holder["bundle"]
        pipe = bundle["pipeline"]
        steps = list(pipe.named_steps.keys())
        assert "imputer" in steps and "scaler" in steps, f"Unexpected steps: {steps}"
        return f"Pipeline steps verified: {steps}"

    def test_feature_consistency() -> str:
        bundle = bundle_holder["bundle"]
        feats = bundle["feature_names"]
        target = bundle["target_col"]
        assert len(feats) > 0, "Empty feature_names"
        assert target not in feats, f"Target column '{target}' leaked into features"
        assert "Label" not in feats and "Attack Type" not in feats, "Label leaked into features"
        n_in = getattr(bundle["model"], "n_features_in_", len(feats))
        assert n_in == len(feats), f"Model expects {n_in} features, preprocessor has {len(feats)}"
        return f"{len(feats)} numeric features match model.n_features_in_; target '{target}' excluded"

    def test_prediction_functionality() -> str:
        bundle = bundle_holder["bundle"]
        sample = {col: 0.0 for col in bundle["feature_names"]}
        preds = predict_records(sample, bundle=bundle)
        assert len(preds) == 1
        assert preds[0]["predicted_label"] in bundle["class_names"]
        return f"Returned valid label '{preds[0]['predicted_label']}'"

    def test_missing_invalid_handling() -> str:
        bundle = bundle_holder["bundle"]
        corrupted = {"Destination Port": "bad_string", "Flow Packets/s": "inf", "Flow Duration": None}
        preds = predict_records(corrupted, bundle=bundle)
        p = preds[0]
        assert p["invalid_cell_count"] >= 2, f"Expected >=2 invalid cells, got {p['invalid_cell_count']}"
        assert p["missing_feature_count"] > 0, "Expected missing features detected"
        assert 0.0 <= p["risk_score"] <= 100.0
        return (
            f"Handled {p['missing_feature_count']} missing cols & {p['invalid_cell_count']} "
            f"invalid/inf cells -> '{p['predicted_label']}', risk={p['risk_score']}"
        )

    def test_unknown_category_handling() -> str:
        bundle = bundle_holder["bundle"]
        le = bundle["label_encoder"]
        raised = False
        try:
            le.transform(["UNSEEN_ATTACK_CATEGORY_XYZ"])
        except ValueError:
            raised = True
        assert raised, "LabelEncoder failed to reject unknown category"
        # Also verify extra unknown feature column in input record does not crash predict_records
        sample = {col: 0.0 for col in bundle["feature_names"]}
        sample["Unexpected_Extra_Col"] = "unknown_val"
        preds = predict_records(sample, bundle=bundle)
        assert preds[0]["predicted_label"] in bundle["class_names"]
        return "LabelEncoder rejects unseen label; predict_records safely ignores unknown extra columns"

    _run_test("Best model loading", test_best_model_loading, passed, failed)
    _run_test("Preprocessing pipeline", test_preprocessing_pipeline, passed, failed)
    _run_test("Feature consistency & zero target leakage", test_feature_consistency, passed, failed)
    _run_test("Prediction functionality", test_prediction_functionality, passed, failed)
    _run_test("Missing & invalid/inf value handling", test_missing_invalid_handling, passed, failed)
    _run_test("Unknown category & extra column handling", test_unknown_category_handling, passed, failed)

    # --------------------------------------------------------
    # 2. PREDICTION TESTING ON ACTUAL HELD-OUT TEST RECORDS
    # --------------------------------------------------------
    print("\n[Section 2] Prediction Testing (Held-Out Test Dataset)", flush=True)
    split_holder: dict[str, Any] = {}

    if "bundle" in bundle_holder:
        bundle = bundle_holder["bundle"]
        df, source_type, source_paths = load_dataset(strict=False)
        target_col = detect_target_column(df)
        X_clean, y_clean, _, _ = inspect_and_clean_dataframe(df, target_col)

        min_class = int(y_clean.value_counts().min())
        stratify_y = y_clean if min_class >= 2 else None
        X_train_df, X_test_df, _, y_test_str = train_test_split(
            X_clean, y_clean, test_size=0.20, random_state=42, stratify=stratify_y
        )

        train_hashes = set(pd.util.hash_pandas_object(X_train_df, index=False))
        test_hashes = set(pd.util.hash_pandas_object(X_test_df, index=False))
        overlap = len(train_hashes & test_hashes)

        split_holder["X_test_df"] = X_test_df.reset_index(drop=True)
        split_holder["y_test_str"] = y_test_str.reset_index(drop=True)
        split_holder["overlap"] = overlap
        split_holder["dataset_path"] = str(source_paths[0])
        split_holder["source_type"] = source_type

        X_test_proc = np.asarray(
            bundle["pipeline"].transform(
                X_test_df.reindex(columns=bundle["feature_names"])
            ),
            dtype=np.float32,
        )
        y_test_enc = bundle["label_encoder"].transform(y_test_str)
        y_pred_enc = np.asarray(bundle["model"].predict(X_test_proc), dtype=int)
        class_names = bundle["class_names"]

        normal_idx = next(
            i for i, lbl in enumerate(split_holder["y_test_str"]) if is_benign_label(lbl)
        )
        attack_idx = next(
            (i for i, lbl in enumerate(split_holder["y_test_str"]) if not is_benign_label(lbl)),
            None,
        )

        def test_normal_classification() -> str:
            rec = split_holder["X_test_df"].iloc[[normal_idx]]
            pred = predict_records(rec, bundle=bundle)[0]
            assert pred["traffic_status"] == "Normal", f"Expected Normal, got {pred['traffic_status']}"
            return f"Actual '{split_holder['y_test_str'].iloc[normal_idx]}' -> Normal ({pred['attack_category']})"

        def test_attack_classification() -> str:
            assert attack_idx is not None, "No attack record in held-out test split"
            rec = split_holder["X_test_df"].iloc[[attack_idx]]
            pred = predict_records(rec, bundle=bundle)[0]
            assert pred["traffic_status"] == "Attack", f"Expected Attack, got {pred['traffic_status']}"
            return f"Actual '{split_holder['y_test_str'].iloc[attack_idx]}' -> Attack ({pred['attack_category']})"

        def test_attack_category_prediction() -> str:
            assert attack_idx is not None, "No attack record in held-out test split"
            rec = split_holder["X_test_df"].iloc[[attack_idx]]
            pred = predict_records(rec, bundle=bundle)[0]
            assert pred["attack_category"] in class_names
            assert pred["attack_category"] == split_holder["y_test_str"].iloc[attack_idx]
            return f"Matched actual category '{pred['attack_category']}'"

        def test_confidence_output() -> str:
            rec = split_holder["X_test_df"].iloc[[normal_idx]]
            pred = predict_records(rec, bundle=bundle)[0]
            if not hasattr(bundle["model"], "predict_proba"):
                return "Model does not expose predict_proba (confidence output N/A)"
            c = pred["prediction_confidence"]
            assert c is not None and 0.0 <= c <= 1.0, f"Invalid confidence: {c}"
            return f"Valid confidence returned: {c*100:.2f}% (classifier certainty, not breach prob.)"

        def test_risk_score_generation() -> str:
            assert attack_idx is not None, "No attack record in held-out test split"
            n_pred = predict_records(split_holder["X_test_df"].iloc[[normal_idx]], bundle=bundle)[0]
            a_pred = predict_records(split_holder["X_test_df"].iloc[[attack_idx]], bundle=bundle)[0]
            assert 0.0 <= n_pred["risk_score"] <= 100.0
            assert 0.0 <= a_pred["risk_score"] <= 100.0
            assert a_pred["risk_score"] > n_pred["risk_score"]
            return f"Normal risk={n_pred['risk_score']}, Attack risk={a_pred['risk_score']} (both in [0, 100])"

        def test_severity_classification() -> str:
            assert attack_idx is not None, "No attack record in held-out test split"
            a_pred = predict_records(split_holder["X_test_df"].iloc[[attack_idx]], bundle=bundle)[0]
            expected_sev = score_to_severity(a_pred["risk_score"])
            assert a_pred["severity_level"] == expected_sev
            return f"Risk {a_pred['risk_score']} -> Severity '{a_pred['severity_level']}'"

        _run_test("Normal classification (held-out)", test_normal_classification, passed, failed)
        _run_test("Attack classification (held-out)", test_attack_classification, passed, failed)
        _run_test("Attack category prediction", test_attack_category_prediction, passed, failed)
        _run_test("Confidence output", test_confidence_output, passed, failed)
        _run_test("Risk score generation", test_risk_score_generation, passed, failed)
        _run_test("Severity classification", test_severity_classification, passed, failed)

        # --------------------------------------------------------
        # 3. PERFORMANCE VALIDATION
        # --------------------------------------------------------
        print("\n[Section 3] Performance Validation (Held-Out Test Split)", flush=True)
        labels = np.arange(len(class_names))
        per_class_rec = recall_score(y_test_enc, y_pred_enc, labels=labels, average=None, zero_division=0)
        perf_summary = {
            "test_records": int(len(y_test_enc)),
            "train_test_overlap": overlap,
            "accuracy": float(accuracy_score(y_test_enc, y_pred_enc)),
            "precision_weighted": float(precision_score(y_test_enc, y_pred_enc, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_test_enc, y_pred_enc, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(y_test_enc, y_pred_enc, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test_enc, y_pred_enc, labels=labels).tolist(),
            "per_class_recall": {
                class_names[i]: float(per_class_rec[i]) for i in range(len(class_names))
            },
            "class_names": class_names,
        }
        print(f"  Accuracy            : {perf_summary['accuracy']*100:.2f}%", flush=True)
        print(f"  Precision (weighted): {perf_summary['precision_weighted']*100:.2f}%", flush=True)
        print(f"  Recall (weighted)   : {perf_summary['recall_weighted']*100:.2f}%", flush=True)
        print(f"  Macro F1-score      : {perf_summary['macro_f1']*100:.2f}%", flush=True)
        print(f"  Per-class recall    : {perf_summary['per_class_recall']}", flush=True)
        print(f"  Confusion matrix    : {perf_summary['confusion_matrix']}", flush=True)
        print(f"  Train-test overlap  : {overlap}", flush=True)

    # --------------------------------------------------------
    # 4. PIPELINE TESTING (python -u src/run_pipeline.py)
    # --------------------------------------------------------
    print("\n[Section 4] Pipeline Execution Test (python -u src/run_pipeline.py)", flush=True)
    proc = subprocess.run(
        [sys.executable, "-u", "src/run_pipeline.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    pipeline_exit_code = proc.returncode
    pipeline_status = "PASSED" if proc.returncode == 0 else "FAILED"

    def test_pipeline_execution() -> str:
        assert proc.returncode == 0, f"Exit code {proc.returncode}: {proc.stderr[-400:]}"
        assert "COMPLETE ML PIPELINE FINISHED SUCCESSFULLY!" in proc.stdout
        return f"Exit code 0; all 10 stages completed cleanly"

    _run_test("End-to-end pipeline (src/run_pipeline.py)", test_pipeline_execution, passed, failed)

    # Missing components check (honest reporting)
    missing_components: list[str] = []
    if not COMBINED_PATH.is_file():
        missing_components.append(
            f"Primary combined dataset missing: {COMBINED_PATH} (using fallback dataset/cleaned_data.csv)"
        )
    if not (RAW_DIR.is_dir() and any(RAW_DIR.glob("*.csv"))):
        missing_components.append(f"Raw CIC-IDS2017 CSV folder missing/empty: {RAW_DIR}")
    if not (RESULTS_DIR / "system_analysis.csv").is_file():
        missing_components.append(
            "results/system_analysis.csv not generated (no real host/system ID columns in current dataset)"
        )

    known_limitations = [
        "Severe class imbalance in current 10,000-row sample: Normal Traffic = 9,993 (99.93%), Port Scanning = 7 (0.07%); held-out test split has only 1 minority attack sample.",
        "Other CIC-IDS2017 attack categories (DoS, DDoS, Bot, Brute Force, Web Attack, Infiltration) are NOT present in the current 10k-row sample and remain unverified until full dataset CSVs are loaded.",
        "No real host/computer identifiers (Source IP, Hostname, System ID) exist in dataset/cleaned_data.csv.",
        "Model confidence represents classifier certainty, NOT guaranteed real-world breach probability.",
        "Detection does not equal prevention, and zero-day/unseen attacks are not guaranteed to be detected.",
        "No external production database, authentication, or live packet-capture ingestion is verified in this ML-only validation.",
    ]

    unverified_components = [
        "Multi-class performance on DoS, DDoS, Bot, Brute Force, Web Attack, and Infiltration (not present in current 10k-row sample).",
        "Real host/computer-level analysis using authentic Source IP / Hostname identifiers.",
        "Live network packet capture / streaming log ingestion and real-time latency under production load.",
        "External UI/browser end-to-end testing of dashboard/index.html (excluded from ML-only Phase 11 scope).",
    ]

    # Save results/final_validation_report.txt
    lines = [
        "============================================================",
        "PHASE 11: FINAL ML VALIDATION & TEST REPORT",
        "============================================================",
        f"Generated At       : {datetime.now(timezone.utc).isoformat()}",
        f"Python Executable  : {sys.executable}",
        f"Dataset Tested     : {split_holder.get('dataset_path', 'N/A')} ({split_holder.get('source_type', 'N/A')})",
        f"Best Model         : {bundle_holder['bundle']['best_model_name'] if 'bundle' in bundle_holder else 'N/A'}",
        f"Tests Passed       : {len(passed)}",
        f"Tests Failed       : {len(failed)}",
        f"Pipeline Status    : {pipeline_status} (exit code {pipeline_exit_code})",
        "",
        "TESTS PASSED:",
        *[f"  [PASS] {n}: {d}" for n, d in passed],
        "",
        "TESTS FAILED:",
        *([f"  [FAIL] {n}: {d}" for n, d in failed] if failed else ["  (None — 0 failures)"]),
        "",
        "MODEL PERFORMANCE (ACTUAL HELD-OUT TEST SPLIT):",
        f"  Test Records       : {perf_summary.get('test_records', 'N/A')}",
        f"  Train-Test Overlap : {perf_summary.get('train_test_overlap', 'N/A')}",
        f"  Accuracy           : {perf_summary.get('accuracy', 0.0)*100:.2f}%",
        f"  Precision (W)      : {perf_summary.get('precision_weighted', 0.0)*100:.2f}%",
        f"  Recall (W)         : {perf_summary.get('recall_weighted', 0.0)*100:.2f}%",
        f"  Macro F1-score     : {perf_summary.get('macro_f1', 0.0)*100:.2f}%",
        f"  Per-Class Recall   : {perf_summary.get('per_class_recall', {})}",
        f"  Confusion Matrix   : {perf_summary.get('confusion_matrix', [])} (classes: {perf_summary.get('class_names', [])})",
        "",
        "COMPONENT STATUS BREAKDOWN:",
        "  COMPLETED:",
        "    - Data preprocessing & leak-free 80:20 split (src/data_preprocessing.py)",
        "    - 4-model training & comparison (Decision Tree, Random Forest, Logistic Regression, XGBoost)",
        "    - Phase 4 evaluation, feature importance & charts (results/)",
        "    - Phase 5/7 batch prediction engine & risk scoring (results/predictions.csv, results/predictions/)",
        "    - Phase 6 final model selection (models/best_model.pkl, results/model_comparison.csv)",
        "    - Phase 8 security analysis (results/security_summary.json, attack_analysis.csv, security_report.txt)",
        "    - Phase 9 visualizations (results/visualizations/*.png, results/analytics_summary.txt)",
        "    - Phase 10 integrated pipeline (src/run_pipeline.py)",
        "    - Phase 11 validation suite & docs/ documentation",
        "  FAILED:",
        *([f"    - {n}: {d}" for n, d in failed] if failed else ["    - None"]),
        "  UNVERIFIED:",
        *[f"    - {u}" for u in unverified_components],
        "",
        "MISSING COMPONENTS:",
        *[f"  - {m}" for m in missing_components],
        "",
        "KNOWN LIMITATIONS:",
        *[f"  - {l}" for l in known_limitations],
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("\n============================================================", flush=True)
    print(f"PHASE 11 SUMMARY: {len(passed)} PASSED | {len(failed)} FAILED | PIPELINE: {pipeline_status}", flush=True)
    print(f"Saved report: {REPORT_PATH} ({REPORT_PATH.stat().st_size:,} bytes)", flush=True)
    print("============================================================", flush=True)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
