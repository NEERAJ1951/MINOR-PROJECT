"""Unified End-to-End ML Pipeline Orchestrator for AI-Based Cybersecurity Breach Prediction.

Reuses existing project modules without retraining models or touching frontend/backend:
  1. Verify dataset availability              (src.data_preprocessing)
  2. Verify trained model availability        (models/ + src.phase6_model_selection if comparison missing)
  3. Load existing preprocessing pipeline     (src.phase7_prediction_engine)
  4. Load best trained ML model               (models/best_model.pkl)
  5. Generate predictions on actual records   (src.phase7_prediction_engine)
  6. Perform attack category analysis         (src.security_analysis)
  7. Calculate risk scores & severity levels  (src.risk_assessment via Phase 7/8)
  8. Generate security summary JSON           (src.security_analysis)
  9. Generate attack analysis reports         (src.security_analysis)
 10. Generate visualization charts            (src.visualization)

By default, preserves up-to-date result files instead of overwriting them unnecessarily.
Pass --force to regenerate all downstream outputs from the existing trained model.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
VIZ_DIR = RESULTS_DIR / "visualizations"
MODELS_DIR = ROOT / "models"

REQUIRED_PACKAGES = ("pandas", "numpy", "sklearn", "joblib", "matplotlib")

PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
SECURITY_SUMMARY_JSON = RESULTS_DIR / "security_summary.json"
ATTACK_ANALYSIS_CSV = RESULTS_DIR / "attack_analysis.csv"
SECURITY_REPORT_TXT = RESULTS_DIR / "security_report.txt"
MODEL_COMPARISON_CSV = RESULTS_DIR / "model_comparison.csv"

EXPECTED_VIZ_FILES = (
    "attack_distribution_pie.png",
    "risk_level_bar.png",
    "attack_category_distribution.png",
    "model_performance_comparison.png",
    "risk_score_histogram.png",
    "confusion_matrix_heatmap.png",
)


def _check_dependencies() -> None:
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append("scikit-learn" if pkg == "sklearn" else pkg)
    if missing:
        raise ImportError(
            f"Missing required Python package(s): {', '.join(missing)}.\n"
            "Install them using: .\\venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        )


def _is_newer_than(target: Path, sources: list[Path]) -> bool:
    """Return True if target exists, is non-empty, and is at least as new as every source."""
    if not target.is_file() or target.stat().st_size == 0:
        return False
    target_mtime = target.stat().st_mtime
    return all(src.is_file() and target_mtime >= src.stat().st_mtime for src in sources)


def run_pipeline(strict_dataset: bool = False, force: bool = False) -> dict[str, Any]:
    """Execute all 10 ML pipeline stages with strict error propagation."""
    start_time = time.perf_counter()
    stage_status: list[tuple[str, str]] = []

    print("============================================================", flush=True)
    print("AI CYBERSECURITY BREACH PREDICTION — FULL ML PIPELINE", flush=True)
    print("============================================================", flush=True)

    _check_dependencies()

    from src.data_preprocessing import (
        LABEL_ENCODER_PATH,
        PREPROCESSOR_PATH,
        resolve_dataset_source,
    )
    from src.phase6_model_selection import main as run_phase6_selection
    from src.phase7_prediction_engine import (
        BEST_MODEL_PATH,
        load_phase7_artifacts,
        run_phase7_prediction,
    )
    from src.security_analysis import analyze_security
    from src.visualization import main as run_visualizations

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # STAGE 1: Verify dataset availability
    # --------------------------------------------------------
    print("\n[Stage 1/10] Verifying dataset availability...", flush=True)
    source_type, dataset_paths = resolve_dataset_source(strict=strict_dataset)
    primary_dataset = dataset_paths[0]
    print(f"  [OK] Dataset available ({source_type}): {primary_dataset}", flush=True)
    stage_status.append(("1. Verify dataset availability", "OK"))

    # --------------------------------------------------------
    # STAGE 2: Verify trained model availability
    # --------------------------------------------------------
    print("\n[Stage 2/10] Verifying trained model artifacts...", flush=True)
    required_model_files = [PREPROCESSOR_PATH, LABEL_ENCODER_PATH, BEST_MODEL_PATH]
    missing_models = [p for p in required_model_files if not p.is_file()]
    if missing_models:
        raise FileNotFoundError(
            "Required trained model artifact(s) missing:\n  - "
            + "\n  - ".join(str(p) for p in missing_models)
            + "\nRun training first: .\\venv\\Scripts\\python.exe src\\train_models.py"
        )

    available_candidates = [
        MODELS_DIR / name
        for name in (
            "decision_tree.pkl",
            "random_forest.pkl",
            "logistic_regression.pkl",
            "xgboost.pkl",
        )
        if (MODELS_DIR / name).is_file()
    ]
    print(f"  [OK] Found {len(available_candidates)} trained model file(s) in {MODELS_DIR}", flush=True)

    if force or not _is_newer_than(MODEL_COMPARISON_CSV, [primary_dataset, *available_candidates]):
        print("  [RUN] Generating/updating results/model_comparison.csv (no retraining)...", flush=True)
        run_phase6_selection()
        stage_status.append(("2. Verify trained models & comparison", "UPDATED"))
    else:
        print(f"  [OK] Existing up-to-date model comparison preserved: {MODEL_COMPARISON_CSV}", flush=True)
        stage_status.append(("2. Verify trained models & comparison", "PRESERVED"))

    # --------------------------------------------------------
    # STAGE 3 & 4: Load preprocessing pipeline & best trained model
    # --------------------------------------------------------
    print("\n[Stage 3/10] Loading existing preprocessing pipeline & verifying feature schema...", flush=True)
    artifacts = load_phase7_artifacts()
    stage_status.append(("3. Load preprocessing pipeline (no leakage)", "OK"))

    print("\n[Stage 4/10] Best trained ML model loaded and ready...", flush=True)
    print(
        f"  [OK] Active Best Model: {artifacts['best_model_name']} | "
        f"Features: {len(artifacts['feature_names'])} | Classes: {list(artifacts['label_encoder'].classes_)}",
        flush=True,
    )
    stage_status.append(("4. Load best trained ML model", "OK"))

    # --------------------------------------------------------
    # STAGE 5 & 7: Predictions + Risk Scores & Severity Levels
    # --------------------------------------------------------
    print("\n[Stage 5/10] Checking/generating predictions on actual dataset records...", flush=True)
    pred_sources = [primary_dataset, BEST_MODEL_PATH, PREPROCESSOR_PATH, LABEL_ENCODER_PATH]
    if force or not _is_newer_than(PREDICTIONS_CSV, pred_sources):
        run_phase7_prediction()
        stage_status.append(("5. Generate predictions (actual records)", "UPDATED"))
        stage_status.append(("7. Calculate risk scores & severity levels", "UPDATED"))
    else:
        print(
            f"  [OK] Existing up-to-date predictions preserved: {PREDICTIONS_CSV} "
            f"({PREDICTIONS_CSV.stat().st_size:,} bytes)",
            flush=True,
        )
        print("\n[Stage 7/10] Risk scores & severity levels verified in predictions.csv.", flush=True)
        stage_status.append(("5. Generate predictions (actual records)", "PRESERVED"))
        stage_status.append(("7. Calculate risk scores & severity levels", "PRESERVED"))

    # --------------------------------------------------------
    # STAGE 6, 8 & 9: Attack Category Analysis, Security Summary & Reports
    # --------------------------------------------------------
    print("\n[Stage 6/10] Performing attack category analysis & risk summary...", flush=True)
    print("[Stage 8/10] Generating/verifying security_summary.json...", flush=True)
    print("[Stage 9/10] Generating/verifying attack_analysis.csv & security_report.txt...", flush=True)
    analysis_targets = (SECURITY_SUMMARY_JSON, ATTACK_ANALYSIS_CSV, SECURITY_REPORT_TXT)
    if force or not all(_is_newer_than(t, [PREDICTIONS_CSV]) for t in analysis_targets):
        summary = analyze_security(PREDICTIONS_CSV)
        stage_status.append(("6. Attack category analysis", "UPDATED"))
        stage_status.append(("8. Generate security summary JSON", "UPDATED"))
        stage_status.append(("9. Generate attack analysis reports", "UPDATED"))
    else:
        summary = json.loads(SECURITY_SUMMARY_JSON.read_text(encoding="utf-8"))
        print("  [OK] Existing up-to-date security summary and reports preserved.", flush=True)
        stage_status.append(("6. Attack category analysis", "PRESERVED"))
        stage_status.append(("8. Generate security summary JSON", "PRESERVED"))
        stage_status.append(("9. Generate attack analysis reports", "PRESERVED"))

    # --------------------------------------------------------
    # STAGE 10: Generate Visualization Charts
    # --------------------------------------------------------
    print("\n[Stage 10/10] Generating/verifying visualization charts...", flush=True)
    viz_sources = [PREDICTIONS_CSV, ATTACK_ANALYSIS_CSV, MODEL_COMPARISON_CSV]
    viz_paths = [VIZ_DIR / name for name in EXPECTED_VIZ_FILES]
    if force or not all(_is_newer_than(p, viz_sources) for p in viz_paths):
        run_visualizations()
        stage_status.append(("10. Generate visualization charts", "UPDATED"))
    else:
        print(f"  [OK] All {len(viz_paths)} up-to-date charts preserved in {VIZ_DIR}", flush=True)
        stage_status.append(("10. Generate visualization charts", "PRESERVED"))

    # --------------------------------------------------------
    # FINAL OUTPUT VERIFICATION
    # --------------------------------------------------------
    required_outputs = [
        PREDICTIONS_CSV,
        SECURITY_SUMMARY_JSON,
        ATTACK_ANALYSIS_CSV,
        SECURITY_REPORT_TXT,
        MODEL_COMPARISON_CSV,
        *viz_paths,
    ]
    missing_outputs = [p for p in required_outputs if not p.is_file() or p.stat().st_size == 0]
    if missing_outputs:
        raise RuntimeError(
            "Pipeline finished but required output(s) are missing or empty:\n  - "
            + "\n  - ".join(str(p) for p in missing_outputs)
        )

    elapsed = time.perf_counter() - start_time
    print("\n============================================================", flush=True)
    print("FINAL PIPELINE COMPLETION SUMMARY", flush=True)
    print("============================================================", flush=True)
    for label, status in stage_status:
        print(f"  [{status:<9}] {label}", flush=True)

    print(f"\nDataset Source         : {primary_dataset}", flush=True)
    print(f"Best Model             : {artifacts['best_model_name']}", flush=True)
    print(f"Total Records Analyzed : {summary['total_records_analyzed']:,}", flush=True)
    print(f"Normal Records         : {summary['normal_records']:,}", flush=True)
    print(f"Suspicious Records     : {summary['suspicious_records']:,}", flush=True)
    print(f"Detected Attacks       : {summary['detected_attacks']:,}", flush=True)
    print(f"Avg Risk Score         : {summary['overall_average_risk_score']:.4f} / 100", flush=True)
    print(f"Elapsed Time           : {elapsed:.2f} s", flush=True)

    print("\nVerified Output Files:", flush=True)
    for out_path in required_outputs:
        print(f"  [VERIFIED] {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)

    print("\nCOMPLETE ML PIPELINE FINISHED SUCCESSFULLY!", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete integrated ML pipeline without retraining."
    )
    parser.add_argument(
        "--strict-dataset",
        action="store_true",
        help="Require dataset/processed/combined_dataset.csv or dataset/raw/*.csv.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate all downstream results even if existing outputs are up to date.",
    )
    args = parser.parse_args()

    try:
        run_pipeline(strict_dataset=args.strict_dataset, force=args.force)
    except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[PIPELINE FAILED] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as exc:
        print(
            f"\n[PIPELINE FAILED — UNEXPECTED ERROR] {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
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
