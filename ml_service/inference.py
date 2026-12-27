"""Reusable ML inference service for backend integration.

Public API:
    predict_log(log_record, models_dir=None, strict_features=False) -> dict

NOTE:
- This module performs single-record ML inference only. It does NOT claim live
  packet-capture / real-time monitoring and does NOT invent system identifiers.
- Model confidence reflects classifier certainty, NOT guaranteed breach probability.
- Detection does not equal prevention.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SERVICE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVICE_DIR.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from model_loader import load_model_bundle
from preprocessing import validate_and_preprocess

# Deterministic rule-based category impact profile (0-100 base risk + action).
_CATEGORY_PROFILES: list[tuple[tuple[str, ...], int, str]] = [
    (("benign", "normal"), 0, "Continue monitoring network activity."),
    (
        ("portscan", "port scan", "port scanning"),
        45,
        "Review connection patterns and investigate unexpected scanning activity.",
    ),
    (
        ("brute force", "patator", "ssh-patator", "ftp-patator"),
        60,
        "Review authentication logs and apply appropriate account protection measures.",
    ),
    (
        ("web attack", "xss", "sql injection"),
        70,
        "Inspect application/WAF logs and review input validation and endpoint exposure.",
    ),
    (
        ("ddos",),
        80,
        "Investigate unusual traffic volume and review network protection controls.",
    ),
    (
        ("dos", "slowloris", "slowhttptest", "hulk", "goldeneye"),
        75,
        "Investigate unusual traffic volume and review service availability and rate controls.",
    ),
    (
        ("bot", "botnet"),
        82,
        "Investigate potential command-and-control communication and review affected host logs.",
    ),
    (
        ("infiltration", "heartbleed"),
        90,
        "Initiate incident investigation procedures and audit affected network segments and credentials.",
    ),
]


def _is_benign(label: str) -> bool:
    norm = str(label).strip().lower()
    return norm == "benign" or norm.startswith("normal")


def _category_profile(label: str) -> tuple[int, str]:
    norm = str(label).strip().lower()
    for keywords, base_risk, action in _CATEGORY_PROFILES:
        if any(kw in norm for kw in keywords):
            return base_risk, action
    return (
        65,
        "Investigate flagged network activity and review relevant firewall and host logs.",
    )


def _score_to_severity(score: float) -> str:
    rounded = int(round(max(0.0, min(100.0, score))))
    if rounded <= 25:
        return "Low"
    if rounded <= 50:
        return "Medium"
    if rounded <= 75:
        return "High"
    return "Critical"


def _assess_risk(attack_category: str, confidence: float | None) -> tuple[str, float, str, str]:
    """Return (predicted_class, risk_score, severity, recommended_action)."""
    base_risk, action = _category_profile(attack_category)
    conf = confidence if confidence is not None else 0.5

    if _is_benign(attack_category):
        if confidence is not None and conf < 0.85:
            return (
                "Suspicious",
                12.0,
                _score_to_severity(12.0),
                "Traffic classified as normal with low confidence; continue monitoring and review if repeated.",
            )
        return ("Normal", 0.0, "Low", action)

    if confidence is not None and conf < 0.65:
        score = max(0.0, min(100.0, float(base_risk - 5.0)))
        return ("Suspicious", round(score, 2), _score_to_severity(score), action)

    certainty_adj = 5.0 if conf >= 0.85 else 0.0
    score = max(0.0, min(100.0, float(base_risk + certainty_adj)))
    return ("Attack", round(score, 2), _score_to_severity(score), action)


def predict_log(
    log_record: dict[str, Any],
    models_dir: str | Path | None = None,
    strict_features: bool = False,
) -> dict[str, Any]:
    """Predict traffic class, attack category, confidence, risk score, severity, and action.

    Args:
        log_record: Dictionary mapping CIC-IDS2017 feature names to numeric values.
        models_dir: Optional path to the folder containing best_model.pkl,
            preprocessor.pkl, and label_encoder.pkl. Defaults to <project_root>/models.
        strict_features: If True, raise ValueError if any training feature is missing.
            If False (default), missing/invalid cells are imputed using the saved pipeline.

    Returns:
        Dictionary with keys:
        - predicted_class ("Normal" | "Suspicious" | "Attack")
        - attack_category (str decoded from label_encoder.pkl)
        - confidence (float in [0, 1] or None if model lacks predict_proba)
        - risk_score (float in [0, 100])
        - severity ("Low" | "Medium" | "High" | "Critical")
        - recommended_action (str)
        - validation_notes (dict)
    """
    bundle = load_model_bundle(models_dir=models_dir)
    X_processed, notes = validate_and_preprocess(
        log_record=log_record,
        feature_names=bundle["feature_names"],
        pipeline=bundle["pipeline"],
        strict_features=strict_features,
    )

    model = bundle["model"]
    pred_idx = int(np.asarray(model.predict(X_processed), dtype=int)[0])
    attack_category = str(bundle["label_encoder"].inverse_transform([pred_idx])[0])

    confidence: float | None = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_processed)[0]
        confidence = round(float(np.max(probs)), 6)

    predicted_class, risk_score, severity, recommended_action = _assess_risk(
        attack_category=attack_category,
        confidence=confidence,
    )

    return {
        "predicted_class": predicted_class,
        "attack_category": attack_category,
        "confidence": confidence,
        "risk_score": risk_score,
        "severity": severity,
        "recommended_action": recommended_action,
        "validation_notes": notes,
    }


def _run_integration_tests() -> Path:
    """Verify predict_log() on actual held-out test records and edge cases."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "ml_integration_test.txt"

    dataset_candidates = (
        PROJECT_ROOT / "dataset" / "processed" / "combined_dataset.csv",
        PROJECT_ROOT / "dataset" / "cleaned_data.csv",
        PROJECT_ROOT / "MINOR-PROJECT" / "dataset" / "Processed" / "sample_data.csv",
    )
    dataset_path = next((p for p in dataset_candidates if p.is_file()), None)
    if dataset_path is None:
        raise FileNotFoundError("No real dataset found for ML integration testing.")

    bundle = load_model_bundle()
    target_col = bundle["target_col"]
    df = pd.read_csv(dataset_path, low_memory=False)
    df.columns = df.columns.str.strip()
    if target_col not in df.columns:
        raise ValueError(f"Expected target column '{target_col}' not found in {dataset_path}.")

    df = df.drop_duplicates()
    y = df[target_col].astype(str).str.strip()
    X = df.drop(columns=[target_col])

    stratify_y = y if int(y.value_counts().min()) >= 2 else None
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=stratify_y
    )
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    normal_idx = next(i for i, lbl in enumerate(y_test) if _is_benign(lbl))
    attack_idx = next((i for i, lbl in enumerate(y_test) if not _is_benign(lbl)), None)

    lines = [
        "============================================================",
        "ML SERVICE INTEGRATION TEST REPORT",
        "============================================================",
        f"Model Loaded  : {bundle['model_name']} ({bundle['model_path']})",
        f"Dataset Used  : {dataset_path}",
        f"Feature Count : {len(bundle['feature_names'])}",
        f"Known Classes : {bundle['class_names']}",
        "",
    ]

    passed = 0
    failed = 0

    def record(name: str, ok: bool, detail: str) -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            tag = "PASS"
        else:
            failed += 1
            tag = "FAIL"
        line = f"[{tag}] {name}\n{detail}\n"
        lines.append(line)
        print(line, flush=True)

    # Test 1: Held-out Normal record
    res_norm = predict_log(X_test.iloc[normal_idx].to_dict())
    record(
        f"Test 1 — Held-out Normal record (actual='{y_test.iloc[normal_idx]}')",
        res_norm["predicted_class"] == "Normal" and res_norm["attack_category"] == y_test.iloc[normal_idx],
        json.dumps(res_norm, indent=2),
    )

    # Test 2: Held-out Attack record
    if attack_idx is not None:
        res_atk = predict_log(X_test.iloc[attack_idx].to_dict())
        record(
            f"Test 2 — Held-out Attack record (actual='{y_test.iloc[attack_idx]}')",
            res_atk["predicted_class"] in ("Attack", "Suspicious")
            and res_atk["attack_category"] == y_test.iloc[attack_idx]
            and 0.0 <= res_atk["risk_score"] <= 100.0,
            json.dumps(res_atk, indent=2),
        )

    # Test 3: Target label stripping (target column must NOT be used as input)
    with_target = X_test.iloc[normal_idx].to_dict()
    with_target["Attack Type"] = "FAKE_INJECTED_LABEL"
    with_target["Label"] = "FAKE_INJECTED_LABEL"
    res_strip = predict_log(with_target)
    ignored = res_strip["validation_notes"]["ignored_target_columns"]
    record(
        "Test 3 — Target labels ignored/stripped from input",
        len(ignored) == 2 and res_strip["attack_category"] == y_test.iloc[normal_idx],
        json.dumps(res_strip, indent=2),
    )

    # Test 4: Missing & invalid values handled safely
    partial = {
        "Destination Port": "invalid_port",
        "Flow Packets/s": "inf",
        "Flow Duration": 1200,
    }
    res_partial = predict_log(partial)
    record(
        "Test 4 — Missing/invalid/infinite values imputed safely",
        res_partial["validation_notes"]["missing_feature_count"] > 0
        and len(res_partial["validation_notes"]["invalid_fields"]) == 2
        and 0.0 <= res_partial["risk_score"] <= 100.0,
        json.dumps(res_partial, indent=2),
    )

    # Test 5: Incompatible record properly rejected
    rejected = False
    err_detail = ""
    try:
        predict_log({"unrelated_column": "hello", "foo": 123})
    except ValueError as exc:
        rejected = True
        err_detail = f"Raised ValueError as expected: {exc}"
    record("Test 5 — Incompatible record rejected", rejected, err_detail)

    lines.append(f"SUMMARY: {passed} PASSED | {failed} FAILED")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved integration test report: {report_path} ({report_path.stat().st_size:,} bytes)", flush=True)
    if failed:
        sys.exit(1)
    return report_path


if __name__ == "__main__":
    _run_integration_tests()
