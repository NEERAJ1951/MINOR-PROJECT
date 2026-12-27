"""Phase 8: Security Analysis and Risk Assessment.

- Reads actual predictions from results/predictions.csv (no fake data, no retraining).
- Does NOT create frontend or backend and does NOT modify existing files.
- Generates system_analysis.csv ONLY if real system identifiers exist in the data.
  Never invents System 01, System 02, etc.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.risk_assessment import get_category_profile, is_benign_label

RESULTS_DIR = ROOT / "results"
PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
SUMMARY_JSON = RESULTS_DIR / "security_summary.json"
ATTACK_CSV = RESULTS_DIR / "attack_analysis.csv"
SYSTEM_CSV = RESULTS_DIR / "system_analysis.csv"
REPORT_TXT = RESULTS_DIR / "security_report.txt"

REQUIRED_COLUMNS = [
    "Record ID",
    "Predicted Class",
    "Attack Category",
    "Model Confidence",
    "Risk Score",
    "Severity",
]

REAL_SYSTEM_ID_COLUMNS = (
    "System ID",
    "Hostname",
    "Host",
    "Source IP",
    "Src IP",
    "Computer Name",
    "Device ID",
)

SEVERITY_RANK = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Critical": 4,
}


def load_and_validate_predictions(path: Path) -> pd.DataFrame:
    """Load results/predictions.csv and validate schema and non-empty content."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Predictions file not found: {path}\n"
            "Run Phase 7 first: .\\venv\\Scripts\\python.exe src\\phase7_prediction_engine.py"
        )

    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Predictions file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV in predictions file {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Predictions file contains 0 records: {path}")

    df.columns = df.columns.astype(str).str.strip()
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in {path}: {missing_cols}\n"
            f"Found columns: {df.columns.tolist()}"
        )

    df["Risk Score"] = pd.to_numeric(df["Risk Score"], errors="coerce")
    if df["Risk Score"].isna().all():
        raise ValueError("All values in 'Risk Score' column are invalid or missing.")

    df["Predicted Class"] = df["Predicted Class"].astype(str).str.strip()
    df["Attack Category"] = df["Attack Category"].astype(str).str.strip()
    df["Severity"] = df["Severity"].astype(str).str.strip().str.title()
    return df


def highest_severity(series: pd.Series) -> str:
    """Return the highest severity level present in a pandas Series."""
    cleaned = series.astype(str).str.strip().str.title()
    if cleaned.empty:
        return "Low"
    return max(cleaned.tolist(), key=lambda s: SEVERITY_RANK.get(s, 0))


def build_recommendations(
    attack_df: pd.DataFrame,
    suspicious_count: int,
    high_risk: int,
    critical_risk: int,
) -> list[str]:
    """Generate actionable recommendations strictly from actual findings."""
    recs: list[str] = []
    detected_attacks = attack_df.loc[
        ~attack_df["Attack Category"].map(is_benign_label)
    ]

    if critical_risk > 0:
        recs.append(
            f"CRITICAL: {critical_risk:,} critical-risk record(s) found — trigger incident "
            "investigation procedures immediately."
        )
    if high_risk > 0:
        recs.append(
            f"HIGH: {high_risk:,} high-risk record(s) found — prioritize triage and verify "
            "network exposure."
        )

    for _, row in detected_attacks.iterrows():
        cat = str(row["Attack Category"])
        cnt = int(row["Number of Detected Records"])
        _, action = get_category_profile(cat)
        recs.append(f"{cat} ({cnt:,} record(s), highest severity {row['Highest Severity']}): {action}")

    if suspicious_count > 0:
        recs.append(
            f"Suspicious activity ({suspicious_count:,} record(s)): review flagged traffic "
            "anomalies and low-confidence predictions before dismissing alerts."
        )

    if detected_attacks.empty and suspicious_count == 0:
        recs.append("No attack or suspicious traffic found — continue monitoring network activity.")

    recs.append(
        "Reminder: Detection does not equal prevention, and model confidence reflects classifier "
        "certainty rather than guaranteed attack probability."
    )
    return recs


def find_real_system_id_column(df: pd.DataFrame) -> str | None:
    """Check strictly for actual system/host identifiers — never invent placeholders."""
    for col in REAL_SYSTEM_ID_COLUMNS:
        if col in df.columns:
            non_empty = df[col].dropna().astype(str).str.strip()
            if (non_empty != "").any():
                return col
    return None


def analyze_security(predictions_path: Path = PREDICTIONS_CSV) -> dict[str, Any]:
    """Run Phase 8 security analysis and save all required reports."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_validate_predictions(predictions_path)

    total_records = int(len(df))
    normal_records = int((df["Predicted Class"] == "Normal").sum())
    suspicious_records = int((df["Predicted Class"] == "Suspicious").sum())
    detected_attacks = int((df["Predicted Class"] == "Attack").sum())

    low_risk = int((df["Severity"] == "Low").sum())
    medium_risk = int((df["Severity"] == "Medium").sum())
    high_risk = int((df["Severity"] == "High").sum())
    critical_risk = int((df["Severity"] == "Critical").sum())

    avg_risk_score = round(float(df["Risk Score"].dropna().mean()), 4)

    # Per-category analysis across all actual categories in predictions.csv.
    cat_rows: list[dict[str, Any]] = []
    for cat, grp in df.groupby("Attack Category", sort=True):
        cat_rows.append(
            {
                "Attack Category": str(cat),
                "Number of Detected Records": int(len(grp)),
                "Average Risk Score": round(float(grp["Risk Score"].dropna().mean()), 4),
                "Highest Severity": highest_severity(grp["Severity"]),
            }
        )
    attack_df = pd.DataFrame(cat_rows).sort_values(
        by=["Average Risk Score", "Number of Detected Records"],
        ascending=False,
    ).reset_index(drop=True)
    attack_df.to_csv(ATTACK_CSV, index=False)

    # System-wise analysis ONLY if valid real system identifiers exist in predictions.csv.
    sys_col = find_real_system_id_column(df)
    system_analysis_generated = False
    system_note = (
        "No valid system/host identifier column (e.g., System ID, Hostname, Source IP) "
        "exists in results/predictions.csv. Skipped results/system_analysis.csv rather "
        "than inventing System 01, System 02, etc."
    )
    if sys_col is not None:
        sys_rows: list[dict[str, Any]] = []
        for sys_id, grp in df.groupby(df[sys_col].astype(str).str.strip(), sort=True):
            if not sys_id:
                continue
            sys_rows.append(
                {
                    "System ID": sys_id,
                    "Total Records": int(len(grp)),
                    "Normal Records": int((grp["Predicted Class"] == "Normal").sum()),
                    "Suspicious Records": int((grp["Predicted Class"] == "Suspicious").sum()),
                    "Detected Attacks": int((grp["Predicted Class"] == "Attack").sum()),
                    "Average Risk Score": round(float(grp["Risk Score"].dropna().mean()), 4),
                    "Highest Severity": highest_severity(grp["Severity"]),
                }
            )
        if sys_rows:
            pd.DataFrame(sys_rows).to_csv(SYSTEM_CSV, index=False)
            system_analysis_generated = True
            system_note = f"Generated from real identifier column '{sys_col}'."

    recommendations = build_recommendations(
        attack_df=attack_df,
        suspicious_count=suspicious_records,
        high_risk=high_risk,
        critical_risk=critical_risk,
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    summary: dict[str, Any] = {
        "generated_at": generated_at,
        "source_predictions_file": str(predictions_path),
        "total_records_analyzed": total_records,
        "normal_records": normal_records,
        "suspicious_records": suspicious_records,
        "detected_attacks": detected_attacks,
        "low_risk_records": low_risk,
        "medium_risk_records": medium_risk,
        "high_risk_records": high_risk,
        "critical_risk_records": critical_risk,
        "overall_average_risk_score": avg_risk_score,
        "attack_categories": cat_rows,
        "system_analysis_generated": system_analysis_generated,
        "system_analysis_note": system_note,
        "recommendations": recommendations,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build readable security_report.txt
    report_lines = [
        "============================================================",
        "PHASE 8: SECURITY ANALYSIS & RISK ASSESSMENT REPORT",
        "============================================================",
        f"Generated At               : {generated_at}",
        f"Source Predictions File    : {predictions_path}",
        f"Total Records Analyzed     : {total_records:,}",
        f"Normal Records             : {normal_records:,}",
        f"Suspicious Records         : {suspicious_records:,}",
        f"Detected Attacks           : {detected_attacks:,}",
        f"Low-Risk Records           : {low_risk:,}",
        f"Medium-Risk Records        : {medium_risk:,}",
        f"High-Risk Records          : {high_risk:,}",
        f"Critical-Risk Records      : {critical_risk:,}",
        f"Overall Average Risk Score : {avg_risk_score:.4f} / 100",
        "",
        "ATTACK CATEGORY ANALYSIS:",
        attack_df.to_string(index=False),
        "",
        "SYSTEM-WISE ANALYSIS:",
        system_note,
        "",
        "RECOMMENDATIONS (based on actual findings):",
        *[f"  - {rec}" for rec in recommendations],
    ]
    REPORT_TXT.write_text("\n".join(report_lines), encoding="utf-8")

    # Terminal summary
    print("============================================================", flush=True)
    print("PHASE 8: SECURITY ANALYSIS & RISK ASSESSMENT SUMMARY", flush=True)
    print("============================================================", flush=True)
    print(f"Total Records Analyzed     : {total_records:,}", flush=True)
    print(f"Normal Records             : {normal_records:,}", flush=True)
    print(f"Suspicious Records         : {suspicious_records:,}", flush=True)
    print(f"Detected Attacks           : {detected_attacks:,}", flush=True)
    print(f"Low-Risk Records           : {low_risk:,}", flush=True)
    print(f"Medium-Risk Records        : {medium_risk:,}", flush=True)
    print(f"High-Risk Records          : {high_risk:,}", flush=True)
    print(f"Critical-Risk Records      : {critical_risk:,}", flush=True)
    print(f"Overall Average Risk Score : {avg_risk_score:.4f} / 100", flush=True)
    print("\nAttack Category Breakdown:", flush=True)
    print(attack_df.to_string(index=False), flush=True)
    print(f"\nSystem-wise Analysis: {system_note}", flush=True)
    print("\nRecommendations:", flush=True)
    for rec in recommendations:
        print(f"  - {rec}", flush=True)

    print("\nSaved Output Files:", flush=True)
    saved = [SUMMARY_JSON, ATTACK_CSV, REPORT_TXT]
    if system_analysis_generated:
        saved.append(SYSTEM_CSV)
    for out_path in saved:
        print(f"  [SAVED] {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)
    print("\nPHASE 8 COMPLETED SUCCESSFULLY!", flush=True)
    return summary


def main() -> None:
    try:
        analyze_security()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
