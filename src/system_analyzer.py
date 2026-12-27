"""Preloaded dataset analysis, honest system identification, and SQLite persistence.

IMPORTANT SYSTEM-IDENTIFICATION NOTE:
CIC-IDS2017 processed CSV files (such as sample_data.csv / cleaned_data.csv) do NOT
contain real computer/host identifiers (no hostname, MAC, or IP columns). This module
NEVER invents fake computer identities or treats individual rows as separate PCs.

- If a dataset includes a real host identifier column (Source IP, Src IP, Host,
  Hostname, System ID), records are grouped by that real identifier.
- Otherwise, records are transparently grouped into four deterministic logical
  network-traffic segments (System 01 - System 04) by Destination Port service tier,
  explicitly marked with is_real_host_id = False and a clear limitation note.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import MODELS_DIR, resolve_dataset_source
from src.predict import load_artifacts
from src.risk_assessment import (
    compute_record_risk,
    compute_system_risk,
    is_benign_label,
)

REPORTS_DIR = ROOT / "reports"
DB_PATH = REPORTS_DIR / "security_analysis.db"
COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"

REAL_HOST_CANDIDATES = ("System ID", "Hostname", "Host", "Source IP", "Src IP")

# Deterministic logical segments by Destination Port when real host IDs are absent.
PORT_SEGMENTS = [
    ("system-01", "System 01", "Web / HTTP(S) Services (ports 80, 443, 8000, 8080, 8443)"),
    (
        "system-02",
        "System 02",
        "Remote Access & Core Infra (ports 20, 21, 22, 23, 25, 53, 110, 143, 445, 3389, 5900)",
    ),
    ("system-03", "System 03", "Registered App & DB Services (ports 1024-49151)"),
    ("system-04", "System 04", "Ephemeral & Other Traffic (remaining ports)"),
]

WEB_PORTS = {80, 443, 8000, 8080, 8443}
CORE_PORTS = {20, 21, 22, 23, 25, 53, 110, 143, 445, 3389, 5900}

LIMITATION_NOTE = (
    "Dataset limitation: This CIC-IDS2017 CSV does not contain real host identifiers "
    "(no Source IP, Hostname, or System ID column). Individual rows are NOT treated as "
    "separate computers. System 01-04 represent deterministic logical service-tier "
    "segments grouped by Destination Port for structured analysis and can switch "
    "automatically to real host identifiers when live network logs include them."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS analysis_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            dataset_path TEXT NOT NULL,
            dataset_mtime REAL NOT NULL,
            model_name TEXT NOT NULL,
            model_mtime REAL NOT NULL,
            total_records INTEGER NOT NULL,
            normal_count INTEGER NOT NULL,
            attack_count INTEGER NOT NULL,
            suspicious_count INTEGER NOT NULL,
            critical_count INTEGER NOT NULL,
            overall_risk_score REAL NOT NULL,
            overall_severity TEXT NOT NULL,
            model_accuracy REAL,
            macro_f1 REAL,
            attack_categories_json TEXT NOT NULL,
            mapping_method TEXT NOT NULL,
            is_real_host_id INTEGER NOT NULL,
            limitation_note TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS system_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            system_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            segment_description TEXT NOT NULL,
            mapping_method TEXT NOT NULL,
            is_real_host_id INTEGER NOT NULL,
            security_status TEXT NOT NULL,
            threat_detection TEXT NOT NULL,
            total_records INTEGER NOT NULL,
            normal_count INTEGER NOT NULL,
            attack_count INTEGER NOT NULL,
            suspicious_count INTEGER NOT NULL,
            risk_score REAL NOT NULL,
            severity_level TEXT NOT NULL,
            detected_attack_category TEXT NOT NULL,
            attack_breakdown_json TEXT NOT NULL,
            avg_model_confidence REAL,
            max_attack_confidence REAL,
            recommended_action TEXT NOT NULL,
            FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS security_alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            system_id TEXT NOT NULL,
            system_name TEXT NOT NULL,
            record_index INTEGER NOT NULL,
            destination_port INTEGER,
            flow_duration REAL,
            status TEXT NOT NULL,
            attack_category TEXT NOT NULL,
            model_confidence REAL,
            risk_score REAL NOT NULL,
            severity_level TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            recommended_action TEXT NOT NULL,
            FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS attack_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            recorded_at TEXT NOT NULL,
            total_records INTEGER NOT NULL,
            normal_count INTEGER NOT NULL,
            attack_count INTEGER NOT NULL,
            suspicious_count INTEGER NOT NULL,
            critical_count INTEGER NOT NULL,
            overall_risk_score REAL NOT NULL,
            overall_severity TEXT NOT NULL,
            attack_categories_json TEXT NOT NULL,
            FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id)
        );
        """
    )
    conn.commit()


def _assign_port_segment(port_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Map Destination Port values to deterministic logical segments (System 01-04)."""
    ports = pd.to_numeric(port_series, errors="coerce").fillna(-1).astype(int)

    cond_web = ports.isin(WEB_PORTS)
    cond_core = ports.isin(CORE_PORTS)
    cond_app = (~cond_web) & (~cond_core) & (ports >= 1024) & (ports <= 49151)

    sys_ids = np.select(
        [cond_web, cond_core, cond_app],
        ["system-01", "system-02", "system-03"],
        default="system-04",
    )
    sys_names = np.select(
        [cond_web, cond_core, cond_app],
        ["System 01", "System 02", "System 03"],
        default="System 04",
    )
    sys_descs = np.select(
        [cond_web, cond_core, cond_app],
        [
            PORT_SEGMENTS[0][2],
            PORT_SEGMENTS[1][2],
            PORT_SEGMENTS[2][2],
        ],
        default=PORT_SEGMENTS[3][2],
    )
    return (
        pd.Series(sys_ids, index=port_series.index),
        pd.Series(sys_names, index=port_series.index),
        pd.Series(sys_descs, index=port_series.index),
    )


def _get_latest_run_meta(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT run_id, dataset_path, dataset_mtime, model_mtime "
        "FROM analysis_runs ORDER BY run_id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    return {
        "run_id": row[0],
        "dataset_path": row[1],
        "dataset_mtime": row[2],
        "model_mtime": row[3],
    }


def run_analysis(force: bool = False, max_alerts_stored: int = 500) -> dict[str, Any]:
    """Load preloaded dataset and best model, run analysis once, and cache in SQLite."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _, paths = resolve_dataset_source(strict=False)
    primary_dataset_path = paths[0]
    dataset_mtime = primary_dataset_path.stat().st_mtime
    model_mtime = BEST_MODEL_PATH.stat().st_mtime if BEST_MODEL_PATH.is_file() else 0.0

    with sqlite3.connect(DB_PATH) as conn:
        _init_db(conn)
        latest = _get_latest_run_meta(conn)
        if (
            not force
            and latest is not None
            and latest["dataset_path"] == str(primary_dataset_path)
            and abs(latest["dataset_mtime"] - dataset_mtime) < 1e-6
            and abs(latest["model_mtime"] - model_mtime) < 1e-6
        ):
            print(
                f"[CACHE] Using existing analysis run #{latest['run_id']} from {DB_PATH} "
                "(dataset and model unchanged)."
            )
            return get_overview()

    print("\n============================================================")
    print("PRELOADED SECURITY ANALYSIS & SYSTEM-WISE ASSESSMENT")
    print("============================================================")

    bundle = load_artifacts(model_path=BEST_MODEL_PATH)
    model = bundle["model"]
    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]
    feature_names: list[str] = bundle["feature_names"]
    metadata = bundle["metadata"]
    best_model_name = metadata.get("best_model_name", type(model).__name__)

    frames = []
    for p in paths:
        df_part = pd.read_csv(p, low_memory=False)
        df_part.columns = df_part.columns.str.strip()
        frames.append(df_part)
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    print(f"Dataset loaded : {primary_dataset_path} ({len(df):,} records)")
    print(f"Best ML model  : {best_model_name}")

    # Align features identically to training preprocessing pipeline.
    aligned_cols: dict[str, pd.Series] = {}
    for col in feature_names:
        if col in df.columns:
            num = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            aligned_cols[col] = num
        else:
            aligned_cols[col] = pd.Series(np.nan, index=df.index, dtype=np.float64)

    X_aligned = pd.DataFrame(aligned_cols, index=df.index)
    X_processed = np.asarray(pipeline.transform(X_aligned), dtype=np.float32)

    pred_indices = np.asarray(model.predict(X_processed), dtype=int)
    pred_labels = pd.Series(label_encoder.inverse_transform(pred_indices), index=df.index).astype(str)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_processed)
        confidences = pd.Series(np.max(probs, axis=1), index=df.index, dtype=np.float64)
    else:
        confidences = pd.Series(np.nan, index=df.index, dtype=np.float64)

    # Identify anomaly signals from actual traffic rate distributions (99th percentile).
    anomaly_mask = pd.Series(False, index=df.index)
    for rate_col in ("Flow Packets/s", "Flow Bytes/s"):
        if rate_col in df.columns:
            vals = pd.to_numeric(df[rate_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            finite_vals = vals.dropna()
            if not finite_vals.empty:
                p99 = float(np.percentile(finite_vals, 99))
                anomaly_mask = anomaly_mask | (vals >= p99)

    is_benign_mask = pred_labels.map(is_benign_label)
    is_attack_mask = ~is_benign_mask
    is_low_conf_mask = confidences.notna() & (
        (is_benign_mask & (confidences < 0.85)) | (is_attack_mask & (confidences < 0.70))
    )
    is_suspicious_mask = is_low_conf_mask | (is_benign_mask & anomaly_mask)

    # System identification layer (real host ID if available, otherwise documented port-tier layer).
    real_host_col = next((c for c in REAL_HOST_CANDIDATES if c in df.columns), None)
    if real_host_col:
        mapping_method = f"real_host_identifier ({real_host_col})"
        is_real_host_id = True
        limitation_note = f"Records grouped by real dataset host column '{real_host_col}'."
        host_vals = df[real_host_col].astype(str).str.strip().replace("", "unknown-host")
        top_hosts = host_vals.value_counts().head(4).index.tolist()
        sys_id_series = host_vals.where(host_vals.isin(top_hosts), "other-hosts")
        sys_name_series = sys_id_series
        sys_desc_series = pd.Series(f"Grouped by real {real_host_col}", index=df.index)
    elif "Destination Port" in df.columns:
        mapping_method = "destination_port_service_tier"
        is_real_host_id = False
        limitation_note = LIMITATION_NOTE
        sys_id_series, sys_name_series, sys_desc_series = _assign_port_segment(df["Destination Port"])
        print(f"\n[NOTE] {LIMITATION_NOTE}\n")
    else:
        raise ValueError(
            "Dataset has neither a real host identifier column nor 'Destination Port' "
            "for structured system-wise grouping."
        )

    work_df = pd.DataFrame(
        {
            "record_index": df.index,
            "system_id": sys_id_series,
            "system_name": sys_name_series,
            "segment_description": sys_desc_series,
            "destination_port": (
                pd.to_numeric(df["Destination Port"], errors="coerce")
                if "Destination Port" in df.columns
                else np.nan
            ),
            "flow_duration": (
                pd.to_numeric(df["Flow Duration"], errors="coerce")
                if "Flow Duration" in df.columns
                else np.nan
            ),
            "pred_label": pred_labels,
            "is_attack": is_attack_mask,
            "is_suspicious": is_suspicious_mask,
            "is_anomaly": anomaly_mask,
            "confidence": confidences,
        }
    )

    total_records = int(len(work_df))
    normal_count = int((~work_df["is_attack"]).sum())
    attack_count = int(work_df["is_attack"].sum())
    suspicious_count = int(work_df["is_suspicious"].sum())

    attack_category_counts = (
        work_df["pred_label"].value_counts().to_dict()
    )
    attack_only_counts = {
        str(k): int(v) for k, v in attack_category_counts.items() if not is_benign_label(str(k))
    }

    # Build system-wise summaries (always include System 01-04 when using port-tier mapping).
    system_rows: list[dict[str, Any]] = []
    if not is_real_host_id:
        ordered_systems = [(sid, sname, sdesc) for sid, sname, sdesc in PORT_SEGMENTS]
    else:
        unique_ids = work_df["system_id"].value_counts().index.tolist()
        ordered_systems = [(uid, uid, f"Real host: {uid}") for uid in unique_ids]

    for sid, sname, sdesc in ordered_systems:
        sub = work_df.loc[work_df["system_id"] == sid]
        sub_total = int(len(sub))
        sub_attacks = int(sub["is_attack"].sum())
        sub_normal = sub_total - sub_attacks
        sub_susp = int(sub["is_suspicious"].sum())

        sub_attack_cats = {
            str(k): int(v)
            for k, v in sub.loc[sub["is_attack"], "pred_label"].value_counts().items()
        }
        dominant_attack = (
            max(sub_attack_cats.items(), key=lambda kv: kv[1])[0]
            if sub_attack_cats
            else "None Detected"
        )
        risk = compute_system_risk(
            total_records=sub_total,
            attack_count=sub_attacks,
            suspicious_count=sub_susp,
            dominant_attack_category=None if dominant_attack == "None Detected" else dominant_attack,
            attack_categories_counts=sub_attack_cats,
        )

        avg_conf = (
            round(float(sub["confidence"].dropna().mean()), 6)
            if sub["confidence"].notna().any()
            else None
        )
        max_atk_conf = (
            round(float(sub.loc[sub["is_attack"], "confidence"].dropna().max()), 6)
            if sub_attacks > 0 and sub.loc[sub["is_attack"], "confidence"].notna().any()
            else None
        )

        if sub_attacks > 0:
            sec_status = "Threat Detected" if risk["severity_level"] in ("High", "Critical") else "Warning"
            threat_detection = f"{sub_attacks:,} attack flow(s) detected"
        elif sub_susp > 0:
            sec_status = "Monitoring"
            threat_detection = f"{sub_susp:,} suspicious flow(s) flagged"
        else:
            sec_status = "Secure"
            threat_detection = "No attacks detected"

        system_rows.append(
            {
                "system_id": sid,
                "display_name": sname,
                "segment_description": sdesc,
                "mapping_method": mapping_method,
                "is_real_host_id": int(is_real_host_id),
                "security_status": sec_status,
                "threat_detection": threat_detection,
                "total_records": sub_total,
                "normal_count": sub_normal,
                "attack_count": sub_attacks,
                "suspicious_count": sub_susp,
                "risk_score": risk["risk_score"],
                "severity_level": risk["severity_level"],
                "detected_attack_category": dominant_attack,
                "attack_breakdown_json": json.dumps(sub_attack_cats),
                "avg_model_confidence": avg_conf,
                "max_attack_confidence": max_atk_conf,
                "recommended_action": risk["recommended_action"],
            }
        )

    # Build real alerts: all detected attacks first, then top suspicious records up to cap.
    alerts_to_insert: list[dict[str, Any]] = []
    created_at = _utc_now_iso()
    critical_count = 0

    attack_df = work_df.loc[work_df["is_attack"]].copy()
    susp_df = work_df.loc[(~work_df["is_attack"]) & work_df["is_suspicious"]].copy()
    susp_df = susp_df.sort_values(by="confidence", ascending=True, na_position="last")

    # Compute critical count over ALL detected attacks (accurate even if alert storage is capped).
    for _, row in attack_df.iterrows():
        rec_risk = compute_record_risk(
            predicted_label=str(row["pred_label"]),
            model_confidence=None if pd.isna(row["confidence"]) else float(row["confidence"]),
            is_suspicious_anomaly=bool(row["is_anomaly"]),
        )
        if rec_risk["severity_level"] == "Critical":
            critical_count += 1
        if len(alerts_to_insert) < max_alerts_stored:
            alerts_to_insert.append(
                {
                    "created_at": created_at,
                    "system_id": str(row["system_id"]),
                    "system_name": str(row["system_name"]),
                    "record_index": int(row["record_index"]),
                    "destination_port": None if pd.isna(row["destination_port"]) else int(row["destination_port"]),
                    "flow_duration": None if pd.isna(row["flow_duration"]) else float(row["flow_duration"]),
                    "status": "Attack",
                    "attack_category": str(row["pred_label"]),
                    "model_confidence": None if pd.isna(row["confidence"]) else round(float(row["confidence"]), 6),
                    "risk_score": rec_risk["risk_score"],
                    "severity_level": rec_risk["severity_level"],
                    "alert_type": "Detected Attack",
                    "recommended_action": rec_risk["recommended_action"],
                }
            )

    remaining_slots = max(0, max_alerts_stored - len(alerts_to_insert))
    for _, row in susp_df.head(remaining_slots).iterrows():
        rec_risk = compute_record_risk(
            predicted_label=str(row["pred_label"]),
            model_confidence=None if pd.isna(row["confidence"]) else float(row["confidence"]),
            is_suspicious_anomaly=bool(row["is_anomaly"]),
        )
        alerts_to_insert.append(
            {
                "created_at": created_at,
                "system_id": str(row["system_id"]),
                "system_name": str(row["system_name"]),
                "record_index": int(row["record_index"]),
                "destination_port": None if pd.isna(row["destination_port"]) else int(row["destination_port"]),
                "flow_duration": None if pd.isna(row["flow_duration"]) else float(row["flow_duration"]),
                "status": "Suspicious",
                "attack_category": str(row["pred_label"]),
                "model_confidence": None if pd.isna(row["confidence"]) else round(float(row["confidence"]), 6),
                "risk_score": rec_risk["risk_score"],
                "severity_level": rec_risk["severity_level"],
                "alert_type": "Suspicious Activity",
                "recommended_action": rec_risk["recommended_action"],
            }
        )

    overall_risk = compute_system_risk(
        total_records=total_records,
        attack_count=attack_count,
        suspicious_count=suspicious_count,
        dominant_attack_category=(
            max(attack_only_counts.items(), key=lambda kv: kv[1])[0]
            if attack_only_counts
            else None
        ),
        attack_categories_counts=attack_only_counts,
    )

    model_accuracy = metadata.get("accuracy")
    macro_f1 = metadata.get("macro_f1")

    with sqlite3.connect(DB_PATH) as conn:
        _init_db(conn)
        cur = conn.execute(
            """
            INSERT INTO analysis_runs (
                created_at, dataset_path, dataset_mtime, model_name, model_mtime,
                total_records, normal_count, attack_count, suspicious_count,
                critical_count, overall_risk_score, overall_severity,
                model_accuracy, macro_f1, attack_categories_json,
                mapping_method, is_real_host_id, limitation_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                str(primary_dataset_path),
                dataset_mtime,
                best_model_name,
                model_mtime,
                total_records,
                normal_count,
                attack_count,
                suspicious_count,
                critical_count,
                overall_risk["risk_score"],
                overall_risk["severity_level"],
                float(model_accuracy) if model_accuracy is not None else None,
                float(macro_f1) if macro_f1 is not None else None,
                json.dumps({str(k): int(v) for k, v in attack_category_counts.items()}),
                mapping_method,
                int(is_real_host_id),
                limitation_note,
            ),
        )
        run_id = int(cur.lastrowid)

        for sys_row in system_rows:
            conn.execute(
                """
                INSERT INTO system_summaries (
                    run_id, system_id, display_name, segment_description,
                    mapping_method, is_real_host_id, security_status, threat_detection,
                    total_records, normal_count, attack_count, suspicious_count,
                    risk_score, severity_level, detected_attack_category,
                    attack_breakdown_json, avg_model_confidence, max_attack_confidence,
                    recommended_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    sys_row["system_id"],
                    sys_row["display_name"],
                    sys_row["segment_description"],
                    sys_row["mapping_method"],
                    sys_row["is_real_host_id"],
                    sys_row["security_status"],
                    sys_row["threat_detection"],
                    sys_row["total_records"],
                    sys_row["normal_count"],
                    sys_row["attack_count"],
                    sys_row["suspicious_count"],
                    sys_row["risk_score"],
                    sys_row["severity_level"],
                    sys_row["detected_attack_category"],
                    sys_row["attack_breakdown_json"],
                    sys_row["avg_model_confidence"],
                    sys_row["max_attack_confidence"],
                    sys_row["recommended_action"],
                ),
            )

        for alert in alerts_to_insert:
            conn.execute(
                """
                INSERT INTO security_alerts (
                    run_id, created_at, system_id, system_name, record_index,
                    destination_port, flow_duration, status, attack_category,
                    model_confidence, risk_score, severity_level,
                    alert_type, recommended_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    alert["created_at"],
                    alert["system_id"],
                    alert["system_name"],
                    alert["record_index"],
                    alert["destination_port"],
                    alert["flow_duration"],
                    alert["status"],
                    alert["attack_category"],
                    alert["model_confidence"],
                    alert["risk_score"],
                    alert["severity_level"],
                    alert["alert_type"],
                    alert["recommended_action"],
                ),
            )

        conn.execute(
            """
            INSERT INTO attack_history (
                run_id, recorded_at, total_records, normal_count, attack_count,
                suspicious_count, critical_count, overall_risk_score,
                overall_severity, attack_categories_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_at,
                total_records,
                normal_count,
                attack_count,
                suspicious_count,
                critical_count,
                overall_risk["risk_score"],
                overall_risk["severity_level"],
                json.dumps({str(k): int(v) for k, v in attack_category_counts.items()}),
            ),
        )
        conn.commit()

    print(f"Total analyzed : {total_records:,}")
    print(f"Normal traffic : {normal_count:,}")
    print(f"Attacks found  : {attack_count:,}")
    print(f"Suspicious     : {suspicious_count:,}")
    print(f"Critical       : {critical_count:,}")
    print(f"Overall risk   : {overall_risk['risk_score']} ({overall_risk['severity_level']})")
    print(f"Alerts stored  : {len(alerts_to_insert)}")
    print(f"Saved DB       : {DB_PATH}")
    return get_overview()


def _connect_readonly() -> sqlite3.Connection:
    if not DB_PATH.is_file():
        run_analysis(force=False)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_overview() -> dict[str, Any]:
    with _connect_readonly() as conn:
        row = conn.execute(
            "SELECT * FROM analysis_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        if not row:
            raise RuntimeError("No analysis results available in database.")
        return {
            "run_id": row["run_id"],
            "analyzed_at": row["created_at"],
            "dataset_path": row["dataset_path"],
            "total_records_analyzed": row["total_records"],
            "normal_traffic": row["normal_count"],
            "detected_attacks": row["attack_count"],
            "suspicious_activities": row["suspicious_count"],
            "critical_threats": row["critical_count"],
            "overall_risk_score": row["overall_risk_score"],
            "overall_severity": row["overall_severity"],
            "best_performing_model": row["model_name"],
            "model_accuracy": row["model_accuracy"],
            "macro_f1_score": row["macro_f1"],
            "attack_categories": json.loads(row["attack_categories_json"]),
            "mapping_method": row["mapping_method"],
            "is_real_host_id": bool(row["is_real_host_id"]),
            "limitation_note": row["limitation_note"],
            "confidence_note": (
                "Model confidence reflects classifier certainty, not actual breach probability."
            ),
        }


def get_systems() -> dict[str, Any]:
    with _connect_readonly() as conn:
        run_row = conn.execute(
            "SELECT run_id, mapping_method, is_real_host_id, limitation_note "
            "FROM analysis_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        if not run_row:
            return {"systems": [], "is_real_host_id": False, "limitation_note": LIMITATION_NOTE}
        rows = conn.execute(
            "SELECT * FROM system_summaries WHERE run_id = ? ORDER BY system_id ASC",
            (run_row["run_id"],),
        ).fetchall()
        systems = []
        for r in rows:
            systems.append(
                {
                    "system_id": r["system_id"],
                    "display_name": r["display_name"],
                    "segment_description": r["segment_description"],
                    "mapping_method": r["mapping_method"],
                    "is_real_host_id": bool(r["is_real_host_id"]),
                    "security_status": r["security_status"],
                    "threat_detection": r["threat_detection"],
                    "total_records": r["total_records"],
                    "normal_count": r["normal_count"],
                    "attack_count": r["attack_count"],
                    "suspicious_activities": r["suspicious_count"],
                    "risk_score": r["risk_score"],
                    "severity_level": r["severity_level"],
                    "detected_attack_category": r["detected_attack_category"],
                    "attack_breakdown": json.loads(r["attack_breakdown_json"]),
                    "model_confidence": r["avg_model_confidence"],
                    "max_attack_confidence": r["max_attack_confidence"],
                    "recommended_action": r["recommended_action"],
                }
            )
        return {
            "run_id": run_row["run_id"],
            "mapping_method": run_row["mapping_method"],
            "is_real_host_id": bool(run_row["is_real_host_id"]),
            "limitation_note": run_row["limitation_note"],
            "systems": systems,
        }


def get_system_by_id(system_id: str) -> dict[str, Any] | None:
    norm = system_id.strip().lower().replace(" ", "-")
    if norm.isdigit():
        norm = f"system-{int(norm):02d}"

    data = get_systems()
    matched = next(
        (
            s
            for s in data["systems"]
            if s["system_id"].lower() == norm
            or s["display_name"].lower().replace(" ", "-") == norm
        ),
        None,
    )
    if not matched:
        return None

    alerts = get_alerts(system_id=matched["system_id"], limit=50)["alerts"]
    return {
        **matched,
        "limitation_note": data["limitation_note"],
        "recent_alerts": alerts,
    }


def get_alerts(
    severity: str | None = None,
    system_id: str | None = None,
    alert_type: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    with _connect_readonly() as conn:
        run_row = conn.execute(
            "SELECT run_id FROM analysis_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        if not run_row:
            return {"alerts": [], "total_returned": 0}

        clauses = ["run_id = ?"]
        params: list[Any] = [run_row["run_id"]]
        if severity:
            clauses.append("LOWER(severity_level) = ?")
            params.append(severity.strip().lower())
        if system_id:
            norm_sys = system_id.strip().lower().replace(" ", "-")
            clauses.append("LOWER(system_id) = ?")
            params.append(norm_sys)
        if alert_type:
            clauses.append("LOWER(alert_type) = ?")
            params.append(alert_type.strip().lower())

        params.append(max(1, min(500, int(limit))))
        sql = (
            "SELECT * FROM security_alerts WHERE "
            + " AND ".join(clauses)
            + " ORDER BY CASE status WHEN 'Attack' THEN 0 ELSE 1 END, "
            "risk_score DESC, model_confidence DESC LIMIT ?"
        )
        rows = conn.execute(sql, params).fetchall()
        alerts = [dict(r) for r in rows]
        return {"run_id": run_row["run_id"], "total_returned": len(alerts), "alerts": alerts}


def get_model_performance() -> dict[str, Any]:
    if not COMPARISON_CSV.is_file():
        raise FileNotFoundError(
            f"Model comparison file not found at {COMPARISON_CSV}. "
            "Run 'python src/train_models.py' first."
        )
    df = pd.read_csv(COMPARISON_CSV)
    meta_path = MODELS_DIR / "best_model_metadata.pkl"
    meta = joblib.load(meta_path) if meta_path.is_file() else {}
    return {
        "best_model_name": meta.get("best_model_name"),
        "target_col": meta.get("target_col"),
        "class_names": meta.get("class_names", []),
        "selection_basis": "Macro F1 Score and per-class recall (mean & min)",
        "models": df.to_dict(orient="records"),
    }


def get_attack_history(limit: int = 30) -> dict[str, Any]:
    with _connect_readonly() as conn:
        rows = conn.execute(
            "SELECT * FROM attack_history ORDER BY history_id DESC LIMIT ?",
            (max(1, min(200, int(limit))),),
        ).fetchall()
        history = []
        for r in rows:
            history.append(
                {
                    "run_id": r["run_id"],
                    "recorded_at": r["recorded_at"],
                    "total_records": r["total_records"],
                    "normal_traffic": r["normal_count"],
                    "detected_attacks": r["attack_count"],
                    "suspicious_activities": r["suspicious_count"],
                    "critical_threats": r["critical_count"],
                    "overall_risk_score": r["overall_risk_score"],
                    "overall_severity": r["overall_severity"],
                    "attack_categories": json.loads(r["attack_categories_json"]),
                }
            )
        return {"history": history}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze preloaded CIC-IDS2017 data and persist system-wise security metrics."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run analysis even if cached results match current dataset and model.",
    )
    args = parser.parse_args()
    overview = run_analysis(force=args.force)
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
