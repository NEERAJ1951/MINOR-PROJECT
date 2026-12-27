"""Rule-based cybersecurity risk assessment and severity classification.

DOCUMENTED RISK RULES (deterministic — zero random scores):
- Model prediction confidence measures classifier certainty about its predicted label,
  NOT the true real-world probability of a security breach.
- Risk scores (0-100) combine:
  1. Predicted attack category impact (base weight).
  2. Traffic status (Normal vs Attack).
  3. Prediction confidence adjustment (small certainty offset, NOT probability).
  4. Network traffic feature indicators (e.g., extreme packet/byte rate when available).
- Security recommendations never claim an attack was prevented merely by detecting it.

SEVERITY BANDS:
  0-20   = LOW
  21-40  = MODERATE
  41-60  = MEDIUM
  61-80  = HIGH
  81-100 = CRITICAL
"""

from __future__ import annotations

import math
from typing import Any

SEVERITY_BANDS: list[tuple[int, int, str]] = [
    (0, 20, "LOW"),
    (21, 40, "MODERATE"),
    (41, 60, "MEDIUM"),
    (61, 80, "HIGH"),
    (81, 100, "CRITICAL"),
]

# Category impact taxonomy matched case-insensitively against actual dataset labels.
CATEGORY_BASE_RISK: list[tuple[tuple[str, ...], int, str]] = [
    (
        ("benign", "normal"),
        0,
        "Continue monitoring network activity.",
    ),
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


def is_benign_label(label: str) -> bool:
    """Return True if a dataset label represents normal/benign traffic."""
    norm = str(label).strip().lower()
    return norm == "benign" or norm.startswith("normal")


def get_category_profile(label: str) -> tuple[int, str]:
    """Return (base_risk_0_100, recommended_action) for an actual dataset label."""
    norm = str(label).strip().lower()
    for keywords, base_risk, action in CATEGORY_BASE_RISK:
        if any(kw in norm for kw in keywords):
            return base_risk, action
    return (
        65,
        "Investigate flagged network activity and review relevant firewall and host logs.",
    )


SEVERITY_BANDS_4TIER: list[tuple[int, int, str]] = [
    (0, 25, "Low"),
    (26, 50, "Medium"),
    (51, 75, "High"),
    (76, 100, "Critical"),
]


def score_to_severity(score: float) -> str:
    """Map numeric risk score (0-100) to exact Phase 5 severity level."""
    rounded = int(round(max(0.0, min(100.0, score))))
    for low, high, name in SEVERITY_BANDS:
        if low <= rounded <= high:
            return name
    return "LOW" if rounded < 0 else "CRITICAL"


def score_to_severity_4tier(score: float) -> str:
    """Map numeric risk score (0-100) to 4-tier Phase 7 severity (Low/Medium/High/Critical)."""
    rounded = int(round(max(0.0, min(100.0, score))))
    for low, high, name in SEVERITY_BANDS_4TIER:
        if low <= rounded <= high:
            return name
    return "Low" if rounded < 0 else "Critical"


def _traffic_feature_bonus(
    traffic_features: dict[str, Any] | None,
    thresholds: dict[str, float] | None = None,
) -> tuple[float, list[str]]:
    """Compute bounded deterministic risk adjustment (0-10) from network traffic features."""
    if not traffic_features:
        return 0.0, []

    ref = thresholds or {}
    bonus = 0.0
    signals: list[str] = []

    def _as_float(key: str) -> float | None:
        val = traffic_features.get(key)
        if val is None:
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    flow_pkts = _as_float("Flow Packets/s")
    pkts_p99 = ref.get("Flow Packets/s_p99")
    if flow_pkts is not None and pkts_p99 is not None and flow_pkts >= pkts_p99 and pkts_p99 > 0:
        bonus += 5.0
        signals.append("elevated_packet_rate")

    flow_bytes = _as_float("Flow Bytes/s")
    bytes_p99 = ref.get("Flow Bytes/s_p99")
    if flow_bytes is not None and bytes_p99 is not None and flow_bytes >= bytes_p99 and bytes_p99 > 0:
        bonus += 5.0
        signals.append("elevated_byte_rate")

    return min(10.0, bonus), signals


def compute_record_risk(
    predicted_label: str,
    model_confidence: float | None,
    is_suspicious_anomaly: bool = False,
    traffic_features: dict[str, Any] | None = None,
    feature_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic rule-based risk score (0-100) for a single network record."""
    base_risk, action = get_category_profile(predicted_label)
    conf = float(model_confidence) if model_confidence is not None else 0.5
    feat_bonus, signals = _traffic_feature_bonus(traffic_features, feature_thresholds)

    if is_benign_label(predicted_label):
        anomaly_score = 10.0 if is_suspicious_anomaly else 0.0
        low_conf_score = 12.0 if conf < 0.85 else 0.0
        score = max(feat_bonus + anomaly_score, low_conf_score)
        if score >= 12.0:
            action = (
                "Traffic classified as normal with low confidence or unusual rate; "
                "continue monitoring and review if activity repeats."
            )
    else:
        # Category impact + bounded traffic feature adjustment + small certainty offset.
        # Confidence is intentionally bounded to [-5, +5] so it is NOT breach probability.
        anomaly_adj = 5.0 if (is_suspicious_anomaly and feat_bonus == 0.0) else 0.0
        certainty_adj = 5.0 if conf >= 0.85 else (-5.0 if conf < 0.60 else 0.0)
        score = base_risk + feat_bonus + anomaly_adj + certainty_adj

    clamped = round(max(0.0, min(100.0, score)), 2)
    return {
        "risk_score": clamped,
        "severity_level": score_to_severity(clamped),
        "recommended_action": action,
        "traffic_signals": signals,
    }


def compute_system_risk(
    total_records: int,
    attack_count: int,
    suspicious_count: int,
    dominant_attack_category: str | None,
    attack_categories_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute aggregated system/segment-level risk score (0-100) from actual outputs."""
    if total_records <= 0:
        return {
            "risk_score": 0.0,
            "severity_level": "LOW",
            "recommended_action": "No records recorded for this segment.",
        }

    suspicious_ratio = suspicious_count / total_records
    if attack_count <= 0:
        score = min(30.0, round(suspicious_ratio * 100.0, 2))
        action = (
            "Review low-confidence or high-rate traffic anomalies."
            if suspicious_count > 0
            else "Continue monitoring network activity."
        )
        return {
            "risk_score": round(score, 2),
            "severity_level": score_to_severity(score),
            "recommended_action": action,
        }

    cats = attack_categories_counts or {}
    if cats:
        worst_cat = max(cats.keys(), key=lambda c: get_category_profile(c)[0])
    else:
        worst_cat = dominant_attack_category or "Unknown Attack"

    base_risk, action = get_category_profile(worst_cat)
    volume_bonus = min(15.0, math.log1p(attack_count) * 4.0)
    rate_bonus = min(10.0, (attack_count / total_records) * 100.0)
    suspicious_bonus = min(5.0, suspicious_ratio * 25.0)

    total_score = round(
        max(0.0, min(100.0, base_risk + volume_bonus + rate_bonus + suspicious_bonus)),
        2,
    )
    return {
        "risk_score": total_score,
        "severity_level": score_to_severity(total_score),
        "recommended_action": action,
    }
