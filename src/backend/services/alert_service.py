from src.backend.database.models import Alert
from src.backend.database.connection import SessionLocal

from datetime import datetime, timezone
import uuid

def create_alert(
    prediction: str,
    risk_score: int,
    risk_level: str,
    source_ip: str
):
    db = SessionLocal()

    try:
        alert = Alert(
            alert_type=prediction,
            severity=risk_level,
            source_ip=source_ip,
            description=f"Risk score: {risk_score}"
        )

        db.add(alert)
        db.commit()
        db.refresh(alert)

        return {
            "alert_id": alert.id,
            "prediction": alert.alert_type,
            "risk_score": risk_score,
            "risk_level": alert.severity,
            "source_ip": alert.source_ip,
            "status": alert.status
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def get_all_alerts():
    db = SessionLocal()

    try:
        alerts = db.query(Alert).order_by(Alert.id.desc()).all()

        return [
            {
                "alert_id": alert.id,
                "prediction": alert.alert_type,
                "risk_level": alert.severity,
                "source_ip": alert.source_ip,
                "description": alert.description,
                "status": alert.status
            }
            for alert in alerts
        ]

    finally:
        db.close()


def update_alert_status(alert_id: int, new_status: str):
    allowed_statuses = ["New", "Acknowledged", "Resolved"]

    if new_status not in allowed_statuses:
        raise ValueError("Invalid alert status")

    db = SessionLocal()

    try:
        alert = db.query(Alert).filter(
            Alert.id == alert_id
        ).first()

        if alert is None:
            return None

        alert.status = new_status
        db.commit()
        db.refresh(alert)

        return {
            "alert_id": alert.id,
            "status": alert.status
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()
