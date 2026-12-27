from src.backend.database.models import AuditLog
from src.backend.database.connection import SessionLocal

def create_audit_log(
    action: str,
    entity_type: str,
    entity_id: int,
    details: str
):
    db = SessionLocal()

    try:
        log = AuditLog(
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details=details
        )

        db.add(log)
        db.commit()
        db.refresh(log)

        return {
            "audit_id": log.id,
            "action": log.action,
            "entity_type": log.entity_type,
            "entity_id": log.entity_id,
            "details": log.details
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

def get_all_audit_logs():
    db = SessionLocal()

    try:
        logs = db.query(AuditLog).order_by(
            AuditLog.id.desc()
        ).all()

        return [
            {
                "audit_id": log.id,
                "action": log.action,
                "entity_type": log.entity_type,
                "entity_id": log.entity_id,
                "performed_by": log.performed_by,
                "details": log.details,
                "created_at": (
                    log.created_at.isoformat()
                    if log.created_at else None
                )
            }
            for log in logs
        ]

    finally:
        db.close()