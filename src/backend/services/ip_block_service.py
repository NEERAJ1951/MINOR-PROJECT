import logging
logger = logging.getLogger(__name__)
from datetime import datetime, timedelta

from src.backend.database.models import IPBlock, AuditLog
from src.backend.database.connection import SessionLocal

def create_ip_block(
    ip_address: str,
    reason: str,
    risk_level: str,
    duration_minutes: int = 30
):
    if duration_minutes <= 0:
        raise ValueError("Duration must be greater than zero")

    db = SessionLocal()

    try:
        ip_address = str(ip_address)
        existing_block = db.query(IPBlock).filter(
            IPBlock.ip_address == ip_address,
            IPBlock.status == "Active"
        ).first()

        if existing_block:
            raise ValueError(
                f"IP address {ip_address} is already actively blocked"
            )

        current_time = datetime.now()
        expiry_time = current_time + timedelta(
            minutes=duration_minutes
        )

        block = IPBlock(
            ip_address=ip_address,
            reason=reason,
            risk_level=risk_level,
            expires_at=expiry_time,
            status="Active"
        )

        db.add(block)
        db.flush()

        log = AuditLog(
            action="IP Block Created",
            entity_type="IPBlock",
            entity_id=block.id,
            details=f"IP {block.ip_address} blocked for {duration_minutes} minutes"
        )

        db.add(log)
        db.commit()
        db.refresh(block)

        return {
            "block_id": block.id,
            "ip_address": block.ip_address,
            "risk_level": block.risk_level,
            "status": block.status,
            "expires_at": block.expires_at.isoformat()
        }

    except Exception as error:
        db.rollback()
        logger.exception("Database error while creating IP block")
        raise

    finally:
        db.close()

def get_all_ip_blocks():
    db = SessionLocal()

    try:
        blocks = db.query(IPBlock).order_by(
            IPBlock.id.desc()
        ).all()

        return [
            {
                "block_id": block.id,
                "ip_address": block.ip_address,
                "reason": block.reason,
                "risk_level": block.risk_level,
                "status": block.status,
                "blocked_at": block.blocked_at.isoformat()
                    if block.blocked_at else None,
                "expires_at": block.expires_at.isoformat()
            }
            for block in blocks
        ]

    finally:
        db.close()


def unblock_ip(block_id: int):
    db = SessionLocal()

    try:
        block = db.query(IPBlock).filter(
            IPBlock.id == block_id
        ).first()

        if block is None:
            return None

        if block.status == "Active":
            block.status = "Unblocked"

            log = AuditLog(
                action="IP Block Removed",
                entity_type="IPBlock",
                entity_id=block.id,
                details=f"IP {block.ip_address} manually unblocked"
            )

            db.add(log)
            db.commit()
            db.refresh(block)

        return {
            "block_id": block.id,
            "ip_address": block.ip_address,
            "status": block.status
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

def expire_ip_blocks():
    db = SessionLocal()

    try:
        current_time = datetime.now()

        expired_blocks = db.query(IPBlock).filter(
            IPBlock.status == "Active",
            IPBlock.expires_at <= current_time
        ).with_for_update(skip_locked=True).all()

        for block in expired_blocks:
            block.status = "Expired"

            log = AuditLog(
                action="IP Block Expired",
                entity_type="IPBlock",
                entity_id=block.id,
                details=f"IP {block.ip_address} block expired automatically"
            )

            db.add(log)

        db.commit()

        return len(expired_blocks)

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()