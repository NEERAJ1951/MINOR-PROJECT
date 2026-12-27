from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text,
    DateTime,
    ForeignKey,
    text
)

from src.backend.database.connection import Base

class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id = Column(Integer, primary_key=True, index=True)
    prediction = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    risk_score = Column(Integer, nullable=False)
    risk_level = Column(String(20), nullable=False)
    source_ip = Column(String(45))
    created_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    risk_assessment_id = Column(
        Integer,
        ForeignKey("risk_assessments.id"),
        nullable=True
    )
    alert_type = Column(String(50), nullable=False)
    severity = Column(String(20), nullable=False)
    source_ip = Column(String(45))
    description = Column(Text)
    status = Column(String(20), default="New")
    created_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

class IPBlock(Base):
    __tablename__ = "ip_blocks"

    id = Column(Integer, primary_key=True, index=True)
    ip_address = Column(String(45), nullable=False)
    reason = Column(Text)
    risk_level = Column(String(20), nullable=False)
    blocked_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    expires_at = Column(DateTime, nullable=False)
    status = Column(String(20), default="Active")
    created_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    action = Column(String(100), nullable=False)
    entity_type = Column(String(50))
    entity_id = Column(Integer)
    performed_by = Column(String(100), default="System")
    details = Column(Text)
    created_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))