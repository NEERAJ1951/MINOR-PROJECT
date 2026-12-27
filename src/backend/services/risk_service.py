from src.backend.database.models import RiskAssessment
from src.backend.database.connection import SessionLocal

def calculate_risk(prediction: str, confidence: float):
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")

    prediction = prediction.lower()

    if prediction == "normal":
        risk_score = 5
    elif prediction in ["suspicious", "attack"]:
        risk_score = round(confidence * 100)
    else:
        raise ValueError("Unknown prediction type")

    if risk_score >= 80:
        risk_level = "Critical"
    elif risk_score >= 50:
        risk_level = "High"
    elif risk_score >= 25:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "prediction": prediction,
        "confidence": confidence,
        "risk_score": risk_score,
        "risk_level": risk_level
    }

def save_risk_assessment(
    prediction: str,
    confidence: float,
    source_ip: str = None
):
    result = calculate_risk(prediction, confidence)

    db = SessionLocal()

    try:
        assessment = RiskAssessment(
            prediction=result["prediction"],
            confidence=result["confidence"],
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
            source_ip=source_ip
        )

        db.add(assessment)
        db.commit()
        db.refresh(assessment)

        result["assessment_id"] = assessment.id

        return result

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

def get_risk_history(risk_level: str = None):
    db = SessionLocal()

    try:
        query = db.query(RiskAssessment)

        if risk_level:
            query = query.filter(
                RiskAssessment.risk_level.ilike(risk_level)
            )

        assessments = query.order_by(
            RiskAssessment.id.desc()
        ).all()

        return [
            {
                "assessment_id": item.id,
                "prediction": item.prediction,
                "confidence": item.confidence,
                "risk_score": item.risk_score,
                "risk_level": item.risk_level,
                "source_ip": item.source_ip,
                "created_at": (
                    item.created_at.isoformat()
                    if item.created_at else None
                )
            }
            for item in assessments
        ]

    finally:
        db.close()