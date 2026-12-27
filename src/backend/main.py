import logging
import asyncio
from contextlib import asynccontextmanager
from ml_service.inference import predict_log
from src.backend.schemas.ip_block_schema import IPBlockRequest

from src.backend.services.ip_block_service import (
    create_ip_block,
    get_all_ip_blocks,
    unblock_ip,
    expire_ip_blocks
)
from src.backend.services.audit_service import (
    create_audit_log,
    get_all_audit_logs
)
from fastapi import FastAPI, HTTPException
from src.backend.services.risk_service import (
    calculate_risk,
    save_risk_assessment,
    get_risk_history
)
from src.backend.services.alert_service import (
    create_alert,
    get_all_alerts,
    update_alert_status
)
from sqlalchemy import text
from src.backend.database.connection import engine
from src.backend.database.models import (
    RiskAssessment,
    Alert,
    IPBlock,
    AuditLog
)
from src.backend.database.connection import SessionLocal
async def expiry_loop():
    while True:
        await asyncio.to_thread(expire_ip_blocks)
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(expiry_loop())

    yield

    task.cancel()

    try:
        await task
    except asyncio.CancelledError:
        pass
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)
logger.info("LOGGING SYSTEM STARTED")
app = FastAPI(
    title="AI-Based Breach Prediction System",
    description="Security monitoring and threat response API",
    version="1.0.0",
    lifespan=lifespan
)

@app.middleware("http")
async def log_all_requests(request, call_next):
    print("REQUEST RECEIVED:", request.method, request.url.path)

    response = await call_next(request)

    print("RESPONSE STATUS:", response.status_code)

    return response

@app.get("/")
def home():
    return {
        "message": "Breach Prediction Backend is running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

@app.get("/api/risk/test")
def test_risk():
    result = calculate_risk(
        prediction="attack",
        confidence=0.92
    )
    return result

@app.get("/api/risk/history")
def risk_history(risk_level: str = None):
    return get_risk_history(risk_level)

from fastapi import HTTPException
from pydantic import BaseModel

class AuditLogRequest(BaseModel):
    action: str
    entity_type: str
    entity_id: int
    details: str

class RiskAssessmentRequest(BaseModel):
    prediction: str
    confidence: float
    source_ip: str = None

class MLPredictionRequest(BaseModel):
    log_record: dict
    source_ip: str = None

class AlertRequest(BaseModel):
    prediction: str
    risk_score: int
    risk_level: str
    source_ip: str


class AlertStatusRequest(BaseModel):
    status: str


@app.post("/api/alerts")
def create_new_alert(request: AlertRequest):
    result = create_alert(
        prediction=request.prediction,
        risk_score=request.risk_score,
        risk_level=request.risk_level,
        source_ip=request.source_ip
    )

@app.get("/api/alerts")
def list_alerts():
    return get_all_alerts()

    create_audit_log(
        action="Alert Created",
        entity_type="Alert",
        entity_id=result["alert_id"],
        details=f"New {request.risk_level} alert created for {request.source_ip}"
    )

    return result

@app.get("/api/ip-blocks")
def list_ip_blocks():
    expire_ip_blocks()
    return get_all_ip_blocks()


@app.patch("/api/alerts/{alert_id}")
def change_alert_status(alert_id: int, request: AlertStatusRequest):
    try:
        result = update_alert_status(alert_id, request.status)

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Alert not found"
            )

        create_audit_log(
            action="Alert Status Updated",
            entity_type="Alert",
            entity_id=alert_id,
            details=f"Alert status changed to {request.status}"
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

@app.get("/health/database")
def database_health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "database": "connected",
            "status": "healthy"
        }

    except Exception:
        return {
            "database": "disconnected",
            "status": "error"
        }

@app.get("/test/models")
def test_models():
    db = SessionLocal()

    try:
        result = db.execute(
            text("SELECT COUNT(*) FROM risk_assessments")
        ).scalar()

        return {
            "message": "Database query successful",
            "risk_assessments_count": result,
            "status": "success"
        }

    except Exception as error:
        return {
            "status": "error",
            "message": str(error)
        }

    finally:
        db.close()

@app.post("/api/risk/assess")
def assess_risk(request: RiskAssessmentRequest):
    try:
        result = save_risk_assessment(
            prediction=request.prediction,
            confidence=request.confidence,
            source_ip=request.source_ip
        )

        alert = None

        if result["risk_score"] >= 25:
            alert = create_alert(
                prediction=result["prediction"],
                risk_score=result["risk_score"],
                risk_level=result["risk_level"],
                source_ip=request.source_ip
            )

            create_audit_log(
                action="Automatic Alert Created",
                entity_type="Alert",
                entity_id=alert["alert_id"],
                details=f"Automatic alert generated for {request.source_ip}"
            )

        return {
            "risk_assessment": result,
            "alert": alert
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
@app.post("/api/ml/predict")
def ml_predict(request: MLPredictionRequest):
    db = SessionLocal()

    try:
        # Run ML model prediction
        prediction = predict_log(request.log_record)

        confidence = prediction["confidence"]

        if confidence is None:
            raise HTTPException(
                status_code=500,
                detail="Model confidence is unavailable"
            )

        # Save ML prediction to database
        assessment = RiskAssessment(
            prediction=prediction["predicted_class"],
            confidence=confidence,
            risk_score=int(round(prediction["risk_score"])),
            risk_level=prediction["severity"],
            source_ip=request.source_ip
        )

        db.add(assessment)
        db.commit()
        db.refresh(assessment)

        # Generate alert for elevated risk
        alert = None

        if prediction["risk_score"] >= 25:
            alert = create_alert(
                prediction=prediction["attack_category"],
                risk_score=int(round(prediction["risk_score"])),
                risk_level=prediction["severity"],
                source_ip=request.source_ip
            )

            create_audit_log(
                action="ML Prediction Alert Created",
                entity_type="Alert",
                entity_id=alert["alert_id"],
                details=(
                    f"ML detected {prediction['attack_category']} "
                    f"from {request.source_ip}"
                )
            )

        return {
            "risk_assessment": {
                "assessment_id": assessment.id,
                "prediction": prediction["predicted_class"],
                "attack_category": prediction["attack_category"],
                "confidence": confidence,
                "risk_score": prediction["risk_score"],
                "risk_level": prediction["severity"],
                "source_ip": request.source_ip
            },
            "recommended_action": prediction["recommended_action"],
            "validation_notes": prediction["validation_notes"],
            "alert": alert
        }

    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        db.rollback()
        logger.exception("ML prediction failed")
        raise HTTPException(
            status_code=500,
            detail="ML prediction failed"
        )

    finally:
        db.close()    

@app.post("/api/audit")
def create_audit(request: AuditLogRequest):
    return create_audit_log(
        action=request.action,
        entity_type=request.entity_type,
        entity_id=request.entity_id,
        details=request.details
    )
@app.get("/api/audit")
def list_audit_logs():
    return get_all_audit_logs()


@app.post("/api/ip-blocks")
def add_ip_block(request: IPBlockRequest):
    try:
        logger.info("ADD IP BLOCK ENDPOINT CALLED")
        
        result = create_ip_block(
            ip_address=request.ip_address,
            reason=request.reason,
            risk_level=request.risk_level,
            duration_minutes=request.duration_minutes
        )

        logger.info(
            "IP block created successfully: %s",
            result["ip_address"]
        )
        
        return result

    except ValueError as error:
        logger.warning(
            "IP block validation failed: %s",
            error
        )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception(
            "Unexpected error while creating IP block"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal server error while creating IP block"
        )


@app.get("/api/ip-blocks")
def list_ip_blocks():
    return get_all_ip_blocks()

@app.patch("/api/ip-blocks/{block_id}/unblock")
def remove_ip_block(block_id: int):
    result = unblock_ip(block_id)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="IP block record not found"
        )

    create_audit_log(
        action="IP Block Unblocked",
        entity_type="IPBlock",
        entity_id=block_id,
        details=f"IP {result['ip_address']} was manually unblocked"
    )

    return result