"""FastAPI backend serving cached security analysis, system-wise metrics, and dashboard."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.system_analyzer import (
    get_alerts,
    get_attack_history,
    get_model_performance,
    get_overview,
    get_system_by_id,
    get_systems,
    run_analysis,
)

DASHBOARD_PATH = ROOT / "dashboard" / "index.html"
_stop_event = threading.Event()


def _scheduled_reanalysis_worker(interval_seconds: int) -> None:
    """Periodically check for updated dataset/model files and re-analyze automatically."""
    while not _stop_event.wait(interval_seconds):
        try:
            run_analysis(force=False)
        except Exception as exc:
            print(f"[SCHEDULER ERROR] {type(exc).__name__}: {exc}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Ensure cached analysis exists on startup without reprocessing unchanged data.
    run_analysis(force=False)

    interval_env = os.getenv("REANALYSIS_INTERVAL_SECONDS", "0").strip()
    interval = int(interval_env) if interval_env.isdigit() else 0
    worker: threading.Thread | None = None
    if interval > 0:
        _stop_event.clear()
        worker = threading.Thread(
            target=_scheduled_reanalysis_worker,
            args=(interval,),
            daemon=True,
        )
        worker.start()

    yield

    if worker is not None:
        _stop_event.set()


app = FastAPI(
    title="AI-Based Cybersecurity Breach Prediction API",
    description=(
        "Automated security analytics backend powered by trained ML models on the "
        "preloaded CIC-IDS2017 dataset. No CSV upload endpoints are exposed."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> Any:
    if DASHBOARD_PATH.is_file():
        return FileResponse(DASHBOARD_PATH, media_type="text/html")
    return HTMLResponse(
        "<h1>Cybersecurity Breach Prediction API</h1>"
        "<p>Dashboard file not found. Try <code>/api/security/overview</code>.</p>"
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "timestamp": time.time()}


@app.get("/api/security/overview")
def security_overview() -> dict[str, Any]:
    try:
        return get_overview()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/security/systems")
def security_systems() -> dict[str, Any]:
    try:
        return get_systems()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/security/systems/{system_id}")
def security_system_detail(system_id: str) -> dict[str, Any]:
    try:
        result = get_system_by_id(system_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if result is None:
        raise HTTPException(status_code=404, detail=f"System '{system_id}' not found.")
    return result


@app.get("/api/security/alerts")
def security_alerts(
    severity: str | None = Query(default=None),
    system_id: str | None = Query(default=None),
    alert_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    try:
        return get_alerts(
            severity=severity,
            system_id=system_id,
            alert_type=alert_type,
            limit=limit,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/security/model-performance")
def security_model_performance() -> dict[str, Any]:
    try:
        return get_model_performance()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/security/attack-history")
def security_attack_history(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
    try:
        return get_attack_history(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
