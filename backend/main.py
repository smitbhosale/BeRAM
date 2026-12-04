"""FastAPI backend for the Real-Time Pothole & Crack Detection System."""

from __future__ import annotations

import base64
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import config, database
from backend.duplicate_detection import (
    check_duplicate_report,
    compute_dhash,
    parse_iso_timestamp,
)
from backend.model import RoadDamageDetector
from backend.severity import SEVERITY_NOTE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("road_damage_api")

FRONTEND_DIR = config.BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite storage and load segmentation model once on startup."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    database.init_db()
    app.state.detector = RoadDamageDetector()
    logger.info(
        "Backend started (model_mode=%s, trained=%s)",
        app.state.detector.model_mode,
        app.state.detector.is_trained,
    )
    yield


app = FastAPI(
    title="BERAM Road Damage Detection API",
    description="Real-time pothole and crack segmentation, severity estimation, and GPS report API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(config.UPLOAD_DIR)), name="uploads")
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _get_detector() -> RoadDamageDetector:
    detector = getattr(app.state, "detector", None)
    if detector is None:
        detector = RoadDamageDetector()
        app.state.detector = detector
    return detector


def _serialize_report(report: dict) -> dict:
    item = dict(report)
    photo_name = Path(item["photo_path"]).name
    item["photo_url"] = f"/uploads/{photo_name}"
    return item


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the mobile-friendly live camera and image upload web interface."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.is_file():
        return {"message": "API is running. Frontend index.html not found."}
    return FileResponse(str(index_file))


@app.get("/health")
async def health_check():
    """Check whether the backend is running and whether trained weights are loaded."""
    detector = _get_detector()
    stats = database.get_summary_stats()
    return {
        "status": "ok",
        "trained_model_loaded": detector.is_trained,
        "model_mode": detector.model_mode,
        "model_path": str(detector.model_path) if detector.model_path else None,
        "classes": detector.class_names,
        "severity_thresholds": {
            "minor_max_ratio": config.SEVERITY_MINOR_MAX_RATIO,
            "moderate_max_ratio": config.SEVERITY_MODERATE_MAX_RATIO,
            "note": SEVERITY_NOTE,
        },
        "duplicate_thresholds": {
            "distance_meters": config.DUPLICATE_DISTANCE_METERS,
            "time_seconds": config.DUPLICATE_TIME_SECONDS,
            "hash_max_distance": config.DUPLICATE_HASH_MAX_DISTANCE,
        },
        "total_reports": stats["total"],
        "warning": None
        if detector.is_trained
        else "Trained best.pt not found; running temporary untrained placeholder mode.",
    }


@app.post("/predict")
async def predict_damage(
    file: UploadFile = File(...),
    latitude: Optional[float] = Form(default=None),
    longitude: Optional[float] = Form(default=None),
    conf: Optional[float] = Form(default=None),
    privacy_blur: Optional[bool] = Form(default=None),
):
    """Run segmentation inference on an uploaded road image or live camera frame."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image file.")

    detector = _get_detector()
    try:
        result = detector.predict_bytes(
            raw_bytes,
            conf_threshold=conf,
            privacy_blur=privacy_blur,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Remove raw JPEG bytes from JSON payload
    result.pop("annotated_bytes", None)
    result["latitude"] = latitude
    result["longitude"] = longitude
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    return result


@app.post("/reports")
async def create_report(
    file: Optional[UploadFile] = File(default=None),
    annotated_image_base64: Optional[str] = Form(default=None),
    damage_type: str = Form(...),
    severity: str = Form(...),
    confidence: float = Form(...),
    mask_area_ratio: float = Form(default=0.0),
    latitude: Optional[float] = Form(default=None),
    longitude: Optional[float] = Form(default=None),
    timestamp: Optional[str] = Form(default=None),
    notes: Optional[str] = Form(default=None),
    is_placeholder_model: Optional[bool] = Form(default=None),
):
    """Save a road damage report after checking duplicate-suppression rules."""
    image_bytes: bytes = b""
    if file is not None:
        image_bytes = await file.read()
    elif annotated_image_base64:
        b64_payload = (
            annotated_image_base64.split(",", 1)[1]
            if "," in annotated_image_base64
            else annotated_image_base64
        )
        try:
            image_bytes = base64.b64decode(b64_payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image.") from exc

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Either an image file or annotated_image_base64 must be provided.",
        )

    normalized_type = damage_type.strip().lower()
    if normalized_type not in {"pothole", "crack"}:
        raise HTTPException(
            status_code=400,
            detail="damage_type must be 'pothole' or 'crack'.",
        )

    normalized_severity = severity.strip().lower()
    if normalized_severity not in {"minor", "moderate", "severe"}:
        raise HTTPException(
            status_code=400,
            detail="severity must be 'minor', 'moderate', or 'severe'.",
        )

    if timestamp:
        try:
            event_dt = parse_iso_timestamp(timestamp)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid ISO timestamp.") from exc
    else:
        event_dt = datetime.now(timezone.utc)

    image_hash = compute_dhash(image_bytes)
    recent = database.get_recent_reports_since(
        seconds=config.DUPLICATE_TIME_SECONDS,
        reference_time=event_dt,
    )
    dup_check = check_duplicate_report(
        damage_type=normalized_type,
        latitude=latitude,
        longitude=longitude,
        timestamp=event_dt,
        image_hash=image_hash,
        recent_reports=recent,
    )

    if dup_check.is_duplicate:
        return {
            "saved": False,
            "duplicate": True,
            "reason": dup_check.reason,
            "matched_report_id": dup_check.matched_report_id,
            "distance_meters": dup_check.distance_meters,
            "time_diff_seconds": dup_check.time_diff_seconds,
        }

    filename = f"{event_dt.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
    save_path = config.UPLOAD_DIR / filename
    save_path.write_bytes(image_bytes)

    detector = _get_detector()
    placeholder_flag = (
        not detector.is_trained
        if is_placeholder_model is None
        else bool(is_placeholder_model)
    )

    saved = database.insert_report(
        damage_type=normalized_type,
        severity=normalized_severity,
        confidence=float(confidence),
        mask_area_ratio=float(mask_area_ratio),
        latitude=latitude,
        longitude=longitude,
        timestamp=event_dt.isoformat(),
        photo_path=filename,
        image_hash=image_hash,
        is_placeholder_model=placeholder_flag,
        notes=notes,
    )

    return {
        "saved": True,
        "duplicate": False,
        "report": _serialize_report(saved),
    }


@app.get("/reports")
async def list_reports(
    damage_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
):
    """Return saved road damage reports and aggregate summary counts."""
    reports = [
        _serialize_report(r)
        for r in database.get_reports(
            damage_type=damage_type,
            severity=severity,
            limit=limit,
        )
    ]
    stats = database.get_summary_stats()
    return {
        "count": len(reports),
        "stats": stats,
        "reports": reports,
    }


@app.get("/reports/{report_id}")
async def get_single_report(report_id: int):
    """Retrieve a single report by its numeric ID."""
    report = database.get_report_by_id(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    return _serialize_report(report)


@app.delete("/reports/{report_id}")
async def remove_report(report_id: int):
    """Delete a report and its stored photo."""
    report = database.get_report_by_id(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    photo_file = config.UPLOAD_DIR / Path(report["photo_path"]).name
    if photo_file.is_file():
        photo_file.unlink(missing_ok=True)
    database.delete_report(report_id)
    return {"deleted": True, "id": report_id}


@app.delete("/reports")
async def clear_reports():
    """Clear all reports (useful for resetting test data before a road walk)."""
    for report in database.get_reports(limit=5000):
        photo_file = config.UPLOAD_DIR / Path(report["photo_path"]).name
        if photo_file.is_file():
            photo_file.unlink(missing_ok=True)
    count = database.clear_all_reports()
    return {"cleared": True, "deleted_count": count}
