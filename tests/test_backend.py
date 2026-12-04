"""Unit and API integration tests for the Road Damage Detection backend."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, database
from backend.duplicate_detection import (
    DuplicateConfig,
    check_duplicate_report,
    haversine_distance_meters,
)
from backend.main import app
from backend.severity import SeverityThresholds, classify_severity


def _make_synthetic_road_image(draw_dark_circle: bool = True) -> bytes:
    """Create a synthetic gray asphalt JPEG image, optionally with a dark pothole blob."""
    img = np.full((360, 480, 3), 130, dtype=np.uint8)
    if draw_dark_circle:
        cv2.circle(img, (240, 200), 48, (25, 25, 25), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_severity_classification_thresholds():
    thresholds = SeverityThresholds(minor_max_ratio=0.03, moderate_max_ratio=0.10)
    minor = classify_severity(100, 10000, thresholds)
    moderate = classify_severity(500, 10000, thresholds)
    severe = classify_severity(1500, 10000, thresholds)

    assert minor["severity"] == "minor"
    assert moderate["severity"] == "moderate"
    assert severe["severity"] == "severe"
    assert "not a verified physical measurement" in severe["estimation_note"]


def test_haversine_distance_and_duplicate_suppression():
    # Two points ~5 metres apart
    d_close = haversine_distance_meters(18.5204, 73.8567, 18.52044, 73.8567)
    assert 3.0 < d_close < 7.0

    # Two points ~50 metres apart
    d_far = haversine_distance_meters(18.5204, 73.8567, 18.52085, 73.8567)
    assert 40.0 < d_far < 60.0

    now = datetime.now(timezone.utc)
    recent = [
        {
            "id": 1,
            "damage_type": "pothole",
            "latitude": 18.5204,
            "longitude": 73.8567,
            "timestamp": (now - timedelta(seconds=10)).isoformat(),
            "image_hash": "0000000000000000",
        }
    ]
    cfg = DuplicateConfig(distance_meters=15.0, time_seconds=120.0, hash_max_distance=10)

    # Same defect within 15m and 120s -> duplicate
    dup = check_duplicate_report("pothole", 18.52044, 73.8567, now, "ffffffffffffffff", recent, cfg)
    assert dup.is_duplicate is True
    assert dup.matched_report_id == 1

    # Different damage type at same spot -> NOT duplicate
    diff_type = check_duplicate_report("crack", 18.52044, 73.8567, now, "ffffffffffffffff", recent, cfg)
    assert diff_type.is_duplicate is False

    # Same damage type 50m away -> NOT duplicate
    far = check_duplicate_report("pothole", 18.52085, 73.8567, now, "ffffffffffffffff", recent, cfg)
    assert far.is_duplicate is False


def test_api_health_predict_and_reports_lifecycle(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    database.init_db(tmp_path / "test.db")

    with TestClient(app) as client:
        # 1. Health endpoint
        health = client.get("/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert "trained_model_loaded" in h_json

        # 2. Predict endpoint
        img_bytes = _make_synthetic_road_image(draw_dark_circle=True)
        pred = client.post(
            "/predict",
            files={"file": ("road.jpg", io.BytesIO(img_bytes), "image/jpeg")},
            data={"latitude": "18.5204", "longitude": "73.8567"},
        )
        assert pred.status_code == 200
        p_json = pred.json()
        assert "detections" in p_json
        assert p_json["annotated_image_base64"].startswith("data:image/jpeg;base64,")
        assert "is_placeholder" in p_json

        # 3. Create report
        rep1 = client.post(
            "/reports",
            files={"file": ("pothole.jpg", io.BytesIO(img_bytes), "image/jpeg")},
            data={
                "damage_type": "pothole",
                "severity": "moderate",
                "confidence": "0.82",
                "mask_area_ratio": "0.055",
                "latitude": "18.5204",
                "longitude": "73.8567",
            },
        )
        assert rep1.status_code == 200
        r1_json = rep1.json()
        assert r1_json["saved"] is True
        assert r1_json["duplicate"] is False
        saved_id = r1_json["report"]["id"]

        # 4. Duplicate report within 15m -> suppressed
        rep2 = client.post(
            "/reports",
            files={"file": ("pothole2.jpg", io.BytesIO(img_bytes), "image/jpeg")},
            data={
                "damage_type": "pothole",
                "severity": "moderate",
                "confidence": "0.85",
                "mask_area_ratio": "0.055",
                "latitude": "18.52043",
                "longitude": "73.85671",
            },
        )
        assert rep2.status_code == 200
        r2_json = rep2.json()
        assert r2_json["saved"] is False
        assert r2_json["duplicate"] is True
        assert r2_json["matched_report_id"] == saved_id

        # 5. List reports
        listing = client.get("/reports")
        assert listing.status_code == 200
        l_json = listing.json()
        assert l_json["count"] == 1
        assert l_json["stats"]["potholes"] == 1

        # 6. Delete report
        deleted = client.delete(f"/reports/{saved_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
