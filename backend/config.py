"""Centralized configuration for the Road Damage Detection backend.

All thresholds (severity mask-area ratios, duplicate GPS/time windows,
and model settings) can be overridden via environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Model configuration
DEFAULT_MODEL_CANDIDATES = [
    BASE_DIR / "training" / "artifacts" / "best.pt",
    BASE_DIR / "training" / "best.pt",
    BASE_DIR / "best.pt",
]
MODEL_PATH = os.getenv("MODEL_PATH", "")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))
INFERENCE_IMG_SIZE = int(os.getenv("INFERENCE_IMG_SIZE", "640"))

# Image-area-based severity thresholds (fraction of total image pixels).
# Note: This is a 2D image-area estimate, not a physical depth measurement.
SEVERITY_MINOR_MAX_RATIO = float(os.getenv("SEVERITY_MINOR_MAX_RATIO", "0.03"))
SEVERITY_MODERATE_MAX_RATIO = float(os.getenv("SEVERITY_MODERATE_MAX_RATIO", "0.10"))

# Duplicate report suppression thresholds
DUPLICATE_DISTANCE_METERS = float(os.getenv("DUPLICATE_DISTANCE_METERS", "15.0"))
DUPLICATE_TIME_SECONDS = float(os.getenv("DUPLICATE_TIME_SECONDS", "120.0"))
DUPLICATE_HASH_MAX_DISTANCE = int(os.getenv("DUPLICATE_HASH_MAX_DISTANCE", "10"))

# Storage paths
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(DATA_DIR / "road_damage.db")))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads")))

# Optional privacy blur for faces/plates (bonus feature)
ENABLE_PRIVACY_BLUR = os.getenv("ENABLE_PRIVACY_BLUR", "false").lower() in ("1", "true", "yes")
