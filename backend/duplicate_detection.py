"""Duplicate report prevention using GPS distance, time window, damage type, and image similarity."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

import cv2
import numpy as np

from backend import config

EARTH_RADIUS_METERS = 6_371_000.0


@dataclass(frozen=True)
class DuplicateConfig:
    """Configurable thresholds for suppressing duplicate road damage reports."""

    distance_meters: float = config.DUPLICATE_DISTANCE_METERS
    time_seconds: float = config.DUPLICATE_TIME_SECONDS
    hash_max_distance: int = config.DUPLICATE_HASH_MAX_DISTANCE


@dataclass(frozen=True)
class DuplicateCheckResult:
    """Outcome of checking a candidate report against recent reports."""

    is_duplicate: bool
    reason: str
    matched_report_id: Optional[int] = None
    distance_meters: Optional[float] = None
    time_diff_seconds: Optional[float] = None
    hash_distance: Optional[int] = None


def haversine_distance_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Compute great-circle distance in metres between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_METERS * c


def compute_dhash(image_bytes: bytes, hash_size: int = 8) -> Optional[str]:
    """Compute a 64-bit difference hash (dHash) hex string for image similarity."""
    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()

    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return f"{value:0{hex_len}x}"


def hamming_distance(hash_a: Optional[str], hash_b: Optional[str]) -> Optional[int]:
    """Return Hamming distance between two hex dHash strings."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        return None
    val = int(hash_a, 16) ^ int(hash_b, 16)
    return val.bit_count()


def parse_iso_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp into an aware UTC datetime."""
    normalized = ts.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def check_duplicate_report(
    damage_type: str,
    latitude: Optional[float],
    longitude: Optional[float],
    timestamp: datetime,
    image_hash: Optional[str],
    recent_reports: Iterable[dict],
    cfg: Optional[DuplicateConfig] = None,
) -> DuplicateCheckResult:
    """Check whether an incoming report duplicates a recently saved report.

    Rules:
    1. Only reports of the same `damage_type` within `cfg.time_seconds` are candidates.
    2. If both reports have GPS coordinates:
       - If GPS distance <= `cfg.distance_meters`, mark as duplicate.
       - If GPS distance <= 2 * `cfg.distance_meters` AND image dHash is very close,
         also mark as duplicate (handles minor GPS drift while standing still).
    3. If GPS coordinates are missing on either report, fall back to image dHash
       similarity within `cfg.time_seconds`.
    """
    settings = cfg or DuplicateConfig()
    incoming_type = damage_type.strip().lower()
    has_incoming_gps = latitude is not None and longitude is not None

    for report in recent_reports:
        existing_type = str(report.get("damage_type", "")).strip().lower()
        if existing_type != incoming_type:
            continue

        try:
            existing_dt = parse_iso_timestamp(str(report["timestamp"]))
        except (KeyError, ValueError):
            continue

        time_diff = abs((timestamp - existing_dt).total_seconds())
        if time_diff > settings.time_seconds:
            continue

        existing_lat = report.get("latitude")
        existing_lon = report.get("longitude")
        has_existing_gps = existing_lat is not None and existing_lon is not None
        h_dist = hamming_distance(image_hash, report.get("image_hash"))

        if has_incoming_gps and has_existing_gps:
            dist_m = haversine_distance_meters(
                float(latitude),
                float(longitude),
                float(existing_lat),
                float(existing_lon),
            )
            if dist_m <= settings.distance_meters:
                return DuplicateCheckResult(
                    is_duplicate=True,
                    reason=(
                        f"Duplicate {incoming_type} within {dist_m:.1f}m "
                        f"(<= {settings.distance_meters}m) and {time_diff:.1f}s "
                        f"(<= {settings.time_seconds}s) of report #{report['id']}."
                    ),
                    matched_report_id=int(report["id"]),
                    distance_meters=round(dist_m, 2),
                    time_diff_seconds=round(time_diff, 2),
                    hash_distance=h_dist,
                )

            if (
                h_dist is not None
                and h_dist <= settings.hash_max_distance
                and dist_m <= settings.distance_meters * 2.0
            ):
                return DuplicateCheckResult(
                    is_duplicate=True,
                    reason=(
                        f"Duplicate {incoming_type} matched by visual similarity "
                        f"(dHash distance {h_dist} <= {settings.hash_max_distance}) "
                        f"and GPS proximity ({dist_m:.1f}m) to report #{report['id']}."
                    ),
                    matched_report_id=int(report["id"]),
                    distance_meters=round(dist_m, 2),
                    time_diff_seconds=round(time_diff, 2),
                    hash_distance=h_dist,
                )
        else:
            if h_dist is not None and h_dist <= settings.hash_max_distance:
                return DuplicateCheckResult(
                    is_duplicate=True,
                    reason=(
                        f"Duplicate {incoming_type} without full GPS matched by "
                        f"visual similarity (dHash distance {h_dist}) within {time_diff:.1f}s "
                        f"of report #{report['id']}."
                    ),
                    matched_report_id=int(report["id"]),
                    distance_meters=None,
                    time_diff_seconds=round(time_diff, 2),
                    hash_distance=h_dist,
                )

    return DuplicateCheckResult(
        is_duplicate=False,
        reason="No matching recent report found within distance/time/similarity thresholds.",
    )
