"""SQLite persistence layer for road damage reports."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Optional

from backend import config


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding an open SQLite connection."""
    path = Path(db_path) if db_path else config.DATABASE_PATH
    conn = _connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create the reports table and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                damage_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                mask_area_ratio REAL NOT NULL DEFAULT 0.0,
                latitude REAL,
                longitude REAL,
                timestamp TEXT NOT NULL,
                photo_path TEXT NOT NULL,
                image_hash TEXT,
                is_placeholder_model INTEGER NOT NULL DEFAULT 0,
                notes TEXT
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reports_timestamp ON reports(timestamp DESC);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_reports_type_severity ON reports(damage_type, severity);"
        )


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["is_placeholder_model"] = bool(item.get("is_placeholder_model", 0))
    return item


def insert_report(
    damage_type: str,
    severity: str,
    confidence: float,
    mask_area_ratio: float,
    latitude: Optional[float],
    longitude: Optional[float],
    timestamp: str,
    photo_path: str,
    image_hash: Optional[str] = None,
    is_placeholder_model: bool = False,
    notes: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict:
    """Insert a new road damage report and return the saved record."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO reports (
                damage_type, severity, confidence, mask_area_ratio,
                latitude, longitude, timestamp, photo_path,
                image_hash, is_placeholder_model, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                damage_type.lower(),
                severity.lower(),
                float(confidence),
                float(mask_area_ratio),
                latitude,
                longitude,
                timestamp,
                photo_path,
                image_hash,
                1 if is_placeholder_model else 0,
                notes,
            ),
        )
        report_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return _row_to_dict(row)


def get_reports(
    damage_type: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = 500,
    db_path: Optional[Path] = None,
) -> list[dict]:
    """Fetch saved reports ordered newest-first with optional filters."""
    clauses: list[str] = []
    params: list[object] = []

    if damage_type and damage_type.lower() != "all":
        clauses.append("LOWER(damage_type) = ?")
        params.append(damage_type.strip().lower())

    if severity and severity.lower() != "all":
        clauses.append("LOWER(severity) = ?")
        params.append(severity.strip().lower())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM reports {where_sql} ORDER BY timestamp DESC, id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_recent_reports_since(
    seconds: float,
    reference_time: Optional[datetime] = None,
    db_path: Optional[Path] = None,
) -> list[dict]:
    """Fetch reports created within `seconds` of `reference_time` (UTC)."""
    ref = reference_time or datetime.now(timezone.utc)
    cutoff = (ref - timedelta(seconds=seconds)).isoformat()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM reports WHERE timestamp >= ? ORDER BY timestamp DESC",
            (cutoff,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_report_by_id(report_id: int, db_path: Optional[Path] = None) -> Optional[dict]:
    """Fetch a single report by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return _row_to_dict(row) if row else None


def get_summary_stats(db_path: Optional[Path] = None) -> dict:
    """Compute aggregate counts across all saved reports."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN LOWER(damage_type) = 'pothole' THEN 1 ELSE 0 END) AS potholes,
                SUM(CASE WHEN LOWER(damage_type) = 'crack' THEN 1 ELSE 0 END) AS cracks,
                SUM(CASE WHEN LOWER(severity) = 'minor' THEN 1 ELSE 0 END) AS minor,
                SUM(CASE WHEN LOWER(severity) = 'moderate' THEN 1 ELSE 0 END) AS moderate,
                SUM(CASE WHEN LOWER(severity) = 'severe' THEN 1 ELSE 0 END) AS severe
            FROM reports
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "potholes": int(row["potholes"] or 0),
        "cracks": int(row["cracks"] or 0),
        "minor": int(row["minor"] or 0),
        "moderate": int(row["moderate"] or 0),
        "severe": int(row["severe"] or 0),
    }


def delete_report(report_id: int, db_path: Optional[Path] = None) -> bool:
    """Delete a report by ID. Returns True if a row was deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
        return cursor.rowcount > 0


def clear_all_reports(db_path: Optional[Path] = None) -> int:
    """Delete all reports from the database and return count deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM reports")
        return cursor.rowcount
