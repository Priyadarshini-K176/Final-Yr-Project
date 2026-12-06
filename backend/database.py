"""
SQLite persistence for APK scan history.
Does not store raw sensitive feature vectors.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DB_PATH = Path(__file__).resolve().parent / "scans.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_date TEXT NOT NULL,
                app_identifier TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                malware_probability REAL NOT NULL,
                privacy_method TEXT NOT NULL,
                epsilon REAL NOT NULL,
                matched_features_count INTEGER NOT NULL,
                notes TEXT
            )
            """
        )
        conn.commit()


def insert_scan(
    app_identifier: str,
    sha256: str,
    predicted_class: str,
    malware_probability: float,
    privacy_method: str,
    epsilon: float,
    matched_features_count: int,
    notes: str = "",
    db_path: Path = DB_PATH,
) -> int:
    scan_date = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scans (
                scan_date, app_identifier, sha256, predicted_class,
                malware_probability, privacy_method, epsilon,
                matched_features_count, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_date,
                app_identifier,
                sha256,
                predicted_class,
                malware_probability,
                privacy_method,
                epsilon,
                matched_features_count,
                notes,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_scans(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_scan(scan_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return dict(row) if row else None


def get_summary_counts(db_path: Path = DB_PATH) -> Dict[str, int]:
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
        malware = conn.execute(
            "SELECT COUNT(*) FROM scans WHERE predicted_class = 'MALWARE'"
        ).fetchone()[0]
        benign = conn.execute(
            "SELECT COUNT(*) FROM scans WHERE predicted_class = 'BENIGN'"
        ).fetchone()[0]
        return {"total_scans": int(total), "malware_count": int(malware), "benign_count": int(benign)}
