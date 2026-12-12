"""SQLite database access layer for users, sessions, attention metrics, and reports."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config.settings import DB_PATH
from database.models import SCHEMA_SQL


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class DatabaseManager:
    """Manages SQLite persistence without storing raw webcam video."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables if they do not exist and ensure a default user exists."""
        with self._connection() as conn:
            conn.executescript(SCHEMA_SQL)
            cur = conn.execute("SELECT COUNT(*) AS cnt FROM Users")
            if cur.fetchone()["cnt"] == 0:
                conn.execute(
                    "INSERT INTO Users (name, email, role) VALUES (?, ?, ?)",
                    ("Demo Student", "student@bca-project.local", "student"),
                )

    def get_or_create_user(self, name: str, email: str, role: str = "student") -> int:
        """Return existing user ID by email or create a new user."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id FROM Users WHERE email = ?", (email,)
            ).fetchone()
            if row:
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO Users (name, email, role) VALUES (?, ?, ?)",
                (name.strip(), email.strip(), role.strip()),
            )
            return int(cur.lastrowid)

    def list_users(self) -> List[Dict[str, Any]]:
        """List all registered users."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id, name, email, role FROM Users ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def create_session(self, user_id: int, start_time: Optional[str] = None) -> int:
        """Start and persist a new monitoring session."""
        ts = start_time or utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                "INSERT INTO Sessions (user_id, start_time) VALUES (?, ?)",
                (user_id, ts),
            )
            return int(cur.lastrowid)

    def end_session(
        self, session_id: int, duration: float, end_time: Optional[str] = None
    ) -> None:
        """Finalize a monitoring session with end timestamp and duration in seconds."""
        ts = end_time or utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                "UPDATE Sessions SET end_time = ?, duration = ? WHERE id = ?",
                (ts, float(duration), session_id),
            )

    def log_attention_record(
        self,
        session_id: int,
        face_detected: bool,
        gaze_direction: str,
        eye_state: str,
        head_yaw: float,
        head_pitch: float,
        head_roll: float,
        predicted_state: str,
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert a single timestamped attention telemetry record."""
        ts = timestamp or utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO AttentionRecords (
                    session_id, timestamp, face_detected, gaze_direction,
                    eye_state, head_yaw, head_pitch, head_roll, predicted_state
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    ts,
                    1 if face_detected else 0,
                    gaze_direction,
                    eye_state,
                    float(head_yaw),
                    float(head_pitch),
                    float(head_roll),
                    predicted_state,
                ),
            )
            return int(cur.lastrowid)

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Return all sessions joined with user info and record counts."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id,
                    s.user_id,
                    u.name AS user_name,
                    u.email AS user_email,
                    s.start_time,
                    s.end_time,
                    s.duration,
                    COUNT(ar.id) AS record_count
                FROM Sessions s
                JOIN Users u ON s.user_id = u.id
                LEFT JOIN AttentionRecords ar ON ar.session_id = s.id
                GROUP BY s.id
                ORDER BY s.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single session with user details."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT
                    s.id,
                    s.user_id,
                    u.name AS user_name,
                    u.email AS user_email,
                    u.role AS user_role,
                    s.start_time,
                    s.end_time,
                    s.duration
                FROM Sessions s
                JOIN Users u ON s.user_id = u.id
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_session_records(self, session_id: int) -> List[Dict[str, Any]]:
        """Fetch all ordered attention records for a given session."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    id, session_id, timestamp, face_detected, gaze_direction,
                    eye_state, head_yaw, head_pitch, head_roll, predicted_state
                FROM AttentionRecords
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["face_detected"] = bool(item["face_detected"])
                result.append(item)
            return result

    def save_report(
        self, session_id: int, report_path: str, generated_at: Optional[str] = None
    ) -> int:
        """Record an exported report path in the Reports table."""
        ts = generated_at or utc_now_iso()
        with self._connection() as conn:
            cur = conn.execute(
                "INSERT INTO Reports (session_id, generated_at, report_path) VALUES (?, ?, ?)",
                (session_id, ts, str(report_path)),
            )
            return int(cur.lastrowid)

    def list_reports(self, session_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """List generated reports, optionally filtered by session_id."""
        with self._connection() as conn:
            if session_id is not None:
                rows = conn.execute(
                    "SELECT * FROM Reports WHERE session_id = ? ORDER BY id DESC",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM Reports ORDER BY id DESC"
                ).fetchall()
            return [dict(r) for r in rows]
