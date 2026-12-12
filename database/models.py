"""Data models and SQLite schema definitions for the Attention Monitoring System."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class User:
    id: Optional[int]
    name: str
    email: str
    role: str = "student"


@dataclass
class Session:
    id: Optional[int]
    user_id: int
    start_time: str
    end_time: Optional[str] = None
    duration: float = 0.0


@dataclass
class AttentionRecord:
    id: Optional[int]
    session_id: int
    timestamp: str
    face_detected: bool
    gaze_direction: str
    eye_state: str
    head_yaw: float
    head_pitch: float
    head_roll: float
    predicted_state: str


@dataclass
class ReportRecord:
    id: Optional[int]
    session_id: int
    generated_at: str
    report_path: str


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS Users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    role TEXT NOT NULL DEFAULT 'student'
);

CREATE TABLE IF NOT EXISTS Sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    duration REAL DEFAULT 0.0,
    FOREIGN KEY (user_id) REFERENCES Users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS AttentionRecords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    face_detected INTEGER NOT NULL,
    gaze_direction TEXT NOT NULL,
    eye_state TEXT NOT NULL,
    head_yaw REAL NOT NULL,
    head_pitch REAL NOT NULL,
    head_roll REAL NOT NULL,
    predicted_state TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES Sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    generated_at TEXT NOT NULL,
    report_path TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES Sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Classrooms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    code TEXT UNIQUE NOT NULL,
    instructor_name TEXT NOT NULL DEFAULT 'Faculty Instructor',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS SessionAlerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES Sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_attention_session_ts
    ON AttentionRecords(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_session_ts
    ON SessionAlerts(session_id, timestamp);
"""
