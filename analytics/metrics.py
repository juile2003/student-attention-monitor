"""Time-weighted session analytics and summary metrics calculation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import (
    STATE_CAMERA_UNAVAILABLE,
    STATE_EYES_CLOSED,
    STATE_FACE_NOT_DETECTED,
    STATE_LOOKING_AWAY,
    STATE_SCREEN_ORIENTED,
    STATE_UNCERTAIN,
)


@dataclass
class SessionMetrics:
    """Aggregated time-weighted visual attention metrics for a session."""

    total_session_sec: float = 0.0
    valid_observation_sec: float = 0.0
    camera_unavailable_sec: float = 0.0
    face_detected_sec: float = 0.0
    face_absent_sec: float = 0.0
    screen_oriented_sec: float = 0.0
    looking_away_sec: float = 0.0
    eyes_closed_sec: float = 0.0
    uncertain_sec: float = 0.0
    visual_attention_pct: float = 0.0
    face_detection_pct: float = 0.0
    blink_count: int = 0
    blink_rate_per_min: float = 0.0
    eye_closure_events: int = 0
    head_distribution: Dict[str, float] = field(default_factory=dict)
    record_count: int = 0


def _parse_iso_ts(ts_value: Any) -> Optional[float]:
    """Parse ISO timestamp string or numeric epoch seconds to float seconds."""
    if isinstance(ts_value, (int, float)):
        return float(ts_value)
    if isinstance(ts_value, str):
        try:
            return datetime.fromisoformat(ts_value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _classify_head_bucket(yaw: float, pitch: float, roll: float) -> str:
    if yaw > 20.0:
        return "Right"
    if yaw < -20.0:
        return "Left"
    if pitch > 18.0:
        return "Up"
    if pitch < -18.0:
        return "Down"
    if abs(roll) > 25.0:
        return "Tilted"
    return "Forward"


def compute_session_metrics(
    records: List[Dict[str, Any]],
    blink_count: int = 0,
    max_step_sec: float = 2.0,
) -> SessionMetrics:
    """
    Compute time-weighted session statistics from ordered telemetry records.

    Missing or camera-unavailable intervals are tracked separately and excluded
    from the visual attention denominator.
    """
    if not records:
        return SessionMetrics(blink_count=blink_count)

    timestamps = [_parse_iso_ts(r.get("timestamp")) for r in records]
    deltas: List[float] = []
    for idx in range(len(records)):
        if idx + 1 < len(records) and timestamps[idx] is not None and timestamps[idx + 1] is not None:
            dt = max(0.0, min(max_step_sec, timestamps[idx + 1] - timestamps[idx]))
        elif idx > 0 and deltas:
            dt = deltas[-1]
        else:
            dt = 0.2
        deltas.append(dt)

    metrics = SessionMetrics(blink_count=blink_count, record_count=len(records))
    head_buckets: Dict[str, float] = {
        "Forward": 0.0,
        "Left": 0.0,
        "Right": 0.0,
        "Up": 0.0,
        "Down": 0.0,
        "Tilted": 0.0,
    }

    prev_state = None
    for rec, dt in zip(records, deltas):
        state = rec.get("predicted_state", STATE_UNCERTAIN)
        face_detected = bool(rec.get("face_detected", False))
        metrics.total_session_sec += dt

        if state == STATE_CAMERA_UNAVAILABLE:
            metrics.camera_unavailable_sec += dt
            prev_state = state
            continue

        metrics.valid_observation_sec += dt
        if face_detected:
            metrics.face_detected_sec += dt
            bucket = _classify_head_bucket(
                float(rec.get("head_yaw", 0.0)),
                float(rec.get("head_pitch", 0.0)),
                float(rec.get("head_roll", 0.0)),
            )
            head_buckets[bucket] = head_buckets.get(bucket, 0.0) + dt
        else:
            metrics.face_absent_sec += dt

        if state == STATE_SCREEN_ORIENTED:
            metrics.screen_oriented_sec += dt
        elif state == STATE_LOOKING_AWAY:
            metrics.looking_away_sec += dt
        elif state == STATE_EYES_CLOSED:
            metrics.eyes_closed_sec += dt
            if prev_state != STATE_EYES_CLOSED:
                metrics.eye_closure_events += 1
        elif state == STATE_FACE_NOT_DETECTED:
            pass
        else:
            metrics.uncertain_sec += dt

        prev_state = state

    # Visual attention denominator excludes Camera Unavailable observations
    if metrics.valid_observation_sec > 0:
        metrics.visual_attention_pct = round(
            (metrics.screen_oriented_sec / metrics.valid_observation_sec) * 100.0, 2
        )
        metrics.face_detection_pct = round(
            (metrics.face_detected_sec / metrics.valid_observation_sec) * 100.0, 2
        )
        minutes = metrics.valid_observation_sec / 60.0
        if minutes > 0:
            metrics.blink_rate_per_min = round(blink_count / minutes, 2)

    metrics.total_session_sec = round(metrics.total_session_sec, 2)
    metrics.valid_observation_sec = round(metrics.valid_observation_sec, 2)
    metrics.camera_unavailable_sec = round(metrics.camera_unavailable_sec, 2)
    metrics.face_detected_sec = round(metrics.face_detected_sec, 2)
    metrics.face_absent_sec = round(metrics.face_absent_sec, 2)
    metrics.screen_oriented_sec = round(metrics.screen_oriented_sec, 2)
    metrics.looking_away_sec = round(metrics.looking_away_sec, 2)
    metrics.eyes_closed_sec = round(metrics.eyes_closed_sec, 2)
    metrics.uncertain_sec = round(metrics.uncertain_sec, 2)
    metrics.head_distribution = {k: round(v, 2) for k, v in head_buckets.items()}
    return metrics


def records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert telemetry records into an analytics-ready Pandas DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "elapsed_sec",
                "face_detected",
                "gaze_direction",
                "eye_state",
                "head_yaw",
                "head_pitch",
                "head_roll",
                "predicted_state",
                "attention_score",
            ]
        )

    df = pd.DataFrame(records).copy()
    parsed = [_parse_iso_ts(t) for t in df["timestamp"]]
    t0 = next((t for t in parsed if t is not None), 0.0)
    df["elapsed_sec"] = [round((t - t0) if t is not None else i * 0.2, 2) for i, t in enumerate(parsed)]

    score_map = {
        STATE_SCREEN_ORIENTED: 100.0,
        STATE_UNCERTAIN: 50.0,
        STATE_LOOKING_AWAY: 15.0,
        STATE_EYES_CLOSED: 10.0,
        STATE_FACE_NOT_DETECTED: 0.0,
        STATE_CAMERA_UNAVAILABLE: None,
    }
    df["attention_score"] = df["predicted_state"].map(score_map)
    return df


def derive_blink_stats_from_records(
    records: List[Dict[str, Any]],
) -> tuple[int, List[Dict[str, float]]]:
    """Derive blink count and cumulative blink-rate series from persisted telemetry records."""
    if not records:
        return 0, []

    parsed = [_parse_iso_ts(r.get("timestamp")) for r in records]
    t0 = next((t for t in parsed if t is not None), 0.0)

    blink_count = 0
    prev_eye_state: Optional[str] = None
    blink_series: List[Dict[str, float]] = []

    for idx, rec in enumerate(records):
        ts = parsed[idx]
        elapsed = round((ts - t0) if ts is not None else idx * 0.2, 2)
        eye_state = str(rec.get("eye_state", "Unknown"))
        if eye_state == "Blinking" and prev_eye_state != "Blinking":
            blink_count += 1
        prev_eye_state = eye_state
        rate = round(blink_count / max(elapsed / 60.0, 1.0 / 60.0), 1)
        blink_series.append({"elapsed_sec": elapsed, "blink_rate_per_min": rate})

    return blink_count, blink_series


def compute_classroom_summary(
    sessions_with_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate multi-student / multi-session visual attention statistics for instructor views.

    Each item in `sessions_with_records` is {"session": dict, "records": list[dict]}.
    """
    if not sessions_with_records:
        return {
            "total_sessions": 0,
            "unique_students": 0,
            "avg_visual_attention_pct": 0.0,
            "avg_face_detection_pct": 0.0,
            "total_valid_sec": 0.0,
            "total_camera_unavailable_sec": 0.0,
            "student_df": pd.DataFrame(),
            "heatmap_df": pd.DataFrame(),
            "state_totals": {
                STATE_SCREEN_ORIENTED: 0.0,
                STATE_LOOKING_AWAY: 0.0,
                STATE_EYES_CLOSED: 0.0,
                STATE_FACE_NOT_DETECTED: 0.0,
                STATE_UNCERTAIN: 0.0,
                STATE_CAMERA_UNAVAILABLE: 0.0,
            },
        }

    per_student: Dict[str, Dict[str, Any]] = {}
    heatmap_rows: List[Dict[str, Any]] = []
    state_totals: Dict[str, float] = {
        STATE_SCREEN_ORIENTED: 0.0,
        STATE_LOOKING_AWAY: 0.0,
        STATE_EYES_CLOSED: 0.0,
        STATE_FACE_NOT_DETECTED: 0.0,
        STATE_UNCERTAIN: 0.0,
        STATE_CAMERA_UNAVAILABLE: 0.0,
    }

    total_valid_sec = 0.0
    total_screen_sec = 0.0
    total_face_sec = 0.0
    total_cam_unavail_sec = 0.0

    for item in sessions_with_records:
        sess = item.get("session") or {}
        records = item.get("records") or []
        if not records:
            continue

        m = compute_session_metrics(records)
        student_name = str(sess.get("user_name") or f"User {sess.get('user_id', '?')}")
        student_email = str(sess.get("user_email") or "")
        sess_label = f"Session #{sess.get('id', '?')}"

        total_valid_sec += m.valid_observation_sec
        total_screen_sec += m.screen_oriented_sec
        total_face_sec += m.face_detected_sec
        total_cam_unavail_sec += m.camera_unavailable_sec

        state_totals[STATE_SCREEN_ORIENTED] += m.screen_oriented_sec
        state_totals[STATE_LOOKING_AWAY] += m.looking_away_sec
        state_totals[STATE_EYES_CLOSED] += m.eyes_closed_sec
        state_totals[STATE_FACE_NOT_DETECTED] += m.face_absent_sec
        state_totals[STATE_UNCERTAIN] += m.uncertain_sec
        state_totals[STATE_CAMERA_UNAVAILABLE] += m.camera_unavailable_sec

        heatmap_rows.append(
            {
                "Student": student_name,
                "Session": sess_label,
                "Visual Attention (%)": m.visual_attention_pct,
            }
        )

        bucket = per_student.setdefault(
            student_name,
            {
                "Student": student_name,
                "Email": student_email,
                "Sessions": 0,
                "Valid Time (s)": 0.0,
                "Screen-Oriented (s)": 0.0,
                "Looking Away (s)": 0.0,
                "Eyes Closed (s)": 0.0,
                "Face Absent (s)": 0.0,
                "Camera Unavailable (s)": 0.0,
                "Face Detected (s)": 0.0,
            },
        )
        bucket["Sessions"] += 1
        bucket["Valid Time (s)"] += m.valid_observation_sec
        bucket["Screen-Oriented (s)"] += m.screen_oriented_sec
        bucket["Looking Away (s)"] += m.looking_away_sec
        bucket["Eyes Closed (s)"] += m.eyes_closed_sec
        bucket["Face Absent (s)"] += m.face_absent_sec
        bucket["Camera Unavailable (s)"] += m.camera_unavailable_sec
        bucket["Face Detected (s)"] += m.face_detected_sec

    student_rows = []
    for row in per_student.values():
        valid = row["Valid Time (s)"]
        attn_pct = round((row["Screen-Oriented (s)"] / valid) * 100.0, 1) if valid > 0 else 0.0
        face_pct = round((row["Face Detected (s)"] / valid) * 100.0, 1) if valid > 0 else 0.0
        student_rows.append(
            {
                "Student": row["Student"],
                "Email": row["Email"],
                "Sessions": row["Sessions"],
                "Valid Time (s)": round(valid, 1),
                "Visual Attention (%)": attn_pct,
                "Face Detection (%)": face_pct,
                "Looking Away (s)": round(row["Looking Away (s)"], 1),
                "Eyes Closed (s)": round(row["Eyes Closed (s)"], 1),
                "Camera Unavailable (s)": round(row["Camera Unavailable (s)"], 1),
            }
        )

    student_df = pd.DataFrame(student_rows)
    if not student_df.empty:
        student_df = student_df.sort_values("Visual Attention (%)", ascending=False).reset_index(drop=True)

    heatmap_df = pd.DataFrame(heatmap_rows)
    avg_attn = round((total_screen_sec / total_valid_sec) * 100.0, 1) if total_valid_sec > 0 else 0.0
    avg_face = round((total_face_sec / total_valid_sec) * 100.0, 1) if total_valid_sec > 0 else 0.0

    return {
        "total_sessions": len(heatmap_rows),
        "unique_students": len(student_rows),
        "avg_visual_attention_pct": avg_attn,
        "avg_face_detection_pct": avg_face,
        "total_valid_sec": round(total_valid_sec, 1),
        "total_camera_unavailable_sec": round(total_cam_unavail_sec, 1),
        "student_df": student_df,
        "heatmap_df": heatmap_df,
        "state_totals": {k: round(v, 1) for k, v in state_totals.items()},
    }
