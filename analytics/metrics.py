"""Time-weighted session analytics and summary metrics calculation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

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


def derive_blink_series_from_records(
    records: List[Dict[str, Any]],
    window_sec: float = 60.0,
) -> Tuple[pd.DataFrame, int]:
    """
    Reconstruct blink count and trailing blink-rate time series from ordered records.

    Counts transitions into eye_state == 'Blinking' and computes the rolling count
    over the trailing window_sec interval to align with EyeDetector.blink_rate_per_min.
    """
    if not records:
        return pd.DataFrame(columns=["elapsed_sec", "blink_rate_per_min"]), 0

    parsed = [_parse_iso_ts(r.get("timestamp")) for r in records]
    t0 = next((t for t in parsed if t is not None), 0.0)

    blink_times: deque[float] = deque()
    series_rows: List[Dict[str, float]] = []
    total_blinks = 0
    prev_eye_state: Optional[str] = None

    for i, (rec, ts) in enumerate(zip(records, parsed)):
        elapsed = round((ts - t0) if ts is not None else i * 0.2, 2)
        eye_state = str(rec.get("eye_state", "Unknown"))
        if eye_state == "Blinking" and prev_eye_state != "Blinking":
            total_blinks += 1
            blink_times.append(elapsed)
        prev_eye_state = eye_state

        while blink_times and (elapsed - blink_times[0]) > window_sec:
            blink_times.popleft()

        series_rows.append(
            {
                "elapsed_sec": elapsed,
                "blink_rate_per_min": float(len(blink_times)),
            }
        )

    return pd.DataFrame(series_rows), total_blinks


def compute_session_metrics(
    records: List[Dict[str, Any]],
    blink_count: Optional[int] = None,
    max_step_sec: float = 2.0,
) -> SessionMetrics:
    """
    Compute time-weighted session statistics from ordered telemetry records.

    Missing or camera-unavailable intervals are tracked separately and excluded
    from the visual attention denominator. When blink_count is None, blink events
    are inferred from transitions into eye_state == 'Blinking'.
    """
    resolved_blinks = (
        derive_blink_series_from_records(records)[1]
        if blink_count is None
        else int(blink_count)
    )
    if not records:
        return SessionMetrics(blink_count=resolved_blinks)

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

    metrics = SessionMetrics(blink_count=resolved_blinks, record_count=len(records))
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
            metrics.blink_rate_per_min = round(resolved_blinks / minutes, 2)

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
