"""Unit tests for attention classification, time-weighted metrics, DB, and reports."""

from pathlib import Path

from analytics.attention import AttentionClassifier
from analytics.graph import save_report_charts
from analytics.metrics import (
    compute_session_metrics,
    derive_blink_series_from_records,
    records_to_dataframe,
)
from config.settings import (
    STATE_CAMERA_UNAVAILABLE,
    STATE_EYES_CLOSED,
    STATE_FACE_NOT_DETECTED,
    STATE_LOOKING_AWAY,
    STATE_SCREEN_ORIENTED,
    STATE_UNCERTAIN,
)
from database.db import DatabaseManager
from reports.report_generator import export_session_csv, export_session_pdf


def test_attention_classifier_states_and_camera_separation():
    clf = AttentionClassifier(window_size=3, min_share=0.5)

    # Camera unavailable takes immediate priority
    res = clf.update(
        camera_available=False,
        face_detected=False,
        multiple_faces=False,
        eye_state="Unknown",
        gaze_direction="Unknown",
        head_direction="Unknown",
        head_pose_valid=False,
    )
    assert res.smoothed_state == STATE_CAMERA_UNAVAILABLE
    assert res.visual_score is None

    # Screen oriented
    for _ in range(3):
        res = clf.update(True, True, False, "Open", "Looking Center", "Forward", True)
    assert res.smoothed_state == STATE_SCREEN_ORIENTED
    assert res.visual_score == 100.0

    # Prolonged eyes closed
    for _ in range(3):
        res = clf.update(True, True, False, "Closed", "Unknown", "Forward", True)
    assert res.smoothed_state == STATE_EYES_CLOSED

    # Looking away
    for _ in range(3):
        res = clf.update(True, True, False, "Open", "Looking Left", "Looking Left", True)
    assert res.smoothed_state == STATE_LOOKING_AWAY

    # Face absent
    for _ in range(3):
        res = clf.update(True, False, False, "Unknown", "Unknown", "Unknown", False)
    assert res.smoothed_state == STATE_FACE_NOT_DETECTED

    # Multiple faces -> Uncertain
    for _ in range(3):
        res = clf.update(True, True, True, "Open", "Looking Center", "Forward", True)
    assert res.smoothed_state == STATE_UNCERTAIN


def test_time_weighted_metrics_excludes_camera_unavailable():
    records = [
        {
            "timestamp": "2026-12-11T10:00:00.000+00:00",
            "face_detected": True,
            "gaze_direction": "Looking Center",
            "eye_state": "Open",
            "head_yaw": 1.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "predicted_state": STATE_SCREEN_ORIENTED,
        },
        {
            "timestamp": "2026-12-11T10:00:01.000+00:00",
            "face_detected": True,
            "gaze_direction": "Looking Right",
            "eye_state": "Open",
            "head_yaw": 28.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "predicted_state": STATE_LOOKING_AWAY,
        },
        {
            "timestamp": "2026-12-11T10:00:02.000+00:00",
            "face_detected": False,
            "gaze_direction": "Unknown",
            "eye_state": "Unknown",
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "predicted_state": STATE_CAMERA_UNAVAILABLE,
        },
        {
            "timestamp": "2026-12-11T10:00:03.000+00:00",
            "face_detected": False,
            "gaze_direction": "Unknown",
            "eye_state": "Unknown",
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "predicted_state": STATE_CAMERA_UNAVAILABLE,
        },
    ]

    metrics = compute_session_metrics(records, blink_count=2)
    assert metrics.screen_oriented_sec == 1.0
    assert metrics.looking_away_sec == 1.0
    assert metrics.camera_unavailable_sec == 2.0
    assert metrics.valid_observation_sec == 2.0
    # 1.0s screen-oriented / 2.0s valid = 50.0% (camera unavailable excluded!)
    assert metrics.visual_attention_pct == 50.0


def test_sqlite_and_report_export(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "test.db")
    uid = db.get_or_create_user("Alice", "alice@example.com")
    sid = db.create_session(uid)
    db.log_attention_record(
        session_id=sid,
        face_detected=True,
        gaze_direction="Looking Center",
        eye_state="Open",
        head_yaw=2.0,
        head_pitch=-1.0,
        head_roll=0.5,
        predicted_state=STATE_SCREEN_ORIENTED,
        timestamp="2026-12-11T10:00:00.000+00:00",
    )
    db.log_attention_record(
        session_id=sid,
        face_detected=True,
        gaze_direction="Looking Left",
        eye_state="Open",
        head_yaw=-25.0,
        head_pitch=0.0,
        head_roll=1.0,
        predicted_state=STATE_LOOKING_AWAY,
        timestamp="2026-12-11T10:00:01.000+00:00",
    )
    db.end_session(sid, duration=2.0)

    session_info = db.get_session(sid)
    records = db.get_session_records(sid)
    assert session_info is not None
    assert len(records) == 2

    csv_path = export_session_csv(sid, records, output_dir=tmp_path / "reports", db=db)
    pdf_path = export_session_pdf(session_info, records, blink_count=1, output_dir=tmp_path / "reports", db=db)
    assert csv_path.exists()
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 1000
    assert len(db.list_reports(sid)) == 2


def test_full_graph_report_and_blink_reconstruction(tmp_path: Path):
    records = [
        {
            "timestamp": "2026-12-12T10:00:00.000+00:00",
            "face_detected": True,
            "gaze_direction": "Looking Center",
            "eye_state": "Open",
            "head_yaw": 1.0,
            "head_pitch": 0.5,
            "head_roll": 0.0,
            "predicted_state": STATE_SCREEN_ORIENTED,
        },
        {
            "timestamp": "2026-12-12T10:00:01.000+00:00",
            "face_detected": True,
            "gaze_direction": "Looking Center",
            "eye_state": "Blinking",
            "head_yaw": 2.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "predicted_state": STATE_SCREEN_ORIENTED,
        },
        {
            "timestamp": "2026-12-12T10:00:02.000+00:00",
            "face_detected": True,
            "gaze_direction": "Looking Left",
            "eye_state": "Open",
            "head_yaw": -25.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "predicted_state": STATE_LOOKING_AWAY,
        },
    ]
    blink_df, total_blinks = derive_blink_series_from_records(records)
    assert total_blinks == 1
    assert len(blink_df) == 3
    assert blink_df["blink_rate_per_min"].iloc[-1] == 1.0

    metrics = compute_session_metrics(records)
    assert metrics.blink_count == 1
    assert metrics.blink_rate_per_min > 0.0

    chart_path = tmp_path / "full_5_graph_report.png"
    out = save_report_charts(records_to_dataframe(records), metrics, chart_path, blink_series=blink_df)
    assert out is not None and out.exists() and out.stat().st_size > 10000

    pdf_path = export_session_pdf(
        {"id": 7, "user_name": "Test Student", "user_email": "test@example.com", "start_time": "2026-12-12T10:00:00.000+00:00"},
        records,
        output_dir=tmp_path / "reports",
    )
    assert pdf_path.exists()
    pdf_bytes = pdf_path.read_bytes()
    page_count = pdf_bytes.count(b"/Type /Page") - pdf_bytes.count(b"/Type /Pages")
    assert page_count == 2
