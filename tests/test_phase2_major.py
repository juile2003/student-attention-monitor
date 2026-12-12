"""Phase 2 (Major Project) unit and UI tests."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import models.model as model_mod
import models.train as train_mod
from analytics.attention import AttentionClassifier, SessionAlertEvaluator
from analytics.graph import (
    plot_classroom_comparison,
    plot_classroom_heatmap,
    plot_model_benchmark_comparison,
    plot_roc_curves,
)
from analytics.metrics import compute_classroom_summary
from config.settings import (
    LEFT_EYE_EAR_INDICES,
    LEFT_IRIS_INDICES,
    RIGHT_EYE_EAR_INDICES,
    RIGHT_IRIS_INDICES,
    STATE_EYES_CLOSED,
    STATE_FACE_NOT_DETECTED,
    STATE_LOOKING_AWAY,
    STATE_SCREEN_ORIENTED,
)
from database.db import DatabaseManager
from detection.eye_detection import EyeDetector
from detection.face_detection import apply_low_light_enhancement
from detection.gaze_tracking import GazeTracker
from detection.head_pose import ScalarKalmanFilter
from models.predict import AttentionPredictor
from reports.report_generator import export_classroom_csv, export_classroom_pdf


def test_low_light_clahe_and_kalman_filter():
    dark = np.full((120, 160, 3), 25, dtype=np.uint8)
    enhanced, applied = apply_low_light_enhancement(dark)
    assert applied is True
    assert enhanced.shape == dark.shape
    assert float(np.mean(enhanced)) > float(np.mean(dark))

    bright = np.full((120, 160, 3), 180, dtype=np.uint8)
    same, applied_bright = apply_low_light_enhancement(bright)
    assert applied_bright is False
    assert np.array_equal(same, bright)

    kf = ScalarKalmanFilter()
    first = kf.update(10.0)
    second = kf.update(30.0)
    assert first == 10.0
    assert 10.0 < second < 30.0


def test_perclos_and_gaze_center_calibration():
    detector = EyeDetector(ear_threshold=0.22)
    pts_open = np.zeros((478, 3), dtype=np.float64)
    for eye_idx, x0 in ((LEFT_EYE_EAR_INDICES, 200.0), (RIGHT_EYE_EAR_INDICES, 100.0)):
        coords = [
            [x0, 100.0, 0.0],
            [x0 + 10.0, 91.0, 0.0],
            [x0 + 20.0, 91.0, 0.0],
            [x0 + 30.0, 100.0, 0.0],
            [x0 + 20.0, 109.0, 0.0],
            [x0 + 10.0, 109.0, 0.0],
        ]
        for idx, c in zip(eye_idx, coords):
            pts_open[idx] = c

    pts_closed = pts_open.copy()
    for eye_idx, x0 in ((LEFT_EYE_EAR_INDICES, 200.0), (RIGHT_EYE_EAR_INDICES, 100.0)):
        coords = [
            [x0, 100.0, 0.0],
            [x0 + 10.0, 99.0, 0.0],
            [x0 + 20.0, 99.0, 0.0],
            [x0 + 30.0, 100.0, 0.0],
            [x0 + 20.0, 101.0, 0.0],
            [x0 + 10.0, 101.0, 0.0],
        ]
        for idx, c in zip(eye_idx, coords):
            pts_closed[idx] = c

    detector.update(pts_open, timestamp=1.0)
    res_closed = detector.update(pts_closed, timestamp=2.0)
    assert res_closed.perclos_pct == 50.0

    tracker = GazeTracker()
    tracker.calibrate_center(0.62, 0.50)
    pts_open[LEFT_IRIS_INDICES[0]] = [218.6, 100.0, 0.0]  # 0.62 ratio
    pts_open[RIGHT_IRIS_INDICES[0]] = [118.6, 100.0, 0.0]
    gaze = tracker.estimate(pts_open)
    assert gaze.direction == "Looking Center"


def test_note_taking_grace_window_and_alert_evaluator():
    clf = AttentionClassifier(window_size=1, min_share=0.5, note_taking_grace_sec=3.0)
    # Brief downward look at t=0.0 and t=2.0 stays Screen-Oriented
    r1 = clf.update(True, True, False, "Open", "Looking Down", "Looking Down", True, head_pitch=-22.0, timestamp=0.0)
    assert r1.smoothed_state == STATE_SCREEN_ORIENTED
    assert r1.note_taking_grace_active is True

    r2 = clf.update(True, True, False, "Open", "Looking Down", "Looking Down", True, head_pitch=-22.0, timestamp=2.0)
    assert r2.smoothed_state == STATE_SCREEN_ORIENTED

    # Sustained downward look beyond 3.0s transitions to Looking Away
    r3 = clf.update(True, True, False, "Open", "Looking Down", "Looking Down", True, head_pitch=-22.0, timestamp=4.0)
    assert r3.smoothed_state == STATE_LOOKING_AWAY
    assert r3.note_taking_grace_active is False

    evaluator = SessionAlertEvaluator(
        looking_away_threshold_sec=5.0,
        face_absent_threshold_sec=5.0,
        perclos_threshold_pct=15.0,
        cooldown_sec=10.0,
    )
    assert evaluator.evaluate(STATE_LOOKING_AWAY, perclos_pct=2.0, timestamp=1.0) == []
    alerts = evaluator.evaluate(STATE_LOOKING_AWAY, perclos_pct=20.0, timestamp=7.0)
    types = {a.alert_type for a in alerts}
    assert "prolonged_looking_away" in types
    assert "high_perclos" in types


def test_phase2_multi_model_training_and_benchmarking(tmp_path: Path, monkeypatch):
    rows = []
    # 12 Screen-Oriented, 12 Looking Away, 12 Eyes Closed
    for i in range(12):
        rows.append({
            "ear_avg": 0.29 + (i % 3) * 0.01,
            "ear_left": 0.29,
            "ear_right": 0.29,
            "gaze_h_ratio": 0.50,
            "gaze_v_ratio": 0.50,
            "head_yaw": float((i % 5) - 2),
            "head_pitch": 1.0,
            "head_roll": 0.5,
            "label": STATE_SCREEN_ORIENTED,
        })
        rows.append({
            "ear_avg": 0.27,
            "ear_left": 0.27,
            "ear_right": 0.27,
            "gaze_h_ratio": 0.78,
            "gaze_v_ratio": 0.50,
            "head_yaw": 28.0 + (i % 4),
            "head_pitch": -3.0,
            "head_roll": 1.0,
            "label": STATE_LOOKING_AWAY,
        })
        rows.append({
            "ear_avg": 0.13 + (i % 2) * 0.01,
            "ear_left": 0.13,
            "ear_right": 0.13,
            "gaze_h_ratio": 0.50,
            "gaze_v_ratio": 0.50,
            "head_yaw": 1.0,
            "head_pitch": -5.0,
            "head_roll": 0.0,
            "label": STATE_EYES_CLOSED,
        })

    csv_path = tmp_path / "attention_features.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    rf_p = tmp_path / "rf.joblib"
    mlp_p = tmp_path / "mlp.joblib"
    meta_p = tmp_path / "meta.json"
    bench_p = tmp_path / "bench.json"

    monkeypatch.setattr(train_mod, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train_mod, "RF_MODEL_PATH", rf_p)
    monkeypatch.setattr(train_mod, "MLP_MODEL_PATH", mlp_p)
    monkeypatch.setattr(train_mod, "MODEL_META_PATH", meta_p)
    monkeypatch.setattr(train_mod, "BENCHMARK_META_PATH", bench_p)
    monkeypatch.setattr(model_mod, "RF_MODEL_PATH", rf_p)
    monkeypatch.setattr(model_mod, "MLP_MODEL_PATH", mlp_p)
    monkeypatch.setattr(model_mod, "MODEL_META_PATH", meta_p)
    monkeypatch.setattr(model_mod, "BENCHMARK_META_PATH", bench_p)

    meta = train_mod.train_from_csv(csv_path, dataset_name="Unit Test Dataset")
    assert rf_p.exists()
    assert mlp_p.exists()
    assert meta_p.exists()
    assert bench_p.exists()
    assert (tmp_path / "confusion_matrix.png").exists()
    assert meta["accuracy"] >= 0.9
    assert meta["mlp_accuracy"] >= 0.9

    bench = model_mod.load_benchmark_results(bench_p)
    assert bench is not None
    assert len(bench["models"]) == 3
    bar_fig = plot_model_benchmark_comparison(bench["models"])
    roc_fig = plot_roc_curves(bench["models"])
    assert len(bar_fig.data) == 4
    assert len(roc_fig.data) >= 2

    import models.predict as predict_mod
    monkeypatch.setattr(predict_mod, "RF_MODEL_PATH", rf_p)
    monkeypatch.setattr(predict_mod, "MLP_MODEL_PATH", mlp_p)
    predictor = AttentionPredictor(model_choice="Neural Network (MLP)")
    pred = predictor.predict(
        True, True, False, "Closed", "Unknown", "Forward", True,
        ear_avg=0.13, ear_left=0.13, ear_right=0.13, gaze_h_ratio=0.5, gaze_v_ratio=0.5,
        head_yaw=1.0, head_pitch=-5.0, head_roll=0.0,
    )
    assert pred == STATE_EYES_CLOSED


def test_classroom_db_summary_and_batch_reports(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "class_test.db")
    cid = db.get_or_create_classroom("AI Lab Cohort", "AI-2026", "Dr. Rao")
    assert cid > 0

    u1 = db.get_or_create_user("Alice", "alice@univ.edu")
    u2 = db.get_or_create_user("Bob", "bob@univ.edu")
    s1 = db.create_session(u1, classroom_code="AI-2026", source_mode="Live Webcam")
    s2 = db.create_session(u2, classroom_code="AI-2026", source_mode="Browser Camera Snapshot")

    db.log_attention_record(s1, True, "Looking Center", "Open", 1.0, 0.0, 0.0, STATE_SCREEN_ORIENTED, "2026-12-12T10:00:00+00:00")
    db.log_attention_record(s1, True, "Looking Center", "Open", 2.0, 0.0, 0.0, STATE_SCREEN_ORIENTED, "2026-12-12T10:00:02+00:00")
    db.log_attention_record(s2, True, "Looking Right", "Open", 28.0, 0.0, 0.0, STATE_LOOKING_AWAY, "2026-12-12T10:00:00+00:00")
    db.log_attention_record(s2, False, "Unknown", "Unknown", 0.0, 0.0, 0.0, STATE_FACE_NOT_DETECTED, "2026-12-12T10:00:02+00:00")
    db.log_session_alert(s2, "prolonged_looking_away", "warning", "Looking away >= 10s")

    items = db.get_classroom_sessions_with_records(classroom_code="AI-2026")
    summary = compute_classroom_summary(items)
    assert summary["unique_students"] == 2
    assert summary["total_sessions"] == 2
    assert summary["avg_visual_attention_pct"] == 50.0
    assert len(db.list_session_alerts(s2)) == 1

    comp_fig = plot_classroom_comparison(summary["student_df"])
    heat_fig = plot_classroom_heatmap(summary["heatmap_df"])
    assert len(comp_fig.data) == 1
    assert len(heat_fig.data) == 1

    c_csv = export_classroom_csv("AI-2026", summary["student_df"], output_dir=tmp_path / "exports")
    c_pdf = export_classroom_pdf("AI-2026", summary, output_dir=tmp_path / "exports")
    assert c_csv.exists()
    assert c_pdf.exists() and c_pdf.stat().st_size > 1000


def test_app_rbac_classroom_and_model_pages(tmp_path: Path):
    st.cache_resource.clear()
    test_db = DatabaseManager(db_path=tmp_path / "ui_phase2.db")
    uid = test_db.get_or_create_user("Alice", "alice@univ.edu")
    sid = test_db.create_session(uid, classroom_code="MCA-2026", source_mode="Simulated Demo Feed")
    test_db.log_attention_record(
        sid, True, "Looking Center", "Open", 1.0, 0.0, 0.0, STATE_SCREEN_ORIENTED, "2026-12-12T10:00:00+00:00"
    )
    test_db.log_session_alert(sid, "prolonged_looking_away", "warning", "Sample alert")
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    with patch("database.db.DatabaseManager", return_value=test_db):
        at = AppTest.from_file(app_path, default_timeout=15).run()
        assert not at.exception
        assert at.session_state["dark_mode"] is False

        # Navigate to Classroom Overview while Student -> locked warning shown
        at.radio(key="nav_page").set_value("Classroom Overview").run()
        assert not at.exception
        assert len(at.warning) >= 1

        # Unlock Instructor RBAC -> renders charts AND Per-Student Aggregated Metrics dataframe
        at.segmented_control(key="access_role_control").set_value("Instructor").run()
        at.text_input(key="instructor_pin_input").set_value("2026")
        at.button(key="unlock_instructor_btn").click().run()
        assert not at.exception
        assert at.session_state["instructor_unlocked"] is True
        assert len(at.get("plotly_chart")) == 2
        assert len(at.dataframe) >= 1

        # Navigate to Session History -> renders sessions dataframe cleanly
        at.radio(key="nav_page").set_value("Session History").run()
        assert not at.exception
        assert len(at.dataframe) >= 1

        # Navigate to Model Information
        at.radio(key="nav_page").set_value("Model Information").run()
        assert not at.exception

    st.cache_resource.clear()


def test_browser_camera_snapshot_flow(tmp_path: Path):
    import cv2

    st.cache_resource.clear()
    test_db = DatabaseManager(db_path=tmp_path / "cam_snap.db")
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok

    with patch("database.db.DatabaseManager", return_value=test_db):
        at = AppTest.from_file(app_path, default_timeout=15).run()
        assert not at.exception

        # Selecting Browser Camera Snapshot immediately shows camera_input without needing Start first
        at.selectbox(key="video_source_select").select("Browser Camera Snapshot").run()
        assert not at.exception
        assert len(at.camera_input) == 1

        # Taking a snapshot auto-starts session, processes frame, and updates live_records + graphs
        at.camera_input(key="browser_camera_input").upload("snap.jpg", buf.tobytes()).run()
        assert not at.exception
        assert at.session_state["monitoring"] is True
        assert len(at.session_state["live_records"]) == 1
        assert len(at.get("plotly_chart")) == 5

        # Stopping monitoring must stay stopped even though camera_input still holds the photo
        at.button(key="stop_monitoring_btn").click().run()
        assert not at.exception
        assert at.session_state["monitoring"] is False

    st.cache_resource.clear()
