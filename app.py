"""Streamlit Dashboard for the AI Student Attention Monitoring System (Phase 2 Complete)."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Avoid non-writable ~/.matplotlib warnings in restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from analytics.attention import AttentionClassifier, SessionAlertEvaluator
from analytics.graph import (
    plot_attention_vs_time,
    plot_blink_frequency,
    plot_classroom_comparison,
    plot_classroom_heatmap,
    plot_head_position_distribution,
    plot_looking_away_breakdown,
    plot_model_benchmark_comparison,
    plot_roc_curves,
    plot_session_timeline,
)
from analytics.metrics import (
    compute_classroom_summary,
    compute_session_metrics,
    derive_blink_stats_from_records,
    records_to_dataframe,
)
from config.settings import (
    CAMERA_INDEX,
    DATASETS_DIR,
    DEFAULT_INSTRUCTOR_PIN,
    MODELS_DIR,
    NOTE_TAKING_GRACE_SEC,
    STATE_CAMERA_UNAVAILABLE,
)
from dashboard.components import (
    generate_demo_telemetry,
    inject_theme_css,
    render_demo_preview_frame,
    render_metric_card,
    render_status_pill,
    render_top_metric_cards,
)
from database.db import DatabaseManager, utc_now_iso
from detection.eye_detection import EyeDetector
from detection.face_detection import FaceDetector, WebcamManager
from detection.gaze_tracking import GazeTracker
from detection.head_pose import HeadPoseEstimator
from models.model import load_benchmark_results, load_model_status
from models.predict import AttentionPredictor
from models.train import append_labelled_samples_csv, train_from_csv
from reports.report_generator import (
    export_classroom_csv,
    export_classroom_pdf,
    export_session_csv,
    export_session_pdf,
)


st.set_page_config(
    page_title="AI Student Attention Monitoring System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "monitoring": False,
        "dark_mode": False,
        "access_role": "Student",
        "instructor_unlocked": False,
        "selected_classroom_code": "MCA-2026",
        "active_session_id": None,
        "last_session_id": None,
        "session_start_mono": None,
        "live_records": [],
        "blink_series": [],
        "live_alerts": [],
        "blink_count": 0,
        "blink_rate": 0.0,
        "last_perclos": 0.0,
        "last_face_status": "Stopped",
        "last_state": "Uncertain",
        "last_ear": 0.0,
        "last_ear_left": 0.0,
        "last_ear_right": 0.0,
        "last_ear_thresh": 0.21,
        "last_eye_state": "Unknown",
        "last_gaze": "Unknown",
        "last_gaze_h": 0.5,
        "last_gaze_v": 0.5,
        "last_yaw": 0.0,
        "last_pitch": 0.0,
        "last_roll": 0.0,
        "last_head_dir": "Unknown",
        "camera_error": None,
        "input_source": "Live Webcam",
        "demo_scenario": "Auto Cycle",
        "enable_clahe": True,
        "enable_kalman": True,
        "note_taking_grace_sec": NOTE_TAKING_GRACE_SEC,
        "model_choice": "Auto (Best Trained)",
        "last_exported_pdf": None,
        "last_exported_csv": None,
        "last_history_pdf": None,
        "last_history_csv": None,
        "last_history_session_id": None,
        "selected_user_id": 1,
        "collected_samples": [],
        "_last_db_log": 0.0,
        "_live_step": 0,
        "_last_snapshot_digest": None,
        "_last_snapshot_telemetry": None,
        "_webcam": None,
        "_eye_detector": None,
        "_gaze_tracker": None,
        "_head_pose_estimator": None,
        "_classifier": None,
        "_predictor": None,
        "_alert_evaluator": None,
        "_calibrate_prev": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _release_webcam() -> None:
    """Release any open WebcamManager stored in session state."""
    webcam = st.session_state.get("_webcam")
    if webcam is not None:
        try:
            webcam.release()
        except Exception:
            pass
        st.session_state._webcam = None


def _ensure_live_processors(calibrate: bool = False) -> None:
    """Ensure Phase 2 CV, classifier, predictor, and alert processors exist in session state."""
    if st.session_state.get("_eye_detector") is None:
        eye_detector = EyeDetector()
        if calibrate:
            eye_detector.start_calibration()
        st.session_state._eye_detector = eye_detector
    elif calibrate and not st.session_state.get("_calibrate_prev", False):
        st.session_state._eye_detector.start_calibration()
    st.session_state._calibrate_prev = calibrate

    if st.session_state.get("_gaze_tracker") is None:
        st.session_state._gaze_tracker = GazeTracker()

    use_kalman = bool(st.session_state.get("enable_kalman", True))
    if st.session_state.get("_head_pose_estimator") is None:
        st.session_state._head_pose_estimator = HeadPoseEstimator(use_kalman=use_kalman)
    else:
        st.session_state._head_pose_estimator.use_kalman = use_kalman

    grace_sec = float(st.session_state.get("note_taking_grace_sec", NOTE_TAKING_GRACE_SEC))
    if st.session_state.get("_classifier") is None:
        st.session_state._classifier = AttentionClassifier(note_taking_grace_sec=grace_sec)
    else:
        st.session_state._classifier.note_taking_grace_sec = grace_sec

    model_choice = str(st.session_state.get("model_choice", "Auto (Best Trained)"))
    if (
        st.session_state.get("_predictor") is None
        or st.session_state._predictor.model_choice != model_choice
    ):
        st.session_state._predictor = AttentionPredictor(
            model_choice=model_choice,
            note_taking_grace_sec=grace_sec,
        )
    else:
        st.session_state._predictor.rule_classifier.note_taking_grace_sec = grace_sec

    if st.session_state.get("_alert_evaluator") is None:
        st.session_state._alert_evaluator = SessionAlertEvaluator()


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager()


@st.cache_resource
def get_face_detector() -> FaceDetector:
    return FaceDetector()


def _finalize_active_session(db: DatabaseManager) -> None:
    _release_webcam()
    sid = st.session_state.active_session_id
    if sid is not None:
        start_mono = st.session_state.session_start_mono
        duration = (time.monotonic() - start_mono) if start_mono else 0.0
        db.end_session(sid, duration=round(duration, 2))
    st.session_state.monitoring = False
    st.session_state.active_session_id = None


def _start_new_session(db: DatabaseManager, user_id: int) -> None:
    _release_webcam()
    sid = db.create_session(
        user_id=user_id,
        classroom_code=st.session_state.get("selected_classroom_code", "MCA-2026"),
        source_mode=st.session_state.get("input_source", "Live Webcam"),
    )
    st.session_state.active_session_id = sid
    st.session_state.last_session_id = sid
    st.session_state.session_start_mono = time.monotonic()
    st.session_state.live_records = []
    st.session_state.blink_series = []
    st.session_state.live_alerts = []
    st.session_state.blink_count = 0
    st.session_state.blink_rate = 0.0
    st.session_state.last_perclos = 0.0
    st.session_state.camera_error = None
    st.session_state.last_exported_pdf = None
    st.session_state.last_exported_csv = None
    st.session_state._last_db_log = 0.0
    st.session_state._live_step = 0
    st.session_state._last_snapshot_digest = None
    st.session_state._last_snapshot_telemetry = None
    st.session_state._eye_detector = None
    st.session_state._gaze_tracker = None
    st.session_state._head_pose_estimator = None
    st.session_state._classifier = None
    st.session_state._predictor = None
    st.session_state._alert_evaluator = None
    _ensure_live_processors(calibrate=bool(st.session_state.get("auto_calibrate_ear", False)))
    st.session_state.monitoring = True


def _render_graphs_grid(
    records: List[Dict[str, Any]],
    blink_series: List[Dict[str, Any]],
    blink_count: int,
    dark_mode: bool,
) -> None:
    metrics = compute_session_metrics(records, blink_count=blink_count)
    df = records_to_dataframe(records)
    blink_df = pd.DataFrame(blink_series)
    theme_suffix = "dark" if dark_mode else "light"

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            plot_attention_vs_time(df, dark_mode=dark_mode),
            width="stretch",
            key=f"attn_chart_{theme_suffix}",
            alt="Estimated visual attention score over elapsed session time",
        )
    with col2:
        st.plotly_chart(
            plot_blink_frequency(blink_df, dark_mode=dark_mode),
            width="stretch",
            key=f"blink_chart_{theme_suffix}",
            alt="Blink rate per minute over elapsed session time",
        )

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            plot_head_position_distribution(metrics, dark_mode=dark_mode),
            width="stretch",
            key=f"head_chart_{theme_suffix}",
            alt="Total seconds spent in each head orientation category",
        )
    with col4:
        st.plotly_chart(
            plot_looking_away_breakdown(metrics, dark_mode=dark_mode),
            width="stretch",
            key=f"away_chart_{theme_suffix}",
            alt="Duration breakdown across visual attention states",
        )

    st.plotly_chart(
        plot_session_timeline(df, dark_mode=dark_mode),
        width="stretch",
        key=f"timeline_chart_{theme_suffix}",
        alt="Timeline of estimated visual attention state transitions over elapsed seconds",
    )


@st.fragment(run_every=1.0)
def _live_graphs_fragment(dark_mode: bool) -> None:
    """Auto-refreshing fragment for real-time session graphs while monitoring is active."""
    _render_graphs_grid(
        st.session_state.live_records,
        st.session_state.blink_series,
        st.session_state.blink_count,
        dark_mode=dark_mode,
    )


def _render_export_controls(db: DatabaseManager) -> None:
    sid = st.session_state.active_session_id or st.session_state.get("last_session_id")
    records = st.session_state.live_records
    blink_series = st.session_state.blink_series
    blink_count = st.session_state.blink_count
    if not records:
        all_sessions = db.list_sessions()
        if all_sessions:
            sid = all_sessions[0]["id"]
            records = db.get_session_records(sid)
            blink_count, blink_series = derive_blink_stats_from_records(records)
    elif not blink_series:
        derived_blinks, blink_series = derive_blink_stats_from_records(records)
        if blink_count == 0:
            blink_count = derived_blinks

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Export CSV Report", width="stretch", disabled=not bool(records), key="export_csv_btn"):
            path = export_session_csv(sid or 0, records, db=db if sid else None)
            st.session_state.last_exported_csv = str(path)
            st.success(f"CSV exported: `{path.name}`")
    with c2:
        if st.button("Export PDF Report", width="stretch", disabled=not bool(records), key="export_pdf_btn"):
            session_info = (
                db.get_session(sid)
                if sid
                else {
                    "id": 0,
                    "user_name": "Demo Student",
                    "user_email": "student@bca-project.local",
                    "start_time": utc_now_iso(),
                }
            )
            path = export_session_pdf(
                session_info=session_info,
                records=records,
                blink_count=blink_count,
                db=db if sid else None,
                blink_series=blink_series,
            )
            st.session_state.last_exported_pdf = str(path)
            st.success(f"PDF exported: `{path.name}`")

    if st.session_state.last_exported_pdf and Path(st.session_state.last_exported_pdf).exists():
        pdf_bytes = Path(st.session_state.last_exported_pdf).read_bytes()
        st.download_button(
            "Download Latest PDF Report",
            data=pdf_bytes,
            file_name=Path(st.session_state.last_exported_pdf).name,
            mime="application/pdf",
            width="stretch",
            key="download_latest_pdf_btn",
        )
    if st.session_state.last_exported_csv and Path(st.session_state.last_exported_csv).exists():
        csv_bytes = Path(st.session_state.last_exported_csv).read_bytes()
        st.download_button(
            "Download Latest CSV Report",
            data=csv_bytes,
            file_name=Path(st.session_state.last_exported_csv).name,
            mime="text/csv",
            width="stretch",
            key="download_latest_csv_btn",
        )


def _render_stopped_monitoring_view() -> None:
    """Render static KPIs, status message, and last telemetry when monitoring is stopped."""
    metrics = compute_session_metrics(
        st.session_state.live_records, blink_count=st.session_state.blink_count
    )
    render_top_metric_cards(
        session_duration_sec=metrics.total_session_sec,
        face_status=st.session_state.last_face_status,
        visual_attention_pct=metrics.visual_attention_pct,
        blink_count=st.session_state.blink_count,
        blink_rate_per_min=st.session_state.blink_rate,
        perclos_pct=st.session_state.last_perclos,
    )
    vid_col, info_col = st.columns([1.6, 1.0])
    with vid_col:
        if st.session_state.camera_error:
            st.error(f"Camera Error: {st.session_state.camera_error}")
            st.warning(
                "Tip: On macOS, grant Camera permission to Terminal / VS Code in System Settings -> Privacy & Security -> Camera, "
                "or switch Video Source to **Browser Camera Snapshot** or **Simulated Demo Feed**."
            )
        else:
            st.info(
                "Monitoring is stopped. Click **Start Monitoring** to begin live webcam analysis "
                "(or switch to **Browser Camera Snapshot** / **Simulated Demo Feed**)."
            )
    with info_col:
        render_metric_card("Current Estimated State", st.session_state.last_state, "Ready")
        render_metric_card(
            "Head Pose (Yaw / Pitch / Roll)",
            f"{st.session_state.last_yaw:.1f}° / {st.session_state.last_pitch:.1f}° / {st.session_state.last_roll:.1f}°",
            f"Direction: {st.session_state.last_head_dir}",
        )
        render_metric_card(
            "Eye Aspect Ratio (EAR)",
            f"{st.session_state.last_ear:.3f}",
            f"State: {st.session_state.last_eye_state} (Thresh: {st.session_state.last_ear_thresh:.2f})",
        )


def _classify_frame_telemetry(
    face_detected: bool,
    multiple_faces: bool,
    eye_state: str,
    gaze_dir: str,
    head_dir: str,
    head_pose_valid: bool,
    ear_avg: float,
    ear_left: float,
    ear_right: float,
    gaze_h: float,
    gaze_v: float,
    yaw: float,
    pitch: float,
    roll: float,
    now_mono: float,
) -> tuple[str, str]:
    """Classify frame via selected Phase 2 ML model or temporal rule-based classifier."""
    classifier: AttentionClassifier = st.session_state._classifier
    predictor: AttentionPredictor = st.session_state._predictor

    rule_res = classifier.update(
        camera_available=True,
        face_detected=face_detected,
        multiple_faces=multiple_faces,
        eye_state=eye_state,
        gaze_direction=gaze_dir,
        head_direction=head_dir,
        head_pose_valid=head_pose_valid,
        head_pitch=pitch,
        timestamp=now_mono,
    )

    if predictor.is_ml_active and face_detected and not multiple_faces:
        ml_state = predictor.predict(
            camera_available=True,
            face_detected=face_detected,
            multiple_faces=multiple_faces,
            eye_state=eye_state,
            gaze_direction=gaze_dir,
            head_direction=head_dir,
            head_pose_valid=head_pose_valid,
            ear_avg=ear_avg,
            ear_left=ear_left,
            ear_right=ear_right,
            gaze_h_ratio=gaze_h,
            gaze_v_ratio=gaze_v,
            head_yaw=yaw,
            head_pitch=pitch,
            head_roll=roll,
            timestamp=now_mono,
        )
        return str(ml_state or rule_res.smoothed_state), f"Predicted via {predictor.model_choice}"

    return rule_res.smoothed_state, rule_res.confidence_note


def _process_bgr_frame(frame_bgr: np.ndarray, now_mono: float) -> Dict[str, Any]:
    """Run Phase 2 CV pipeline (CLAHE + MediaPipe + EAR/PERCLOS + Gaze + Kalman Pose) on one BGR frame."""
    face_detector = get_face_detector()
    eye_detector: EyeDetector = st.session_state._eye_detector
    gaze_tracker: GazeTracker = st.session_state._gaze_tracker
    head_pose_estimator: HeadPoseEstimator = st.session_state._head_pose_estimator

    use_clahe = bool(st.session_state.get("enable_clahe", True))
    face_res = face_detector.detect(frame_bgr, enhance_low_light=use_clahe)
    eye_res = eye_detector.update(face_res.landmarks_px, timestamp=now_mono)
    gaze_res = gaze_tracker.estimate(
        face_res.landmarks_px, eyes_closed=eye_res.is_closed
    )
    pose_res = head_pose_estimator.estimate(
        face_res.landmarks_px, frame_bgr.shape[:2]
    )

    smoothed_state, note = _classify_frame_telemetry(
        face_detected=face_res.face_detected,
        multiple_faces=face_res.multiple_faces,
        eye_state=eye_res.eye_state,
        gaze_dir=gaze_res.direction,
        head_dir=pose_res.direction,
        head_pose_valid=pose_res.valid,
        ear_avg=eye_res.avg_ear,
        ear_left=eye_res.left_ear,
        ear_right=eye_res.right_ear,
        gaze_h=gaze_res.horizontal_ratio,
        gaze_v=gaze_res.vertical_ratio,
        yaw=pose_res.yaw,
        pitch=pose_res.pitch,
        roll=pose_res.roll,
        now_mono=now_mono,
    )

    annotated = FaceDetector.draw_landmarks(frame_bgr, face_res)
    annotated = HeadPoseEstimator.draw_axes(
        annotated, face_res.landmarks_px, pose_res
    )
    overlay_label = f"State: {smoothed_state}" + (" [CLAHE]" if face_res.low_light_enhanced else "")
    cv2.putText(
        annotated,
        overlay_label,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (16, 185, 129),
        2,
    )
    preview_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    return {
        "preview_rgb": preview_rgb,
        "face_detected": face_res.face_detected,
        "face_status": face_res.status_text + (" (Low-Light CLAHE)" if face_res.low_light_enhanced else ""),
        "eye_state": eye_res.eye_state,
        "avg_ear": eye_res.avg_ear,
        "left_ear": eye_res.left_ear,
        "right_ear": eye_res.right_ear,
        "ear_thresh": eye_res.ear_threshold,
        "blink_count": eye_res.blink_count,
        "blink_rate": eye_res.blink_rate_per_min,
        "perclos_pct": eye_res.perclos_pct,
        "gaze_dir": gaze_res.direction,
        "gaze_h": gaze_res.horizontal_ratio,
        "gaze_v": gaze_res.vertical_ratio,
        "yaw": pose_res.yaw,
        "pitch": pose_res.pitch,
        "roll": pose_res.roll,
        "head_dir": pose_res.direction,
        "smoothed_state": smoothed_state,
        "note": note,
    }


def _record_telemetry_and_alerts(
    db: DatabaseManager,
    telemetry: Dict[str, Any],
    now_mono: float,
    elapsed: float,
    force_log: bool = False,
) -> None:
    """Update session state metrics, log DB records, and evaluate Phase 2 session alerts."""
    st.session_state.blink_count = telemetry["blink_count"]
    st.session_state.blink_rate = telemetry["blink_rate"]
    st.session_state.last_perclos = telemetry["perclos_pct"]
    st.session_state.last_face_status = telemetry["face_status"]
    st.session_state.last_state = telemetry["smoothed_state"]
    st.session_state.last_ear = telemetry["avg_ear"]
    st.session_state.last_ear_left = telemetry["left_ear"]
    st.session_state.last_ear_right = telemetry["right_ear"]
    st.session_state.last_ear_thresh = telemetry["ear_thresh"]
    st.session_state.last_eye_state = telemetry["eye_state"]
    st.session_state.last_gaze = telemetry["gaze_dir"]
    st.session_state.last_gaze_h = telemetry["gaze_h"]
    st.session_state.last_gaze_v = telemetry["gaze_v"]
    st.session_state.last_yaw = telemetry["yaw"]
    st.session_state.last_pitch = telemetry["pitch"]
    st.session_state.last_roll = telemetry["roll"]
    st.session_state.last_head_dir = telemetry["head_dir"]

    if force_log or (now_mono - st.session_state._last_db_log) >= 0.25:
        ts = utc_now_iso()
        rec = {
            "timestamp": ts,
            "face_detected": telemetry["face_detected"],
            "gaze_direction": telemetry["gaze_dir"],
            "eye_state": telemetry["eye_state"],
            "head_yaw": telemetry["yaw"],
            "head_pitch": telemetry["pitch"],
            "head_roll": telemetry["roll"],
            "predicted_state": telemetry["smoothed_state"],
        }
        st.session_state.live_records.append(rec)
        st.session_state.blink_series.append(
            {"elapsed_sec": round(elapsed, 1), "blink_rate_per_min": telemetry["blink_rate"]}
        )
        if st.session_state.active_session_id:
            db.log_attention_record(session_id=st.session_state.active_session_id, **rec)
        st.session_state._last_db_log = now_mono

    evaluator: SessionAlertEvaluator = st.session_state._alert_evaluator
    alerts = evaluator.evaluate(
        state=telemetry["smoothed_state"],
        perclos_pct=telemetry["perclos_pct"],
        timestamp=now_mono,
    )
    for alert in alerts:
        st.session_state.live_alerts.append(
            {"timestamp": utc_now_iso(), "severity": alert.severity, "message": alert.message}
        )
        if st.session_state.active_session_id:
            db.log_session_alert(
                session_id=st.session_state.active_session_id,
                alert_type=alert.alert_type,
                severity=alert.severity,
                message=alert.message,
            )


def _render_live_telemetry_panel(
    elapsed: float,
    telemetry: Dict[str, Any],
    frame_warning: Optional[str] = None,
) -> None:
    """Render top KPIs, alerts, video preview, and right-side telemetry cards."""
    live_metrics = compute_session_metrics(
        st.session_state.live_records, blink_count=telemetry["blink_count"]
    )
    render_top_metric_cards(
        session_duration_sec=elapsed,
        face_status=telemetry["face_status"],
        visual_attention_pct=live_metrics.visual_attention_pct,
        blink_count=telemetry["blink_count"],
        blink_rate_per_min=telemetry["blink_rate"],
        perclos_pct=telemetry["perclos_pct"],
    )

    if st.session_state.live_alerts:
        latest = st.session_state.live_alerts[-1]
        if latest["severity"] == "critical":
            st.error(f"Alert: {latest['message']}")
        else:
            st.warning(f"Alert: {latest['message']}")

    vid_col, info_col = st.columns([1.6, 1.0])
    with vid_col:
        if frame_warning is not None:
            st.warning(frame_warning)
        elif telemetry.get("preview_rgb") is not None:
            st.image(
                telemetry["preview_rgb"],
                channels="RGB",
                width="stretch",
                alt="Live video feed with facial landmark and head orientation overlay",
            )
    with info_col:
        st.markdown("**Estimated Visual Attention State**")
        render_status_pill(telemetry["smoothed_state"])
        st.caption(telemetry["note"])
        st.write("")
        render_metric_card(
            "Eye Aspect Ratio (EAR)",
            f"{telemetry['avg_ear']:.3f}",
            f"Eye: {telemetry['eye_state']} | Thresh: {telemetry['ear_thresh']:.2f} | PERCLOS: {telemetry['perclos_pct']:.1f}%",
        )
        render_metric_card(
            "Approximate Gaze",
            telemetry["gaze_dir"],
            f"Iris ratio (h={telemetry['gaze_h']:.2f}, v={telemetry['gaze_v']:.2f})",
        )
        render_metric_card(
            "Head Pose (Yaw / Pitch / Roll)",
            f"{telemetry['yaw']:.1f}° / {telemetry['pitch']:.1f}° / {telemetry['roll']:.1f}°",
            f"Orientation: {telemetry['head_dir']}",
        )


def _process_live_tick(db: DatabaseManager) -> None:
    """Process one frame/step of live webcam or simulated demo telemetry."""
    if not st.session_state.monitoring:
        _render_stopped_monitoring_view()
        return

    _ensure_live_processors(calibrate=bool(st.session_state.get("auto_calibrate_ear", False)))
    classifier: AttentionClassifier = st.session_state._classifier

    now_mono = time.monotonic()
    elapsed = now_mono - (st.session_state.session_start_mono or now_mono)
    step = st.session_state._live_step

    frame_warning: Optional[str] = None
    telemetry: Dict[str, Any] = {}

    if st.session_state.input_source == "Live Webcam":
        webcam = st.session_state.get("_webcam")
        if webcam is None:
            webcam = WebcamManager(camera_index=CAMERA_INDEX)
            ok, cam_msg = webcam.open()
            if not ok:
                st.session_state.camera_error = cam_msg
                rec = {
                    "timestamp": utc_now_iso(),
                    "face_detected": False,
                    "gaze_direction": "Unknown",
                    "eye_state": "Unknown",
                    "head_yaw": 0.0,
                    "head_pitch": 0.0,
                    "head_roll": 0.0,
                    "predicted_state": STATE_CAMERA_UNAVAILABLE,
                }
                st.session_state.live_records.append(rec)
                if st.session_state.active_session_id:
                    db.log_attention_record(session_id=st.session_state.active_session_id, **rec)
                _finalize_active_session(db)
                st.rerun()
                return
            st.session_state._webcam = webcam

        ok, frame, cam_status = webcam.read_frame(mirror=True)
        if not ok or frame is None:
            attn = classifier.update(
                camera_available=False,
                face_detected=False,
                multiple_faces=False,
                eye_state="Unknown",
                gaze_direction="Unknown",
                head_direction="Unknown",
                head_pose_valid=False,
            )
            st.session_state.last_state = attn.smoothed_state
            st.session_state.last_face_status = cam_status
            if (now_mono - st.session_state._last_db_log) >= 0.25:
                rec = {
                    "timestamp": utc_now_iso(),
                    "face_detected": False,
                    "gaze_direction": "Unknown",
                    "eye_state": "Unknown",
                    "head_yaw": 0.0,
                    "head_pitch": 0.0,
                    "head_roll": 0.0,
                    "predicted_state": attn.smoothed_state,
                }
                st.session_state.live_records.append(rec)
                st.session_state.blink_series.append(
                    {"elapsed_sec": round(elapsed, 1), "blink_rate_per_min": st.session_state.blink_rate}
                )
                if st.session_state.active_session_id:
                    db.log_attention_record(session_id=st.session_state.active_session_id, **rec)
                st.session_state._last_db_log = now_mono
            frame_warning = f"Webcam disconnected/unavailable: {cam_status}"
            telemetry = {
                "preview_rgb": None,
                "face_status": cam_status,
                "smoothed_state": attn.smoothed_state,
                "note": attn.confidence_note,
                "avg_ear": st.session_state.last_ear,
                "ear_thresh": st.session_state.last_ear_thresh,
                "eye_state": "Unknown",
                "blink_count": st.session_state.blink_count,
                "blink_rate": st.session_state.blink_rate,
                "perclos_pct": st.session_state.last_perclos,
                "gaze_dir": "Unknown",
                "gaze_h": 0.5,
                "gaze_v": 0.5,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "head_dir": "Unknown",
            }
        else:
            telemetry = _process_bgr_frame(frame, now_mono)
    else:
        # Simulated Demo Feed
        _release_webcam()
        sim = generate_demo_telemetry(step, st.session_state.demo_scenario)
        if sim["eye_state"] == "Blinking":
            st.session_state.blink_count += 1
        smoothed_state, note = _classify_frame_telemetry(
            face_detected=sim["face_detected"],
            multiple_faces=sim["multiple_faces"],
            eye_state=sim["eye_state"],
            gaze_dir=sim["gaze_direction"],
            head_dir=sim["head_direction"],
            head_pose_valid=sim["head_pose_valid"],
            ear_avg=sim["avg_ear"],
            ear_left=sim["ear_left"],
            ear_right=sim["ear_right"],
            gaze_h=sim["gaze_h_ratio"],
            gaze_v=sim["gaze_v_ratio"],
            yaw=sim["head_yaw"],
            pitch=sim["head_pitch"],
            roll=sim["head_roll"],
            now_mono=now_mono,
        )
        preview_bgr = render_demo_preview_frame(sim)
        telemetry = {
            "preview_rgb": cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB),
            "face_detected": sim["face_detected"],
            "face_status": "Face Detected (Demo)" if sim["face_detected"] else "Face Not Detected",
            "eye_state": sim["eye_state"],
            "avg_ear": sim["avg_ear"],
            "left_ear": sim["ear_left"],
            "right_ear": sim["ear_right"],
            "ear_thresh": 0.21,
            "blink_count": st.session_state.blink_count,
            "blink_rate": round(st.session_state.blink_count / max(elapsed / 60.0, 1 / 60.0), 1),
            "perclos_pct": 18.0 if sim["eye_state"] == "Closed" else 2.5,
            "gaze_dir": sim["gaze_direction"],
            "gaze_h": sim["gaze_h_ratio"],
            "gaze_v": sim["gaze_v_ratio"],
            "yaw": sim["head_yaw"],
            "pitch": sim["head_pitch"],
            "roll": sim["head_roll"],
            "head_dir": sim["head_direction"],
            "smoothed_state": smoothed_state,
            "note": note,
        }

    if frame_warning is None:
        _record_telemetry_and_alerts(db, telemetry, now_mono, elapsed)

    st.session_state._live_step = step + 1
    _render_live_telemetry_panel(elapsed, telemetry, frame_warning=frame_warning)


@st.fragment(run_every=0.15)
def _live_monitoring_fragment(db: DatabaseManager) -> None:
    """Auto-refreshing fragment that captures frames and updates live telemetry."""
    _process_live_tick(db)


def _render_browser_camera_snapshot_flow(db: DatabaseManager) -> None:
    """Browser-native st.camera_input (plus image upload fallback) capture flow."""
    _ensure_live_processors(calibrate=bool(st.session_state.get("auto_calibrate_ear", False)))

    snap_col1, snap_col2 = st.columns([1.4, 1.0])
    with snap_col1:
        cam_file = st.camera_input(
            "Browser Camera Snapshot (click Take Photo to analyze)",
            key="browser_camera_input",
        )
    with snap_col2:
        uploaded_frame = st.file_uploader(
            "Or Upload Image Frame (.jpg / .png) if browser camera is blocked",
            type=["jpg", "jpeg", "png"],
            key="browser_snapshot_upload",
        )

    source_file = cam_file if cam_file is not None else uploaded_frame
    if source_file is not None:
        raw_bytes = source_file.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame_bgr is None:
            st.error("Could not decode the captured/uploaded image frame.")
            return

        if digest != st.session_state.get("_last_snapshot_digest"):
            auto_started = False
            if not st.session_state.monitoring:
                _start_new_session(db, st.session_state.selected_user_id)
                _ensure_live_processors(calibrate=bool(st.session_state.get("auto_calibrate_ear", False)))
                auto_started = True
            now_mono = time.monotonic()
            elapsed = now_mono - (st.session_state.session_start_mono or now_mono)
            telemetry = _process_bgr_frame(frame_bgr, now_mono)
            _record_telemetry_and_alerts(db, telemetry, now_mono, elapsed, force_log=True)
            st.session_state._last_snapshot_digest = digest
            st.session_state._last_snapshot_telemetry = telemetry
            if auto_started:
                st.rerun()
            _render_live_telemetry_panel(elapsed, telemetry)
            return

        if st.session_state.monitoring:
            now_mono = time.monotonic()
            elapsed = now_mono - (st.session_state.session_start_mono or now_mono)
            telemetry = st.session_state.get("_last_snapshot_telemetry") or _process_bgr_frame(
                frame_bgr, now_mono
            )
            _render_live_telemetry_panel(elapsed, telemetry)
            return

        _render_stopped_monitoring_view()
        return

    metrics = compute_session_metrics(
        st.session_state.live_records, blink_count=st.session_state.blink_count
    )
    render_top_metric_cards(
        session_duration_sec=metrics.total_session_sec,
        face_status="Waiting for Snapshot",
        visual_attention_pct=metrics.visual_attention_pct,
        blink_count=st.session_state.blink_count,
        blink_rate_per_min=st.session_state.blink_rate,
        perclos_pct=st.session_state.last_perclos,
    )
    st.info(
        "Browser Camera Snapshot is ready. Click **Take Photo** on the camera widget above "
        "(grant browser camera permission if prompted), or upload a `.jpg`/`.png` frame on the right."
    )


def _run_live_monitoring_section(db: DatabaseManager, dark_mode: bool) -> None:
    del dark_mode  # Theme CSS is injected at page level; keep signature compatible
    st.markdown(
        '<div class="disclaimer-box"><strong>Scope Notice:</strong> Estimates observable visual attention indicators only (face presence, EAR/blinks, approximate gaze, head orientation). Does not claim to measure listening, comprehension, or learning. Raw webcam video is never saved.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    ctrl_cols = st.columns([1.2, 1.2, 1.5, 1.3, 1.5])
    with ctrl_cols[0]:
        if st.button(
            "Start Monitoring",
            type="primary",
            disabled=st.session_state.monitoring,
            width="stretch",
            key="start_monitoring_btn",
        ):
            _start_new_session(db, st.session_state.selected_user_id)
            st.rerun()
    with ctrl_cols[1]:
        if st.button(
            "Stop Monitoring",
            disabled=not st.session_state.monitoring,
            width="stretch",
            key="stop_monitoring_btn",
        ):
            _finalize_active_session(db)
            st.rerun()
    with ctrl_cols[2]:
        source_options = ["Live Webcam", "Browser Camera Snapshot", "Simulated Demo Feed"]
        current_idx = (
            source_options.index(st.session_state.input_source)
            if st.session_state.input_source in source_options
            else 0
        )
        source = st.selectbox(
            "Video Source",
            source_options,
            index=current_idx,
            label_visibility="collapsed",
            key="video_source_select",
        )
        if source != st.session_state.input_source:
            st.session_state.input_source = source
            if source != "Live Webcam":
                st.session_state.camera_error = None
                _release_webcam()
    with ctrl_cols[3]:
        calibrate_clicked = st.checkbox(
            "Auto-Calibrate EAR (30 frames)",
            value=False,
            key="auto_calibrate_ear",
        )
        if st.session_state.monitoring:
            _ensure_live_processors(calibrate=calibrate_clicked)
    with ctrl_cols[4]:
        if st.session_state.input_source == "Simulated Demo Feed":
            st.session_state.demo_scenario = st.selectbox(
                "Demo Scenario",
                ["Auto Cycle", "Screen-Oriented", "Looking Away", "Eyes Closed", "Face Not Detected"],
                label_visibility="collapsed",
                key="demo_scenario_select",
            )
        elif st.button("Calibrate Gaze Center", width="stretch", key="calibrate_gaze_btn"):
            if st.session_state.get("_gaze_tracker") is not None:
                st.session_state._gaze_tracker.calibrate_center(
                    st.session_state.last_gaze_h, st.session_state.last_gaze_v
                )
                st.toast("Gaze center calibrated to current neutral position.")

    p1, p2, p3, p4 = st.columns([1.0, 1.0, 1.3, 1.5], vertical_alignment="bottom")
    with p1:
        st.session_state.enable_clahe = st.toggle(
            "Low-Light CLAHE",
            value=st.session_state.enable_clahe,
            key="enable_clahe_toggle",
        )
    with p2:
        st.session_state.enable_kalman = st.toggle(
            "Kalman Pose Filter",
            value=st.session_state.enable_kalman,
            key="enable_kalman_toggle",
        )
    with p3:
        st.session_state.note_taking_grace_sec = st.slider(
            "Note-Taking Grace (s)",
            min_value=0.0,
            max_value=8.0,
            value=float(st.session_state.note_taking_grace_sec),
            step=0.5,
            key="note_grace_slider",
        )
    with p4:
        model_opts = [
            "Auto (Best Trained)",
            "Rule-Based Prototype",
            "Random Forest",
            "Neural Network (MLP)",
        ]
        st.session_state.model_choice = st.selectbox(
            "Classifier Model",
            model_opts,
            index=model_opts.index(st.session_state.model_choice)
            if st.session_state.model_choice in model_opts
            else 0,
            key="model_choice_select",
        )

    if st.session_state.input_source == "Browser Camera Snapshot":
        _render_browser_camera_snapshot_flow(db)
    elif st.session_state.monitoring:
        _live_monitoring_fragment(db)
    else:
        _render_stopped_monitoring_view()


def _render_classroom_overview(db: DatabaseManager, dark_mode: bool) -> None:
    st.subheader("Classroom Overview (Multi-Student Instructor View)")
    if st.session_state.access_role != "Instructor" or not st.session_state.instructor_unlocked:
        st.warning(
            "Instructor Role-Based Access Control (RBAC) is locked. "
            "Switch **Access Role** to **Instructor** in the sidebar and enter the Instructor PIN (default `2026`) to unlock class-wide analytics and batch reports."
        )
        return

    classrooms = db.list_classrooms()
    class_codes = [c["code"] for c in classrooms]
    selected_code = st.selectbox(
        "Filter by Classroom Cohort",
        ["All Classrooms"] + class_codes,
        key="classroom_filter_select",
    )
    code_filter = None if selected_code == "All Classrooms" else selected_code
    sessions_with_records = db.get_classroom_sessions_with_records(classroom_code=code_filter)
    summary = compute_classroom_summary(sessions_with_records)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Unique Students", str(summary["unique_students"]), f"Cohort: {selected_code}")
    with k2:
        render_metric_card("Recorded Sessions", str(summary["total_sessions"]), f"{summary['total_valid_sec']:.1f}s valid time")
    with k3:
        render_metric_card(
            "Class Avg Visual Attention",
            f"{summary['avg_visual_attention_pct']:.1f}%",
            "Excludes camera-unavailable intervals",
        )
    with k4:
        render_metric_card(
            "Class Avg Face Detection",
            f"{summary['avg_face_detection_pct']:.1f}%",
            f"Camera outage: {summary['total_camera_unavailable_sec']:.1f}s",
        )

    student_df: pd.DataFrame = summary["student_df"]
    heatmap_df: pd.DataFrame = summary["heatmap_df"]
    theme_suffix = "dark" if dark_mode else "light"

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_classroom_comparison(student_df, dark_mode=dark_mode),
            width="stretch",
            key=f"classroom_comp_chart_{theme_suffix}",
            alt="Multi-student visual attention percentage comparison bar chart",
        )
    with c2:
        st.plotly_chart(
            plot_classroom_heatmap(heatmap_df, dark_mode=dark_mode),
            width="stretch",
            key=f"classroom_heatmap_{theme_suffix}",
            alt="Student by session visual attention heatmap",
        )

    if not student_df.empty:
        st.markdown("### Per-Student Aggregated Metrics")
        st.dataframe(
            student_df,
            width="stretch",
            hide_index=True,
            alt="Per-student aggregated visual attention metrics table",
        )

        b1, b2 = st.columns(2)
        export_label = code_filter or "ALL"
        with b1:
            if st.button("Generate Batch Classroom CSV", width="stretch", key="batch_class_csv_btn"):
                csv_path = export_classroom_csv(export_label, student_df)
                st.download_button(
                    "Download Batch Classroom CSV",
                    data=csv_path.read_bytes(),
                    file_name=csv_path.name,
                    mime="text/csv",
                    width="stretch",
                )
        with b2:
            if st.button("Generate Batch Classroom PDF", width="stretch", key="batch_class_pdf_btn"):
                pdf_path = export_classroom_pdf(export_label, summary)
                st.download_button(
                    "Download Batch Classroom PDF",
                    data=pdf_path.read_bytes(),
                    file_name=pdf_path.name,
                    mime="application/pdf",
                    width="stretch",
                )
    else:
        st.info("No student sessions with telemetry recorded for this classroom yet.")

    alerts = db.list_session_alerts()
    if alerts:
        st.markdown("### Recent Session Alerts")
        st.dataframe(
            pd.DataFrame(alerts[:25]),
            width="stretch",
            hide_index=True,
            alt="Recent session attention and drowsiness alerts log",
        )


def _render_session_history(db: DatabaseManager, dark_mode: bool) -> None:
    st.subheader("Session History (SQLite)")
    sessions = db.list_sessions()
    if not sessions:
        st.info("No monitoring sessions recorded yet. Start a session in Live Monitoring.")
        return

    df_sess = pd.DataFrame(sessions)
    st.dataframe(
        df_sess,
        width="stretch",
        hide_index=True,
        alt="Recorded monitoring sessions summary table",
    )

    session_ids = [s["id"] for s in sessions]
    selected_id = st.selectbox("Inspect Session ID", session_ids, key="history_session_select")
    if st.session_state.last_history_session_id != selected_id:
        st.session_state.last_history_session_id = selected_id
        st.session_state.last_history_pdf = None
        st.session_state.last_history_csv = None

    records = db.get_session_records(selected_id)
    session_info = db.get_session(selected_id)

    if not records:
        st.warning("This session has no telemetry records.")
        return

    blink_count, blink_series = derive_blink_stats_from_records(records)
    metrics = compute_session_metrics(records, blink_count=blink_count)
    render_top_metric_cards(
        session_duration_sec=metrics.total_session_sec,
        face_status=f"{metrics.face_detection_pct:.0f}% Detected",
        visual_attention_pct=metrics.visual_attention_pct,
        blink_count=metrics.blink_count,
        blink_rate_per_min=metrics.blink_rate_per_min,
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Generate PDF for Selected Session", width="stretch", key="history_pdf_btn"):
            pdf_path = export_session_pdf(
                session_info,
                records,
                blink_count=blink_count,
                db=db,
                blink_series=blink_series,
            )
            st.session_state.last_history_pdf = str(pdf_path)
            st.success(f"Generated `{pdf_path.name}`")
        if st.session_state.last_history_pdf and Path(st.session_state.last_history_pdf).exists():
            hist_pdf = Path(st.session_state.last_history_pdf)
            st.download_button(
                "Download Session PDF",
                data=hist_pdf.read_bytes(),
                file_name=hist_pdf.name,
                mime="application/pdf",
                width="stretch",
                key="download_history_pdf_btn",
            )
    with c2:
        if st.button("Generate CSV for Selected Session", width="stretch", key="history_csv_btn"):
            csv_path = export_session_csv(selected_id, records, db=db)
            st.session_state.last_history_csv = str(csv_path)
            st.success(f"Generated `{csv_path.name}`")
        if st.session_state.last_history_csv and Path(st.session_state.last_history_csv).exists():
            hist_csv = Path(st.session_state.last_history_csv)
            st.download_button(
                "Download Session CSV",
                data=hist_csv.read_bytes(),
                file_name=hist_csv.name,
                mime="text/csv",
                width="stretch",
                key="download_history_csv_btn",
            )

    _render_graphs_grid(records, blink_series, blink_count, dark_mode=dark_mode)


def _render_model_information(dark_mode: bool) -> None:
    st.subheader("Model Information & Phase 2 Benchmarking")
    status = load_model_status()
    benchmark = load_benchmark_results()

    c1, c2 = st.columns(2)
    with c1:
        render_metric_card("Active Classifier", status.mode, status.notes)
    with c2:
        render_metric_card(
            "Landmark & Pose Backbone",
            "MediaPipe FaceLandmarker + Kalman solvePnP",
            "478 3D/2D landmarks + low-light CLAHE",
        )

    if status.trained:
        st.success(
            f"Phase 2 Trained Models Ready (Dataset: {status.dataset_name} | Best F1: {status.best_model or 'Random Forest'})"
        )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("RF Accuracy", f"{(status.accuracy or 0.0):.3f}")
        with m2:
            render_metric_card("RF Precision", f"{(status.precision or 0.0):.3f}")
        with m3:
            render_metric_card("RF Recall", f"{(status.recall or 0.0):.3f}")
        with m4:
            render_metric_card("RF F1-Score", f"{(status.f1_score or 0.0):.3f}")

        if benchmark and benchmark.get("models"):
            bench_rows = [
                {
                    "Model": m["model_name"],
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1_score"],
                    "Latency (ms/sample)": m["latency_ms_per_sample"],
                }
                for m in benchmark["models"]
            ]
            st.dataframe(
                pd.DataFrame(bench_rows),
                width="stretch",
                hide_index=True,
                alt="Phase 2 model benchmark metrics table comparing baseline, Random Forest, and MLP",
            )
            theme_suffix = "dark" if dark_mode else "light"
            b1, b2 = st.columns(2)
            with b1:
                st.plotly_chart(
                    plot_model_benchmark_comparison(benchmark["models"], dark_mode=dark_mode),
                    width="stretch",
                    key=f"bench_bar_chart_{theme_suffix}",
                    alt="Benchmark comparison across Rule-Based, Random Forest, and Neural Network MLP",
                )
            with b2:
                st.plotly_chart(
                    plot_roc_curves(benchmark["models"], dark_mode=dark_mode),
                    width="stretch",
                    key=f"bench_roc_chart_{theme_suffix}",
                    alt="Macro-average ROC curve comparison for trained classifiers",
                )

        cm_img = MODELS_DIR / "confusion_matrix.png"
        if cm_img.exists():
            st.image(
                str(cm_img),
                caption="Evaluated Test-Set Confusion Matrices (Random Forest & Neural Network MLP)",
                alt="Evaluated Random Forest and Neural Network MLP confusion matrices on the test set",
            )
    else:
        st.info(
            "Currently running the **Rule-Based Visual Attention Prototype** (EAR + Iris Ratio Gaze + Kalman solvePnP Head Pose + Temporal Smoothing). "
            "No labelled attention dataset has been trained yet, so no accuracy claim is fabricated."
        )

    st.markdown("### Mathematical & Algorithmic Basis")
    st.latex(r"\text{EAR} = \frac{\|P_2 - P_6\| + \|P_3 - P_5\|}{2 \times \|P_1 - P_4\|}")
    st.markdown(
        """
        - **Blink vs Closure & PERCLOS:** Short drops below the calibrated EAR threshold (0.05s–0.45s) count as normal blinks; prolonged closures (>0.80s) trigger `Eyes Closed`. Rolling 60s PERCLOS tracks drowsiness percentage.
        - **Kalman Head Pose (`solvePnP`):** Maps 6 facial landmarks to a canonical 3D face model and applies a 1D Kalman filter to smooth Yaw, Pitch, and Roll.
        - **Note-Taking Grace Window:** Brief downward glances within the configured grace window do not immediately penalize visual attention.
        """
    )

    st.markdown("### Dataset Collection & Training (No Fabricated Metrics)")
    csv_candidate = DATASETS_DIR / "processed" / "attention_features.csv"

    with st.expander("Collect / Upload Real Labelled Samples", expanded=True):
        label_choice = st.selectbox(
            "Label for Current Telemetry Snapshot",
            ["Screen-Oriented", "Looking Away", "Eyes Closed"],
            key="sample_label_select",
        )
        c_a, c_b = st.columns(2)
        with c_a:
            if st.button("Capture Current Telemetry Sample", width="stretch", key="capture_sample_btn"):
                st.session_state.collected_samples.append(
                    {
                        "ear_avg": st.session_state.last_ear,
                        "ear_left": st.session_state.last_ear_left,
                        "ear_right": st.session_state.last_ear_right,
                        "gaze_h_ratio": st.session_state.last_gaze_h,
                        "gaze_v_ratio": st.session_state.last_gaze_v,
                        "head_yaw": st.session_state.last_yaw,
                        "head_pitch": st.session_state.last_pitch,
                        "head_roll": st.session_state.last_roll,
                        "label": label_choice,
                    }
                )
                st.success(f"Captured sample #{len(st.session_state.collected_samples)} ({label_choice})")
        with c_b:
            if st.button(
                f"Save {len(st.session_state.collected_samples)} Samples to CSV",
                width="stretch",
                disabled=len(st.session_state.collected_samples) == 0,
                key="save_samples_csv_btn",
            ):
                append_labelled_samples_csv(st.session_state.collected_samples, csv_candidate)
                st.session_state.collected_samples = []
                st.success(f"Saved labelled samples to `{csv_candidate}`")

        uploaded_csv = st.file_uploader(
            "Or Upload Labelled Feature CSV",
            type=["csv"],
            key="upload_dataset_csv",
        )
        if uploaded_csv is not None:
            csv_candidate.parent.mkdir(parents=True, exist_ok=True)
            csv_candidate.write_bytes(uploaded_csv.getvalue())
            st.success(f"Uploaded dataset saved to `{csv_candidate}`")

    if csv_candidate.exists():
        if st.button(
            "Train & Benchmark Random Forest + Neural Network (MLP)",
            type="primary",
            key="train_phase2_models_btn",
        ):
            res = train_from_csv(csv_candidate)
            st.success(
                f"Training & benchmarking complete! Best F1: {res['best_model']} | RF Acc: {res['accuracy']:.3f} | MLP Acc: {res['mlp_accuracy']:.3f}"
            )
            st.rerun()
    else:
        st.caption(
            f"Optional dataset path not found: `{csv_candidate}`. Upload or collect >= 20 labelled rows (see `datasets/README.md`)."
        )


def _render_about_project() -> None:
    st.subheader("About Project")
    st.markdown(
        """
        ### AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning
        **Project Track:** MCA Final Semester Major Project (Phase 2 Complete)

        #### Important Scientific & Ethical Scope
        - This system estimates **observable visual attention indicators only** (face presence, eye openness/blinking/PERCLOS, approximate iris gaze direction, and 3D head orientation).
        - It **does not** claim to determine whether a student is cognitively listening, understanding, or learning.
        - Missing camera frames (`Camera Unavailable`) are tracked separately and excluded from the visual attention denominator.
        - **Privacy-by-Design:** Raw webcam video is never recorded or stored; only timestamped numeric metrics are saved in SQLite.

        #### Phase 2 Architecture Modules
        - `detection/`: MediaPipe FaceLandmarker + low-light CLAHE, calibrated EAR & PERCLOS, calibrated iris gaze, Kalman-smoothed `solvePnP` head pose.
        - `analytics/`: Note-taking grace window, configurable session alert evaluator, classroom multi-student aggregation, Plotly heatmaps & ROC curves.
        - `models/`: Multi-model training & benchmarking (`Rule-Based Baseline` vs `Random Forest` vs `Neural Network MLP`) with real stratified evaluation.
        - `database/` & `reports/`: SQLite classrooms/alerts persistence + individual and batch classroom CSV/PDF exports.
        """
    )


def main() -> None:
    _init_state()
    db = get_db()

    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to",
            [
                "Dashboard",
                "Live Monitoring",
                "Classroom Overview",
                "Analytics",
                "Session History",
                "Model Information",
                "About Project",
            ],
            key="nav_page",
        )
        st.divider()
        st.session_state.dark_mode = st.toggle(
            "Dark Mode",
            value=st.session_state.dark_mode,
            key="dark_mode_toggle",
        )

        # Phase 2 Role-Based Access Control (RBAC)
        role = st.segmented_control(
            "Access Role",
            ["Student", "Instructor"],
            default=st.session_state.access_role,
            key="access_role_control",
        )
        if role:
            st.session_state.access_role = role

        if st.session_state.access_role == "Instructor":
            if not st.session_state.instructor_unlocked:
                pin_input = st.text_input(
                    "Instructor PIN",
                    type="password",
                    placeholder="Default: 2026",
                    key="instructor_pin_input",
                )
                if st.button("Unlock Instructor View", width="stretch", key="unlock_instructor_btn"):
                    if pin_input == DEFAULT_INSTRUCTOR_PIN:
                        st.session_state.instructor_unlocked = True
                        st.success("Instructor access unlocked")
                        st.rerun()
                    else:
                        st.error("Invalid Instructor PIN")
            else:
                st.caption("Instructor RBAC: Unlocked")
                if st.button("Lock Instructor View", width="stretch", key="lock_instructor_btn"):
                    st.session_state.instructor_unlocked = False
                    st.rerun()

        classrooms = db.list_classrooms()
        class_options = {f"{c['code']} - {c['name']}": c["code"] for c in classrooms}
        if class_options:
            selected_class_label = st.selectbox(
                "Classroom Cohort",
                list(class_options.keys()),
                key="classroom_select",
            )
            st.session_state.selected_classroom_code = class_options[selected_class_label]

        if st.session_state.access_role == "Instructor" and st.session_state.instructor_unlocked:
            with st.expander("Add Classroom"):
                new_cname = st.text_input("Classroom Name", key="new_class_name")
                new_ccode = st.text_input("Classroom Code", key="new_class_code")
                if st.button("Save Classroom", key="save_class_btn") and new_cname and new_ccode:
                    db.get_or_create_classroom(new_cname, new_ccode)
                    st.success("Classroom saved")
                    st.rerun()

        users = db.list_users()
        user_options = {f"{u['name']} ({u['email']})": u["id"] for u in users}
        selected_label = st.selectbox("Student Profile", list(user_options.keys()), key="student_profile_select")
        st.session_state.selected_user_id = user_options[selected_label]

        with st.expander("Add Student"):
            new_name = st.text_input("Name", key="new_student_name")
            new_email = st.text_input("Email", key="new_student_email")
            if st.button("Save Student", key="save_student_btn") and new_name and new_email:
                uid = db.get_or_create_user(new_name, new_email, "student")
                st.session_state.selected_user_id = uid
                st.success("Student saved")
                st.rerun()

    dark_mode = st.session_state.dark_mode
    inject_theme_css(dark_mode=dark_mode)

    if page not in ("Dashboard", "Live Monitoring"):
        _release_webcam()

    st.title("AI Student Attention Monitoring System")
    st.caption(
        "Phase 2 Major System · Low-Light CLAHE · Kalman 3D Pose · PERCLOS · Note-Taking Grace · Multi-Model ML · Classroom RBAC"
    )

    if page == "Dashboard":
        _run_live_monitoring_section(db, dark_mode=dark_mode)
        st.divider()
        st.subheader("Real-Time Session Graphs")
        if st.session_state.monitoring and st.session_state.input_source != "Browser Camera Snapshot":
            _live_graphs_fragment(dark_mode=dark_mode)
        else:
            _render_graphs_grid(
                st.session_state.live_records,
                st.session_state.blink_series,
                st.session_state.blink_count,
                dark_mode=dark_mode,
            )
        st.divider()
        _render_export_controls(db)

    elif page == "Live Monitoring":
        _run_live_monitoring_section(db, dark_mode=dark_mode)

    elif page == "Classroom Overview":
        _render_classroom_overview(db, dark_mode=dark_mode)

    elif page == "Analytics":
        st.subheader("Session Analytics")
        records = st.session_state.live_records
        blink_series = st.session_state.blink_series
        blink_count = st.session_state.blink_count
        if not records:
            sessions = db.list_sessions()
            if sessions:
                records = db.get_session_records(sessions[0]["id"])
                blink_count, blink_series = derive_blink_stats_from_records(records)
        elif not blink_series:
            derived_blinks, blink_series = derive_blink_stats_from_records(records)
            if blink_count == 0:
                blink_count = derived_blinks
        if not records:
            st.info("No telemetry records available yet. Run a Live Monitoring or Demo session first.")
        else:
            _render_graphs_grid(
                records,
                blink_series,
                blink_count,
                dark_mode=dark_mode,
            )
            st.divider()
            _render_export_controls(db)

    elif page == "Session History":
        _render_session_history(db, dark_mode=dark_mode)

    elif page == "Model Information":
        _render_model_information(dark_mode=dark_mode)

    elif page == "About Project":
        _render_about_project()


if __name__ == "__main__":
    main()
