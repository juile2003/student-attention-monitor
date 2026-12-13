"""Streamlit Dashboard for the AI Student Attention Monitoring System."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List

# Avoid non-writable ~/.matplotlib warnings in restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import pandas as pd
import streamlit as st

from analytics.attention import AttentionClassifier
from analytics.graph import (
    plot_attention_vs_time,
    plot_blink_frequency,
    plot_head_position_distribution,
    plot_looking_away_breakdown,
    plot_session_timeline,
)
from analytics.metrics import (
    compute_session_metrics,
    derive_blink_series_from_records,
    records_to_dataframe,
)
from config.settings import (
    CAMERA_INDEX,
    DATASETS_DIR,
    MODELS_DIR,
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
from models.model import load_model_status
from models.train import train_from_csv
from reports.report_generator import export_session_csv, export_session_pdf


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
        "active_session_id": None,
        "last_session_id": None,
        "session_start_mono": None,
        "live_records": [],
        "blink_series": [],
        "blink_count": 0,
        "blink_rate": 0.0,
        "last_face_status": "Stopped",
        "last_state": "Uncertain",
        "last_ear": 0.0,
        "last_ear_thresh": 0.21,
        "last_eye_state": "Unknown",
        "last_gaze": "Unknown",
        "last_yaw": 0.0,
        "last_pitch": 0.0,
        "last_roll": 0.0,
        "last_head_dir": "Unknown",
        "camera_error": None,
        "input_source": "Live Webcam",
        "demo_scenario": "Auto Cycle",
        "last_exported_pdf": None,
        "last_exported_csv": None,
        "history_exported_pdf": {},
        "history_exported_csv": {},
        "selected_user_id": 1,
        "_last_db_log": 0.0,
        "_live_step": 0,
        "_webcam": None,
        "_eye_detector": None,
        "_gaze_tracker": None,
        "_head_pose_estimator": None,
        "_classifier": None,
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
    """Ensure CV/analytics processors exist in session state for the active session."""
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
    if st.session_state.get("_head_pose_estimator") is None:
        st.session_state._head_pose_estimator = HeadPoseEstimator()
    if st.session_state.get("_classifier") is None:
        st.session_state._classifier = AttentionClassifier()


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
        st.session_state.last_session_id = sid
    st.session_state.monitoring = False
    st.session_state.active_session_id = None


def _start_new_session(db: DatabaseManager, user_id: int) -> None:
    _release_webcam()
    sid = db.create_session(user_id=user_id)
    st.session_state.active_session_id = sid
    st.session_state.last_session_id = sid
    st.session_state.session_start_mono = time.monotonic()
    st.session_state.live_records = []
    st.session_state.blink_series = []
    st.session_state.blink_count = 0
    st.session_state.blink_rate = 0.0
    st.session_state.camera_error = None
    st.session_state.last_exported_pdf = None
    st.session_state.last_exported_csv = None
    st.session_state._last_db_log = 0.0
    st.session_state._live_step = 0
    st.session_state._eye_detector = None
    st.session_state._gaze_tracker = None
    st.session_state._head_pose_estimator = None
    st.session_state._classifier = None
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


def _resolve_session_blink_data(
    records: List[Dict[str, Any]],
    prefer_live: bool = False,
) -> tuple[List[Dict[str, Any]], int]:
    """Return blink_series list and blink_count for live or stored session records."""
    if prefer_live and st.session_state.blink_series:
        return st.session_state.blink_series, int(st.session_state.blink_count)
    blink_df, inferred_count = derive_blink_series_from_records(records)
    return blink_df.to_dict("records"), inferred_count


def _render_export_controls(
    db: DatabaseManager,
    selected_sid: int | None = None,
    selected_records: List[Dict[str, Any]] | None = None,
    prefer_live: bool = True,
    key_prefix: str = "export",
) -> None:
    if selected_records is not None:
        sid = selected_sid
        records = selected_records
        using_live = prefer_live
    elif st.session_state.live_records:
        sid = st.session_state.active_session_id or st.session_state.last_session_id
        records = st.session_state.live_records
        using_live = True
    else:
        sid = None
        records = []
        using_live = False
        all_sessions = db.list_sessions()
        if all_sessions:
            sid = all_sessions[0]["id"]
            records = db.get_session_records(sid)

    blink_series, blink_count = _resolve_session_blink_data(records, prefer_live=using_live)

    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Export CSV Report",
            width="stretch",
            disabled=not bool(records),
            key=f"{key_prefix}_csv_btn",
        ):
            path = export_session_csv(sid or 0, records, db=db if sid else None)
            st.session_state.last_exported_csv = str(path)
            st.success(f"CSV exported: `{path.name}`")
    with c2:
        if st.button(
            "Export PDF Report",
            width="stretch",
            disabled=not bool(records),
            key=f"{key_prefix}_pdf_btn",
        ):
            session_info = (db.get_session(sid) if sid else None) or {
                "id": 0,
                "user_name": "Demo Student",
                "user_email": "student@bca-project.local",
                "start_time": utc_now_iso(),
            }
            path = export_session_pdf(
                session_info=session_info,
                records=records,
                blink_count=blink_count,
                blink_series=blink_series,
                db=db if sid else None,
            )
            st.session_state.last_exported_pdf = str(path)
            st.success(f"PDF exported: `{path.name}` (includes full 5-graph report)")

    if st.session_state.last_exported_pdf and Path(st.session_state.last_exported_pdf).exists():
        pdf_bytes = Path(st.session_state.last_exported_pdf).read_bytes()
        st.download_button(
            "Download Latest PDF Report",
            data=pdf_bytes,
            file_name=Path(st.session_state.last_exported_pdf).name,
            mime="application/pdf",
            width="stretch",
            key=f"{key_prefix}_download_pdf_btn",
        )
    if st.session_state.last_exported_csv and Path(st.session_state.last_exported_csv).exists():
        csv_bytes = Path(st.session_state.last_exported_csv).read_bytes()
        st.download_button(
            "Download Latest CSV Report",
            data=csv_bytes,
            file_name=Path(st.session_state.last_exported_csv).name,
            mime="text/csv",
            width="stretch",
            key=f"{key_prefix}_download_csv_btn",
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
    )
    vid_col, info_col = st.columns([1.6, 1.0])
    with vid_col:
        if st.session_state.camera_error:
            st.error(f"Camera Error: {st.session_state.camera_error}")
            st.warning(
                "Tip: On macOS, grant Camera permission to Terminal / VS Code in System Settings -> Privacy & Security -> Camera, "
                "or switch Video Source to **Simulated Demo Feed**."
            )
        else:
            st.info(
                "Monitoring is stopped. Click **Start Monitoring** to begin live webcam analysis "
                "(or switch to **Simulated Demo Feed** if testing without camera permissions)."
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


def _process_live_tick(db: DatabaseManager) -> None:
    """Process one frame/step of live webcam or simulated demo telemetry."""
    if not st.session_state.monitoring:
        _render_stopped_monitoring_view()
        return

    _ensure_live_processors(calibrate=bool(st.session_state.get("auto_calibrate_ear", False)))
    face_detector = get_face_detector()
    eye_detector: EyeDetector = st.session_state._eye_detector
    gaze_tracker: GazeTracker = st.session_state._gaze_tracker
    head_pose_estimator: HeadPoseEstimator = st.session_state._head_pose_estimator
    classifier: AttentionClassifier = st.session_state._classifier

    now_mono = time.monotonic()
    elapsed = now_mono - (st.session_state.session_start_mono or now_mono)
    step = st.session_state._live_step

    preview_rgb = None
    frame_warning = None

    if st.session_state.input_source == "Live Webcam":
        webcam = st.session_state.get("_webcam")
        if webcam is None:
            webcam = WebcamManager(camera_index=CAMERA_INDEX)
            ok, cam_msg = webcam.open()
            if not ok:
                st.session_state.camera_error = cam_msg
                ts = utc_now_iso()
                rec = {
                    "timestamp": ts,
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
            face_status = cam_status
            smoothed_state = attn.smoothed_state
            note = attn.confidence_note
            avg_ear = st.session_state.last_ear
            ear_thresh = st.session_state.last_ear_thresh
            eye_state = "Unknown"
            blink_count = st.session_state.blink_count
            blink_rate = st.session_state.blink_rate
            gaze_dir = "Unknown"
            yaw, pitch, roll = 0.0, 0.0, 0.0
            head_dir = "Unknown"
        else:
            face_res = face_detector.detect(frame)
            eye_res = eye_detector.update(face_res.landmarks_px, timestamp=now_mono)
            gaze_res = gaze_tracker.estimate(
                face_res.landmarks_px, eyes_closed=eye_res.is_closed
            )
            pose_res = head_pose_estimator.estimate(
                face_res.landmarks_px, frame.shape[:2]
            )
            attn = classifier.update(
                camera_available=True,
                face_detected=face_res.face_detected,
                multiple_faces=face_res.multiple_faces,
                eye_state=eye_res.eye_state,
                gaze_direction=gaze_res.direction,
                head_direction=pose_res.direction,
                head_pose_valid=pose_res.valid,
            )

            annotated = FaceDetector.draw_landmarks(frame, face_res)
            annotated = HeadPoseEstimator.draw_axes(
                annotated, face_res.landmarks_px, pose_res
            )
            cv2.putText(
                annotated,
                f"State: {attn.smoothed_state}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (16, 185, 129),
                2,
            )
            preview_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            face_detected = face_res.face_detected
            face_status = face_res.status_text
            eye_state = eye_res.eye_state
            avg_ear = eye_res.avg_ear
            ear_thresh = eye_res.ear_threshold
            blink_count = eye_res.blink_count
            blink_rate = eye_res.blink_rate_per_min
            gaze_dir = gaze_res.direction
            yaw, pitch, roll = pose_res.yaw, pose_res.pitch, pose_res.roll
            head_dir = pose_res.direction
            smoothed_state = attn.smoothed_state
            note = attn.confidence_note
    else:
        # Simulated Demo Feed (only when explicitly chosen)
        _release_webcam()
        sim = generate_demo_telemetry(step, st.session_state.demo_scenario)
        if sim["eye_state"] == "Blinking":
            st.session_state.blink_count += 1
        attn = classifier.update(
            camera_available=True,
            face_detected=sim["face_detected"],
            multiple_faces=sim["multiple_faces"],
            eye_state=sim["eye_state"],
            gaze_direction=sim["gaze_direction"],
            head_direction=sim["head_direction"],
            head_pose_valid=sim["head_pose_valid"],
        )
        preview_bgr = render_demo_preview_frame(sim)
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
        face_detected = sim["face_detected"]
        face_status = "Face Detected (Demo)" if face_detected else "Face Not Detected"
        eye_state = sim["eye_state"]
        avg_ear = sim["avg_ear"]
        ear_thresh = 0.21
        blink_count = st.session_state.blink_count
        blink_rate = round(blink_count / max(elapsed / 60.0, 1 / 60.0), 1)
        gaze_dir = sim["gaze_direction"]
        yaw, pitch, roll = sim["head_yaw"], sim["head_pitch"], sim["head_roll"]
        head_dir = sim["head_direction"]
        smoothed_state = attn.smoothed_state
        note = attn.confidence_note

    if frame_warning is None:
        st.session_state.blink_count = blink_count
        st.session_state.blink_rate = blink_rate
        st.session_state.last_face_status = face_status
        st.session_state.last_state = smoothed_state
        st.session_state.last_ear = avg_ear
        st.session_state.last_ear_thresh = ear_thresh
        st.session_state.last_eye_state = eye_state
        st.session_state.last_gaze = gaze_dir
        st.session_state.last_yaw = yaw
        st.session_state.last_pitch = pitch
        st.session_state.last_roll = roll
        st.session_state.last_head_dir = head_dir

        if (now_mono - st.session_state._last_db_log) >= 0.25:
            ts = utc_now_iso()
            rec = {
                "timestamp": ts,
                "face_detected": face_detected,
                "gaze_direction": gaze_dir,
                "eye_state": eye_state,
                "head_yaw": yaw,
                "head_pitch": pitch,
                "head_roll": roll,
                "predicted_state": smoothed_state,
            }
            st.session_state.live_records.append(rec)
            st.session_state.blink_series.append(
                {"elapsed_sec": round(elapsed, 1), "blink_rate_per_min": blink_rate}
            )
            if st.session_state.active_session_id:
                db.log_attention_record(session_id=st.session_state.active_session_id, **rec)
            st.session_state._last_db_log = now_mono

    st.session_state._live_step = step + 1

    live_metrics = compute_session_metrics(
        st.session_state.live_records, blink_count=blink_count
    )
    render_top_metric_cards(
        session_duration_sec=elapsed,
        face_status=face_status,
        visual_attention_pct=live_metrics.visual_attention_pct,
        blink_count=blink_count,
        blink_rate_per_min=blink_rate,
    )

    vid_col, info_col = st.columns([1.6, 1.0])
    with vid_col:
        if frame_warning is not None:
            st.warning(frame_warning)
        elif preview_rgb is not None:
            st.image(
                preview_rgb,
                channels="RGB",
                width="stretch",
                alt="Live video feed with facial landmark and head orientation overlay",
            )
    with info_col:
        st.markdown("**Estimated Visual Attention State**")
        render_status_pill(smoothed_state)
        st.caption(note)
        st.write("")
        render_metric_card(
            "Eye Aspect Ratio (EAR)",
            f"{avg_ear:.3f}",
            f"Eye: {eye_state} | Threshold: {ear_thresh:.2f}",
        )
        render_metric_card(
            "Approximate Gaze",
            gaze_dir,
            "Iris ratio within eye contour",
        )
        render_metric_card(
            "Head Pose (Yaw / Pitch / Roll)",
            f"{yaw:.1f}° / {pitch:.1f}° / {roll:.1f}°",
            f"Orientation: {head_dir}",
        )


@st.fragment(run_every=0.15)
def _live_monitoring_fragment(db: DatabaseManager) -> None:
    """Auto-refreshing fragment that captures frames and updates live telemetry."""
    _process_live_tick(db)


def _run_live_monitoring_section(db: DatabaseManager, dark_mode: bool) -> None:
    del dark_mode  # Theme CSS is injected at page level; keep signature compatible
    st.markdown(
        '<div class="disclaimer-box"><strong>Scope Notice:</strong> Estimates observable visual attention indicators only (face presence, EAR/blinks, approximate gaze, head orientation). Does not claim to measure listening, comprehension, or learning. Raw webcam video is never saved.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    ctrl_cols = st.columns([1.2, 1.2, 1.3, 1.3, 1.5])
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
        source = st.selectbox(
            "Video Source",
            ["Live Webcam", "Simulated Demo Feed"],
            index=0 if st.session_state.input_source == "Live Webcam" else 1,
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

    if st.session_state.monitoring:
        _live_monitoring_fragment(db)
    else:
        _render_stopped_monitoring_view()


def _render_sessions_table(df_sess: pd.DataFrame) -> None:
    """Render the sessions summary table, falling back to Markdown if pyarrow fails."""
    try:
        import pyarrow as _pa  # noqa: F401
    except Exception:
        cols = list(df_sess.columns)
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows = [
            "| " + " | ".join(str(row[c]).replace("|", "\\|") for c in cols) + " |"
            for _, row in df_sess.iterrows()
        ]
        st.markdown("\n".join([header, sep, *rows]))
        return

    st.dataframe(
        df_sess,
        width="stretch",
        hide_index=True,
        alt="Recorded monitoring sessions summary table",
    )


def _render_session_history(db: DatabaseManager, dark_mode: bool) -> None:
    st.subheader("Session History (SQLite)")
    sessions = db.list_sessions()
    if not sessions:
        st.info("No monitoring sessions recorded yet. Start a session in Live Monitoring.")
        return

    df_sess = pd.DataFrame(sessions)
    _render_sessions_table(df_sess)

    session_ids = [s["id"] for s in sessions]
    selected_id = st.selectbox("Inspect Session ID", session_ids, key="history_session_select")
    records = db.get_session_records(selected_id)
    session_info = db.get_session(selected_id)

    if not records:
        st.warning("This session has no telemetry records.")
        return

    blink_series, blink_count = _resolve_session_blink_data(records, prefer_live=False)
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
        if st.button(
            "Generate PDF for Selected Session",
            width="stretch",
            key=f"history_gen_pdf_{selected_id}",
        ):
            pdf_path = export_session_pdf(
                session_info or {"id": selected_id},
                records,
                blink_count=blink_count,
                blink_series=blink_series,
                db=db,
            )
            st.session_state.history_exported_pdf[selected_id] = str(pdf_path)
            st.success(f"Generated `{pdf_path.name}` (with full 5-graph report)")

        saved_pdf = st.session_state.history_exported_pdf.get(selected_id)
        if saved_pdf and Path(saved_pdf).exists():
            st.download_button(
                "Download Session PDF",
                data=Path(saved_pdf).read_bytes(),
                file_name=Path(saved_pdf).name,
                mime="application/pdf",
                width="stretch",
                key=f"history_dl_pdf_{selected_id}",
            )
    with c2:
        if st.button(
            "Generate CSV for Selected Session",
            width="stretch",
            key=f"history_gen_csv_{selected_id}",
        ):
            csv_path = export_session_csv(selected_id, records, db=db)
            st.session_state.history_exported_csv[selected_id] = str(csv_path)
            st.success(f"Generated `{csv_path.name}`")

        saved_csv = st.session_state.history_exported_csv.get(selected_id)
        if saved_csv and Path(saved_csv).exists():
            st.download_button(
                "Download Session CSV",
                data=Path(saved_csv).read_bytes(),
                file_name=Path(saved_csv).name,
                mime="text/csv",
                width="stretch",
                key=f"history_dl_csv_{selected_id}",
            )

    st.divider()
    st.subheader(f"Full Session Graph Report (Session #{selected_id})")
    _render_graphs_grid(records, blink_series, blink_count, dark_mode=dark_mode)


def _render_model_information() -> None:
    st.subheader("Model Information & Evaluation")
    status = load_model_status()

    c1, c2 = st.columns(2)
    with c1:
        render_metric_card("Active Classifier", status.mode, status.notes)
    with c2:
        render_metric_card(
            "Landmark & Pose Backbone",
            "MediaPipe FaceLandmarker + OpenCV solvePnP",
            "478 3D/2D landmarks (CPU XNNPACK)",
        )

    if status.trained:
        st.success(f"Trained Random Forest Model Active (Dataset: {status.dataset_name})")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Accuracy", f"{status.accuracy:.3f}")
        with m2:
            render_metric_card("Precision", f"{status.precision:.3f}")
        with m3:
            render_metric_card("Recall", f"{status.recall:.3f}")
        with m4:
            render_metric_card("F1-Score", f"{status.f1_score:.3f}")
        cm_img = MODELS_DIR / "confusion_matrix.png"
        if cm_img.exists():
            st.image(
                str(cm_img),
                caption="Evaluated Test-Set Confusion Matrix",
                alt="Evaluated Random Forest confusion matrix on the test set",
            )
    else:
        st.info(
            "Currently running the **Rule-Based Visual Attention Prototype** (EAR + Iris Ratio Gaze + solvePnP Head Pose + Temporal Smoothing). "
            "No labelled attention dataset has been trained yet, so no accuracy claim is fabricated."
        )

    st.markdown("### Mathematical & Algorithmic Basis")
    st.latex(r"\text{EAR} = \frac{\|P_2 - P_6\| + \|P_3 - P_5\|}{2 \times \|P_1 - P_4\|}")
    st.markdown(
        """
        - **Blink vs Closure:** Short drops below the calibrated EAR threshold (0.05s–0.45s) count as normal blinks; prolonged closures (>0.80s) trigger `Eyes Closed`.
        - **Head Pose (`solvePnP`):** Maps 6 facial landmarks (nose tip, chin, eye outer corners, mouth corners) to a canonical 3D face model to estimate Yaw, Pitch, and Roll.
        - **Train Your Own Random Forest Model:** Place a labelled CSV at `datasets/processed/attention_features.csv` and train below.
        """
    )

    csv_candidate = DATASETS_DIR / "processed" / "attention_features.csv"
    if csv_candidate.exists():
        if st.button("Train Random Forest on datasets/processed/attention_features.csv"):
            res = train_from_csv(csv_candidate)
            st.success(f"Training complete! Accuracy: {res['accuracy']}")
            st.rerun()
    else:
        st.caption(
            f"Optional dataset path not found: `{csv_candidate}`. See `datasets/README.md` for schema & public dataset references."
        )


def _render_about_project() -> None:
    st.subheader("About Project")
    st.markdown(
        """
        ### AI-Based Student Attention Monitoring System Using Computer Vision and Deep Learning
        **Project Type:** BCA Final Semester Academic Project

        #### Important Scientific & Ethical Scope
        - This system estimates **observable visual attention indicators only** (face presence, eye openness/blinking, approximate iris gaze direction, and 3D head orientation).
        - It **does not** claim to determine whether a student is cognitively listening, understanding, or learning.
        - Missing camera frames (`Camera Unavailable`) are tracked separately and excluded from the visual attention denominator.
        - **Privacy-by-Design:** Raw webcam video is never recorded or stored; only timestamped numeric metrics are saved in SQLite.

        #### Architecture Modules
        - `detection/`: MediaPipe FaceLandmarker, EAR & Blink Detector, Iris Gaze Estimator, OpenCV `solvePnP` Head Pose Estimator.
        - `analytics/`: Rule-based Temporal Attention Classifier, Time-Weighted Session Metrics, Plotly & Matplotlib Visualizations.
        - `database/`: SQLite persistence (`Users`, `Sessions`, `AttentionRecords`, `Reports`).
        - `reports/`: Automated CSV and PDF session report generation.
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
                "Analytics",
                "Session History",
                "Model Information",
                "About Project",
            ],
        )
        st.divider()
        st.session_state.dark_mode = st.toggle("Dark Mode", value=st.session_state.dark_mode)

        users = db.list_users()
        user_options = {f"{u['name']} ({u['email']})": u["id"] for u in users}
        selected_label = st.selectbox("Student Profile", list(user_options.keys()))
        st.session_state.selected_user_id = user_options[selected_label]

        with st.expander("Add Student"):
            new_name = st.text_input("Name")
            new_email = st.text_input("Email")
            if st.button("Save Student") and new_name and new_email:
                uid = db.get_or_create_user(new_name, new_email, "student")
                st.session_state.selected_user_id = uid
                st.success("Student saved")
                st.rerun()

    dark_mode = st.session_state.dark_mode
    inject_theme_css(dark_mode=dark_mode)

    if page not in ("Dashboard", "Live Monitoring"):
        _release_webcam()

    st.title("AI Student Attention Monitoring System")

    if page == "Dashboard":
        _run_live_monitoring_section(db, dark_mode=dark_mode)
        st.divider()
        st.subheader("Real-Time Session Graphs")
        if st.session_state.monitoring:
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

    elif page == "Analytics":
        st.subheader("Session Analytics & Full Graph Report")
        sessions = db.list_sessions()
        records: List[Dict[str, Any]] = []
        selected_sid: int | None = None
        prefer_live = False

        if st.session_state.live_records:
            live_sid = st.session_state.active_session_id or st.session_state.last_session_id
            options: Dict[str, int | None] = {"Current Session (Live / In-Memory)": live_sid}
            for s in sessions:
                label = f"Session #{s['id']} — {s['user_name']} ({s['start_time'][:19]})"
                options[label] = s["id"]
            choice = st.selectbox("Select Session", list(options.keys()), key="analytics_session_select")
            if choice == "Current Session (Live / In-Memory)":
                records = st.session_state.live_records
                selected_sid = live_sid
                prefer_live = True
            else:
                selected_sid = options[choice]
                if selected_sid is not None:
                    records = db.get_session_records(selected_sid)
        elif sessions:
            options_db = {
                f"Session #{s['id']} — {s['user_name']} ({s['start_time'][:19]})": s["id"]
                for s in sessions
            }
            choice = st.selectbox("Select Session", list(options_db.keys()), key="analytics_session_select")
            selected_sid = options_db[choice]
            records = db.get_session_records(selected_sid)

        if not records:
            st.info("No telemetry records available yet. Run a Live Monitoring or Demo session first.")
        else:
            blink_series, blink_count = _resolve_session_blink_data(records, prefer_live=prefer_live)
            metrics = compute_session_metrics(records, blink_count=blink_count)
            render_top_metric_cards(
                session_duration_sec=metrics.total_session_sec,
                face_status=f"{metrics.face_detection_pct:.0f}% Detected",
                visual_attention_pct=metrics.visual_attention_pct,
                blink_count=metrics.blink_count,
                blink_rate_per_min=metrics.blink_rate_per_min,
            )
            _render_graphs_grid(
                records,
                blink_series,
                blink_count,
                dark_mode=dark_mode,
            )
            st.divider()
            _render_export_controls(
                db,
                selected_sid=selected_sid,
                selected_records=records,
                prefer_live=prefer_live,
                key_prefix="analytics_export",
            )

    elif page == "Session History":
        _render_session_history(db, dark_mode=dark_mode)

    elif page == "Model Information":
        _render_model_information()

    elif page == "About Project":
        _render_about_project()


if __name__ == "__main__":
    main()
