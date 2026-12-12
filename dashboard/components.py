"""Reusable Streamlit UI styling, metric cards, and simulation helpers."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config.settings import (
    STATE_CAMERA_UNAVAILABLE,
    STATE_COLORS,
    STATE_EYES_CLOSED,
    STATE_FACE_NOT_DETECTED,
    STATE_LOOKING_AWAY,
    STATE_SCREEN_ORIENTED,
    STATE_UNCERTAIN,
)


def inject_theme_css(dark_mode: bool) -> None:
    """Apply clean academic dashboard styling for Dark or Light mode."""
    if dark_mode:
        bg = "#0E1117"
        card_bg = "#161B22"
        border = "#30363D"
        text = "#F0F6FC"
        subtext = "#8B949E"
    else:
        bg = "#F8FAFC"
        card_bg = "#FFFFFF"
        border = "#E2E8F0"
        text = "#0F172A"
        subtext = "#475569"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        .metric-card {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
        }}
        .metric-label {{
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {subtext};
            margin-bottom: 6px;
        }}
        .metric-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {text};
            line-height: 1.2;
        }}
        .metric-sub {{
            font-size: 0.78rem;
            color: {subtext};
            margin-top: 4px;
        }}
        .status-pill {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            color: #FFFFFF;
        }}
        .disclaimer-box {{
            background-color: {card_bg};
            border-left: 4px solid #3B82F6;
            border-top: 1px solid {border};
            border-right: 1px solid {border};
            border-bottom: 1px solid {border};
            border-radius: 8px;
            padding: 12px 16px;
            font-size: 0.88rem;
            color: {text};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean styled metric card."""
    sub_html = f'<div class="metric-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_pill(state: str) -> None:
    """Render a color-coded status badge for the attention state."""
    color = STATE_COLORS.get(state, "#6B7280")
    st.markdown(
        f'<span class="status-pill" style="background-color:{color};">{state}</span>',
        unsafe_allow_html=True,
    )


def render_top_metric_cards(
    session_duration_sec: float,
    face_status: str,
    visual_attention_pct: float,
    blink_count: int,
    blink_rate_per_min: float,
    perclos_pct: Optional[float] = None,
) -> None:
    """Render the 4 primary dashboard metric cards."""
    c1, c2, c3, c4 = st.columns(4)
    mins, secs = divmod(int(session_duration_sec), 60)
    with c1:
        render_metric_card(
            "Session Duration",
            f"{mins:02d}:{secs:02d}",
            f"{session_duration_sec:.1f} seconds tracked",
        )
    with c2:
        render_metric_card(
            "Face Detection Status",
            face_status,
            "MediaPipe Face Landmarker",
        )
    with c3:
        render_metric_card(
            "Estimated Visual Attention",
            f"{visual_attention_pct:.1f}%",
            "Excludes camera-unavailable intervals",
        )
    with c4:
        blink_sub = f"{blink_rate_per_min:.1f} blinks / min"
        if perclos_pct is not None:
            blink_sub += f" | PERCLOS: {perclos_pct:.1f}%"
        render_metric_card(
            "Blink Count",
            str(blink_count),
            blink_sub,
        )


def generate_demo_telemetry(step: int, scenario: str = "Auto Cycle") -> dict:
    """
    Generate realistic synthetic telemetry for camera-free UI testing/demo mode.

    Used ONLY when the user explicitly selects 'Simulated Demo Feed' instead of Webcam.
    """
    if scenario == "Auto Cycle":
        phase = (step // 12) % 5
        modes = [
            STATE_SCREEN_ORIENTED,
            STATE_SCREEN_ORIENTED,
            STATE_LOOKING_AWAY,
            STATE_EYES_CLOSED,
            STATE_FACE_NOT_DETECTED,
        ]
        target = modes[phase]
    else:
        target = scenario

    if target == STATE_FACE_NOT_DETECTED:
        return {
            "face_detected": False,
            "multiple_faces": False,
            "ear_left": 0.0,
            "ear_right": 0.0,
            "avg_ear": 0.0,
            "eye_state": "Unknown",
            "gaze_direction": "Unknown",
            "gaze_h_ratio": 0.5,
            "gaze_v_ratio": 0.5,
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "head_direction": "Unknown",
            "head_pose_valid": False,
            "state_hint": STATE_FACE_NOT_DETECTED,
        }

    if target == STATE_EYES_CLOSED:
        return {
            "face_detected": True,
            "multiple_faces": False,
            "ear_left": 0.13,
            "ear_right": 0.14,
            "avg_ear": 0.135,
            "eye_state": "Closed",
            "gaze_direction": "Unknown",
            "gaze_h_ratio": 0.5,
            "gaze_v_ratio": 0.5,
            "head_yaw": 2.0,
            "head_pitch": -6.0,
            "head_roll": 1.0,
            "head_direction": "Forward",
            "head_pose_valid": True,
            "state_hint": STATE_EYES_CLOSED,
        }

    if target == STATE_LOOKING_AWAY:
        yaw = 28.0 * math.sin(step * 0.4)
        yaw = 27.0 if abs(yaw) < 22.0 else yaw
        gaze = "Looking Right" if yaw > 0 else "Looking Left"
        return {
            "face_detected": True,
            "multiple_faces": False,
            "ear_left": 0.27,
            "ear_right": 0.26,
            "avg_ear": 0.265,
            "eye_state": "Open",
            "gaze_direction": gaze,
            "gaze_h_ratio": 0.72 if yaw > 0 else 0.28,
            "gaze_v_ratio": 0.5,
            "head_yaw": round(yaw, 1),
            "head_pitch": -4.0,
            "head_roll": 2.0,
            "head_direction": gaze,
            "head_pose_valid": True,
            "state_hint": STATE_LOOKING_AWAY,
        }

    # Screen-Oriented with natural subtle micro-motion & periodic blink
    is_blink = (step % 15) == 0
    ear = 0.16 if is_blink else 0.29
    return {
        "face_detected": True,
        "multiple_faces": False,
        "ear_left": ear,
        "ear_right": ear,
        "avg_ear": ear,
        "eye_state": "Blinking" if is_blink else "Open",
        "gaze_direction": "Looking Center",
        "gaze_h_ratio": 0.5,
        "gaze_v_ratio": 0.5,
        "head_yaw": round(3.0 * math.sin(step * 0.2), 1),
        "head_pitch": round(2.0 * math.cos(step * 0.2), 1),
        "head_roll": 0.5,
        "head_direction": "Forward",
        "head_pose_valid": True,
        "state_hint": STATE_SCREEN_ORIENTED,
    }


def render_demo_preview_frame(telemetry: dict, width: int = 640, height: int = 360) -> np.ndarray:
    """Create a clean annotated visual preview frame for Demo Simulation mode."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (24, 30, 41)

    cv2.putText(
        canvas,
        "SIMULATED DEMO FEED (No Camera Required)",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (147, 197, 253),
        2,
    )

    if not telemetry["face_detected"]:
        cv2.putText(
            canvas,
            "FACE NOT DETECTED",
            (185, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (156, 163, 175),
            2,
        )
        return canvas

    cx, cy = width // 2 + int(telemetry["head_yaw"] * 2.2), height // 2 + 10
    cv2.ellipse(canvas, (cx, cy), (75, 95), 0, 0, 360, (16, 185, 129), 2)

    # Eyes
    eye_h = 3 if telemetry["eye_state"] in ("Closed", "Blinking") else 11
    for ex in (cx - 28, cx + 28):
        cv2.ellipse(canvas, (ex, cy - 18), (16, eye_h), 0, 0, 360, (0, 255, 200), 2)
        if eye_h > 5:
            gaze_dx = 6 if "Right" in telemetry["gaze_direction"] else (-6 if "Left" in telemetry["gaze_direction"] else 0)
            cv2.circle(canvas, (ex + gaze_dx, cy - 18), 4, (0, 255, 255), -1)

    # Nose ray
    nose = (cx, cy + 5)
    ray_end = (cx + int(telemetry["head_yaw"] * 2.0), cy + 5 - int(telemetry["head_pitch"] * 2.0))
    cv2.line(canvas, nose, ray_end, (255, 190, 0), 3)
    return canvas
