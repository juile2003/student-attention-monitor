"""Tests for real-time session graphs and non-blocking live dashboard flow."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from analytics.graph import (
    plot_attention_vs_time,
    plot_blink_frequency,
    plot_head_position_distribution,
    plot_looking_away_breakdown,
    plot_session_timeline,
)
from analytics.metrics import compute_session_metrics, records_to_dataframe
from config.settings import STATE_LOOKING_AWAY, STATE_SCREEN_ORIENTED
from database.db import DatabaseManager


def test_single_live_record_renders_non_empty_charts():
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
        }
    ]
    blink_df = pd.DataFrame([{"elapsed_sec": 0.0, "blink_rate_per_min": 0.0}])
    df = records_to_dataframe(records)
    metrics = compute_session_metrics(records, blink_count=0)

    attn_fig = plot_attention_vs_time(df, dark_mode=True)
    blink_fig = plot_blink_frequency(blink_df, dark_mode=True)
    head_fig = plot_head_position_distribution(metrics, dark_mode=True)
    away_fig = plot_looking_away_breakdown(metrics, dark_mode=True)
    timeline_fig = plot_session_timeline(df, dark_mode=True)

    assert len(attn_fig.data) == 1
    assert len(blink_fig.data) == 1
    # Single-point blink rate series must include markers so it is visible immediately
    assert "markers" in blink_fig.data[0].mode
    assert len(head_fig.data) == 1
    assert len(away_fig.data) == 1
    assert len(timeline_fig.data) >= 1


def test_dashboard_live_monitoring_renders_realtime_graphs(tmp_path: Path):
    st.cache_resource.clear()
    test_db = DatabaseManager(db_path=tmp_path / "app_test.db")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch("database.db.DatabaseManager", return_value=test_db), patch(
        "reports.report_generator.REPORTS_DIR", tmp_path / "exports"
    ):
        at = AppTest.from_file(app_path, default_timeout=15).run()
        assert not at.exception
        assert at.session_state["dark_mode"] is False
        assert len(at.get("plotly_chart")) == 5

        # Switch to Simulated Demo Feed and start live monitoring
        at.selectbox(key="video_source_select").select("Simulated Demo Feed").run()
        assert not at.exception

        at.button(key="start_monitoring_btn").click().run()
        assert not at.exception
        assert at.session_state["monitoring"] is True
        assert len(at.session_state["live_records"]) >= 1
        assert len(at.session_state["blink_series"]) >= 1

        # All 5 Real-Time Session Graphs must render on the Dashboard while live
        charts = at.get("plotly_chart")
        assert len(charts) == 5

        # Verify chart specs contain real trace data rather than empty-state placeholder text
        attn_spec = json.loads(charts[0].proto.spec)
        assert len(attn_spec["data"]) >= 1
        assert len(attn_spec["data"][0]["x"]) >= 1
        assert STATE_SCREEN_ORIENTED in attn_spec["data"][0]["text"] or any(
            attn_spec["data"][0]["y"]
        )

        blink_spec = json.loads(charts[1].proto.spec)
        assert len(blink_spec["data"]) >= 1
        assert len(blink_spec["data"][0]["x"]) >= 1

        timeline_spec = json.loads(charts[4].proto.spec)
        assert len(timeline_spec["data"]) >= 1
        assert len(timeline_spec["data"][0]["x"]) >= 1

        # Stop monitoring cleanly
        at.button(key="stop_monitoring_btn").click().run()
        assert not at.exception
        assert at.session_state["monitoring"] is False
        assert len(at.get("plotly_chart")) == 5

        # Exporting PDF after Stop Monitoring must keep the real session ID (not session_0)
        at.button(key="export_pdf_btn").click().run()
        assert not at.exception
        exported_pdf = Path(at.session_state["last_exported_pdf"])
        assert exported_pdf.exists()
        assert not exported_pdf.name.startswith("session_0_")
        assert len(test_db.list_reports()) == 1

        # Session History must render dataframe, all 5 graphs (including Blink Frequency), and PDF export
        at.radio(key="nav_page").set_value("Session History").run()
        assert not at.exception
        assert len(at.dataframe) >= 1
        hist_charts = at.get("plotly_chart")
        assert len(hist_charts) == 5
        hist_blink_spec = json.loads(hist_charts[1].proto.spec)
        assert len(hist_blink_spec["data"]) >= 1
        assert len(hist_blink_spec["data"][0]["x"]) >= 1

        at.button(key="history_pdf_btn").click().run()
        assert not at.exception
        assert Path(at.session_state["last_history_pdf"]).exists()

        # Analytics page must also render all 5 graphs with blink series
        at.radio(key="nav_page").set_value("Analytics").run()
        assert not at.exception
        assert len(at.get("plotly_chart")) == 5

    st.cache_resource.clear()
