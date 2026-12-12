"""Interactive Plotly visualizations and Matplotlib report charts."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analytics.metrics import SessionMetrics
from config.settings import STATE_COLORS


def _apply_plotly_theme(fig: go.Figure, title: str, dark_mode: bool = True) -> go.Figure:
    template = "plotly_dark" if dark_mode else "plotly_white"
    fig.update_layout(
        title=title,
        template=template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=48, b=25),
        height=310,
    )
    return fig


def plot_attention_vs_time(df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """1. Attention Score vs Time line/area chart."""
    fig = go.Figure()
    valid_df = df.dropna(subset=["attention_score"])
    if valid_df.empty:
        fig.add_annotation(text="No valid observation data yet", showarrow=False)
        return _apply_plotly_theme(fig, "1. Estimated Visual Attention vs Time", dark_mode)

    fig.add_trace(
        go.Scatter(
            x=valid_df["elapsed_sec"],
            y=valid_df["attention_score"],
            mode="lines+markers",
            name="Visual Attention Score",
            line=dict(color="#10B981", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.15)",
            marker=dict(
                size=6,
                color=[STATE_COLORS.get(s, "#6B7280") for s in valid_df["predicted_state"]],
            ),
            text=valid_df["predicted_state"],
            hovertemplate="t=%{x}s<br>Score=%{y}<br>State=%{text}<extra></extra>",
        )
    )
    fig.update_yaxes(range=[-5, 108], title_text="Score (0-100)")
    fig.update_xaxes(title_text="Elapsed Time (s)")
    return _apply_plotly_theme(fig, "1. Estimated Visual Attention vs Time", dark_mode)


def plot_blink_frequency(
    blink_series: pd.DataFrame, dark_mode: bool = True
) -> go.Figure:
    """2. Blink Frequency vs Time chart."""
    fig = go.Figure()
    if blink_series.empty:
        fig.add_annotation(text="No blink rate samples yet", showarrow=False)
        return _apply_plotly_theme(fig, "2. Blink Frequency vs Time", dark_mode)

    fig.add_trace(
        go.Scatter(
            x=blink_series["elapsed_sec"],
            y=blink_series["blink_rate_per_min"],
            mode="lines+markers",
            name="Blinks / min",
            line=dict(color="#3B82F6", width=2.5),
            marker=dict(size=5, color="#3B82F6"),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.15)",
        )
    )
    fig.update_yaxes(rangemode="tozero", title_text="Blinks / min")
    fig.update_xaxes(title_text="Elapsed Time (s)")
    return _apply_plotly_theme(fig, "2. Blink Frequency vs Time", dark_mode)


def plot_head_position_distribution(
    metrics: SessionMetrics, dark_mode: bool = True
) -> go.Figure:
    """3. Head Position Distribution bar chart."""
    dist = metrics.head_distribution or {"Forward": 0.0}
    labels = list(dist.keys())
    values = list(dist.values())
    palette = ["#10B981", "#F59E0B", "#F59E0B", "#3B82F6", "#EF4444", "#8B5CF6"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v:.1f}s" for v in values],
                textposition="auto",
            )
        ]
    )
    fig.update_yaxes(title_text="Duration (s)")
    return _apply_plotly_theme(fig, "3. Head Position Distribution", dark_mode)


def plot_looking_away_breakdown(
    metrics: SessionMetrics, dark_mode: bool = True
) -> go.Figure:
    """4. Looking Away & Attention State Duration breakdown."""
    categories = [
        "Screen-Oriented",
        "Looking Away",
        "Eyes Closed",
        "Face Not Detected",
        "Uncertain",
        "Camera Unavailable",
    ]
    durations = [
        metrics.screen_oriented_sec,
        metrics.looking_away_sec,
        metrics.eyes_closed_sec,
        metrics.face_absent_sec,
        metrics.uncertain_sec,
        metrics.camera_unavailable_sec,
    ]
    colors = [STATE_COLORS[c] for c in categories]
    fig = go.Figure(
        data=[
            go.Bar(
                x=durations,
                y=categories,
                orientation="h",
                marker_color=colors,
                text=[f"{d:.1f}s" for d in durations],
                textposition="auto",
            )
        ]
    )
    fig.update_xaxes(title_text="Duration (s)")
    return _apply_plotly_theme(fig, "4. State & Looking-Away Durations", dark_mode)


def plot_session_timeline(df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """5. Session Activity Timeline showing state transitions over elapsed seconds."""
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No session activity recorded yet", showarrow=False)
        return _apply_plotly_theme(fig, "5. Session Activity Timeline", dark_mode)

    fig = px.scatter(
        df,
        x="elapsed_sec",
        y="predicted_state",
        color="predicted_state",
        color_discrete_map=STATE_COLORS,
        hover_data=["gaze_direction", "eye_state", "head_yaw", "head_pitch"],
    )
    fig.update_traces(marker=dict(size=9, symbol="square"))
    fig.update_xaxes(title_text="Elapsed Time (s)")
    fig.update_yaxes(title_text="")
    fig.update_layout(showlegend=False)
    return _apply_plotly_theme(fig, "5. Session Activity Timeline", dark_mode)


def save_report_charts(
    df: pd.DataFrame,
    metrics: SessionMetrics,
    output_path: Path,
) -> Optional[Path]:
    """Render a clean 2-panel Matplotlib summary chart PNG for PDF reports."""
    if df.empty:
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    valid_df = df.dropna(subset=["attention_score"])

    # Panel 1: Attention score over time
    ax1 = axes[0]
    if not valid_df.empty:
        ax1.plot(valid_df["elapsed_sec"], valid_df["attention_score"], color="#10B981", linewidth=2)
        ax1.fill_between(
            valid_df["elapsed_sec"], valid_df["attention_score"], color="#10B981", alpha=0.15
        )
    ax1.set_title("Visual Attention Score vs Time")
    ax1.set_xlabel("Elapsed Time (s)")
    ax1.set_ylabel("Score (0-100)")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: State durations
    ax2 = axes[1]
    labels = ["Screen-Oriented", "Looking Away", "Eyes Closed", "Face Absent", "Uncertain"]
    values = [
        metrics.screen_oriented_sec,
        metrics.looking_away_sec,
        metrics.eyes_closed_sec,
        metrics.face_absent_sec,
        metrics.uncertain_sec,
    ]
    colors = ["#10B981", "#F59E0B", "#EF4444", "#6B7280", "#8B5CF6"]
    ax2.barh(labels, values, color=colors)
    ax2.set_title("Session State Duration Breakdown (s)")
    ax2.set_xlabel("Seconds")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path
