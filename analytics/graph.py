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
    blink_series: Optional[pd.DataFrame] = None,
) -> Optional[Path]:
    """Render a full 5-panel Matplotlib summary chart PNG for PDF and UI reports."""
    if df.empty:
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 12.5), dpi=150)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95], hspace=0.45, wspace=0.25)
    valid_df = df.dropna(subset=["attention_score"])

    # Panel 1: Attention score over time
    ax1 = fig.add_subplot(gs[0, 0])
    if not valid_df.empty:
        ax1.plot(valid_df["elapsed_sec"], valid_df["attention_score"], color="#10B981", linewidth=2)
        ax1.fill_between(
            valid_df["elapsed_sec"], valid_df["attention_score"], color="#10B981", alpha=0.15
        )
    else:
        ax1.text(0.5, 0.5, "No valid observation data yet", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("1. Estimated Visual Attention vs Time", fontweight="bold", fontsize=11)
    ax1.set_xlabel("Elapsed Time (s)")
    ax1.set_ylabel("Score (0-100)")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Blink frequency vs time
    ax2 = fig.add_subplot(gs[0, 1])
    if blink_series is not None and not blink_series.empty:
        ax2.plot(
            blink_series["elapsed_sec"],
            blink_series["blink_rate_per_min"],
            color="#3B82F6",
            linewidth=2,
            marker="o",
            markersize=3.5,
        )
        ax2.fill_between(
            blink_series["elapsed_sec"],
            blink_series["blink_rate_per_min"],
            color="#3B82F6",
            alpha=0.15,
        )
    else:
        ax2.text(0.5, 0.5, "No blink rate samples yet", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("2. Blink Frequency vs Time", fontweight="bold", fontsize=11)
    ax2.set_xlabel("Elapsed Time (s)")
    ax2.set_ylabel("Blinks / min")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Head Position Distribution
    ax3 = fig.add_subplot(gs[1, 0])
    dist = metrics.head_distribution or {"Forward": 0.0}
    head_labels = list(dist.keys())
    head_values = list(dist.values())
    head_palette = ["#10B981", "#F59E0B", "#F59E0B", "#3B82F6", "#EF4444", "#8B5CF6"]
    head_colors = [head_palette[i % len(head_palette)] for i in range(len(head_labels))]
    bars3 = ax3.bar(head_labels, head_values, color=head_colors)
    for bar, val in zip(bars3, head_values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax3.set_title("3. Head Position Distribution", fontweight="bold", fontsize=11)
    ax3.set_ylabel("Duration (s)")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 4: State & Looking-Away Durations
    ax4 = fig.add_subplot(gs[1, 1])
    state_categories = [
        "Screen-Oriented",
        "Looking Away",
        "Eyes Closed",
        "Face Not Detected",
        "Uncertain",
        "Camera Unavailable",
    ]
    state_durations = [
        metrics.screen_oriented_sec,
        metrics.looking_away_sec,
        metrics.eyes_closed_sec,
        metrics.face_absent_sec,
        metrics.uncertain_sec,
        metrics.camera_unavailable_sec,
    ]
    state_colors = [STATE_COLORS[c] for c in state_categories]
    bars4 = ax4.barh(state_categories, state_durations, color=state_colors)
    for bar, dur in zip(bars4, state_durations):
        ax4.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2.0,
            f" {dur:.1f}s",
            ha="left",
            va="center",
            fontsize=8,
        )
    max_dur = max(state_durations) if state_durations else 0.0
    ax4.set_xlim(0, max(1.0, max_dur * 1.18))
    ax4.set_title("4. State & Looking-Away Durations", fontweight="bold", fontsize=11)
    ax4.set_xlabel("Duration (s)")
    ax4.grid(True, axis="x", linestyle="--", alpha=0.35)

    # Panel 5: Session Activity Timeline (full width)
    ax5 = fig.add_subplot(gs[2, :])
    present_states = [s for s in state_categories if (df["predicted_state"] == s).any()]
    if not present_states:
        present_states = list(df["predicted_state"].unique())
    state_to_idx = {state: idx for idx, state in enumerate(present_states)}
    for state in present_states:
        sub = df[df["predicted_state"] == state]
        ax5.scatter(
            sub["elapsed_sec"],
            [state_to_idx[state]] * len(sub),
            color=STATE_COLORS.get(state, "#6B7280"),
            label=state,
            marker="s",
            s=36,
        )
    ax5.set_yticks(range(len(present_states)))
    ax5.set_yticklabels(present_states)
    ax5.set_ylim(-0.6, max(0.6, len(present_states) - 0.4))
    ax5.set_title("5. Session Activity Timeline", fontweight="bold", fontsize=11)
    ax5.set_xlabel("Elapsed Time (s)")
    ax5.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Full Session Graph Report", fontsize=14, fontweight="bold", y=0.985)
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path
