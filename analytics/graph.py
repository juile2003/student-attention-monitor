"""Interactive Plotly visualizations and Matplotlib report charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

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
    blink_series: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Render all 5 session summary graphs into a single high-res PNG for PDF reports."""
    if df.empty:
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(11.5, 11.2), dpi=150)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95], hspace=0.45, wspace=0.28)
    valid_df = df.dropna(subset=["attention_score"])

    # 1. Estimated Visual Attention vs Time
    ax1 = fig.add_subplot(gs[0, 0])
    if not valid_df.empty:
        ax1.plot(valid_df["elapsed_sec"], valid_df["attention_score"], color="#10B981", linewidth=2)
        ax1.fill_between(
            valid_df["elapsed_sec"], valid_df["attention_score"], color="#10B981", alpha=0.15
        )
        point_colors = [STATE_COLORS.get(s, "#6B7280") for s in valid_df["predicted_state"]]
        ax1.scatter(valid_df["elapsed_sec"], valid_df["attention_score"], c=point_colors, s=18, zorder=3)
    else:
        ax1.text(0.5, 0.5, "No valid observation data yet", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("1. Estimated Visual Attention vs Time", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Elapsed Time (s)", fontsize=8.5)
    ax1.set_ylabel("Score (0-100)", fontsize=8.5)
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # 2. Blink Frequency vs Time
    ax2 = fig.add_subplot(gs[0, 1])
    blink_df = pd.DataFrame(blink_series or [])
    if not blink_df.empty and {"elapsed_sec", "blink_rate_per_min"}.issubset(blink_df.columns):
        ax2.plot(blink_df["elapsed_sec"], blink_df["blink_rate_per_min"], color="#3B82F6", linewidth=2, marker="o", markersize=3)
        ax2.fill_between(
            blink_df["elapsed_sec"], blink_df["blink_rate_per_min"], color="#3B82F6", alpha=0.15
        )
        y_max = max(float(blink_df["blink_rate_per_min"].max()) * 1.15, 5.0)
        ax2.set_ylim(0, y_max)
    else:
        ax2.text(0.5, 0.5, "No blink rate samples yet", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("2. Blink Frequency vs Time", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Elapsed Time (s)", fontsize=8.5)
    ax2.set_ylabel("Blinks / min", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # 3. Head Position Distribution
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
            fontsize=7.5,
        )
    ax3.set_title("3. Head Position Distribution", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Duration (s)", fontsize=8.5)
    ax3.tick_params(axis="x", labelsize=8)
    ax3.set_ylim(0, max(max(head_values, default=0.0) * 1.18, 1.0))
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 4. State & Looking-Away Durations
    ax4 = fig.add_subplot(gs[1, 1])
    state_labels = [
        "Screen-Oriented",
        "Looking Away",
        "Eyes Closed",
        "Face Not Detected",
        "Uncertain",
        "Camera Unavailable",
    ]
    state_values = [
        metrics.screen_oriented_sec,
        metrics.looking_away_sec,
        metrics.eyes_closed_sec,
        metrics.face_absent_sec,
        metrics.uncertain_sec,
        metrics.camera_unavailable_sec,
    ]
    state_colors = [STATE_COLORS[label] for label in state_labels]
    bars4 = ax4.barh(state_labels, state_values, color=state_colors)
    for bar, val in zip(bars4, state_values):
        ax4.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2.0,
            f" {val:.1f}s",
            ha="left",
            va="center",
            fontsize=7.5,
        )
    ax4.set_title("4. State & Looking-Away Durations", fontsize=10, fontweight="bold")
    ax4.set_xlabel("Duration (s)", fontsize=8.5)
    ax4.tick_params(axis="y", labelsize=8)
    ax4.set_xlim(0, max(max(state_values, default=0.0) * 1.22, 1.0))
    ax4.grid(True, axis="x", linestyle="--", alpha=0.35)

    # 5. Session Activity Timeline (full bottom row)
    ax5 = fig.add_subplot(gs[2, :])
    ordered_states = [
        "Screen-Oriented",
        "Looking Away",
        "Eyes Closed",
        "Face Not Detected",
        "Uncertain",
        "Camera Unavailable",
    ]
    present_states = [s for s in ordered_states if s in set(df["predicted_state"])]
    if present_states:
        state_to_y = {s: idx for idx, s in enumerate(present_states)}
        for s in present_states:
            sub = df[df["predicted_state"] == s]
            ax5.scatter(
                sub["elapsed_sec"],
                [state_to_y[s]] * len(sub),
                color=STATE_COLORS.get(s, "#6B7280"),
                marker="s",
                s=28,
                label=s,
            )
        ax5.set_yticks(list(state_to_y.values()))
        ax5.set_yticklabels(present_states, fontsize=8.5)
        ax5.set_ylim(-0.6, len(present_states) - 0.4)
    else:
        ax5.text(0.5, 0.5, "No session activity recorded yet", ha="center", va="center", transform=ax5.transAxes)
    ax5.set_title("5. Session Activity Timeline", fontsize=10, fontweight="bold")
    ax5.set_xlabel("Elapsed Time (s)", fontsize=8.5)
    ax5.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_classroom_comparison(student_df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """Phase 2: Multi-student Visual Attention % comparison bar chart."""
    fig = go.Figure()
    if student_df.empty:
        fig.add_annotation(text="No student sessions recorded yet", showarrow=False)
        return _apply_plotly_theme(fig, "Student Visual Attention Comparison", dark_mode)

    fig.add_trace(
        go.Bar(
            x=student_df["Student"],
            y=student_df["Visual Attention (%)"],
            marker_color="#10B981",
            text=[f"{v:.1f}%" for v in student_df["Visual Attention (%)"]],
            textposition="auto",
        )
    )
    fig.update_yaxes(range=[0, 108], title_text="Visual Attention (%)")
    fig.update_xaxes(title_text="Student")
    return _apply_plotly_theme(fig, "Student Visual Attention Comparison", dark_mode)


def plot_classroom_heatmap(heatmap_df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """Phase 2: Student x Session visual attention heatmap."""
    fig = go.Figure()
    if heatmap_df.empty:
        fig.add_annotation(text="No multi-session classroom matrix yet", showarrow=False)
        return _apply_plotly_theme(fig, "Classroom Attention Heatmap", dark_mode)

    pivot = heatmap_df.pivot_table(
        index="Student",
        columns="Session",
        values="Visual Attention (%)",
        aggfunc="mean",
    )
    fig.add_trace(
        go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            colorscale="RdYlGn",
            zmin=0,
            zmax=100,
            colorbar=dict(title="Attention %"),
        )
    )
    return _apply_plotly_theme(fig, "Classroom Attention Heatmap (Student vs Session)", dark_mode)


def plot_model_benchmark_comparison(
    benchmark_models: List[Dict[str, Any]], dark_mode: bool = True
) -> go.Figure:
    """Phase 2: Grouped bar comparison of Accuracy, Precision, Recall, F1 across models."""
    fig = go.Figure()
    if not benchmark_models:
        fig.add_annotation(text="No benchmark evaluation run yet", showarrow=False)
        return _apply_plotly_theme(fig, "Model Benchmark Comparison", dark_mode)

    metrics = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#10B981", "#3B82F6", "#F59E0B", "#8B5CF6"]

    names = [m["model_name"] for m in benchmark_models]
    for metric_key, label, color in zip(metrics, labels, colors):
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=[round(float(m.get(metric_key, 0.0)) * 100.0, 2) for m in benchmark_models],
                marker_color=color,
                text=[f"{float(m.get(metric_key, 0.0)) * 100.0:.1f}%" for m in benchmark_models],
                textposition="auto",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 110], title_text="Score (%)")
    return _apply_plotly_theme(fig, "Phase 2 Model Benchmark Comparison", dark_mode)


def plot_roc_curves(
    benchmark_models: List[Dict[str, Any]], dark_mode: bool = True
) -> go.Figure:
    """Phase 2: Macro-average ROC curve comparison across probabilistic classifiers."""
    fig = go.Figure()
    has_curve = False
    colors = ["#10B981", "#3B82F6", "#8B5CF6", "#F59E0B"]
    for idx, model_entry in enumerate(benchmark_models):
        roc = model_entry.get("roc_curve")
        if not roc:
            continue
        has_curve = True
        auc_val = roc.get("macro_auc", 0.0)
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{model_entry['model_name']} (AUC={auc_val:.3f})",
                line=dict(width=2.5, color=colors[idx % len(colors)]),
            )
        )

    if not has_curve:
        fig.add_annotation(text="ROC curves require >= 2 classes with probability outputs", showarrow=False)
        return _apply_plotly_theme(fig, "Macro-Average ROC Curve", dark_mode)

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#6B7280", width=1.5),
        )
    )
    fig.update_xaxes(range=[0, 1], title_text="False Positive Rate")
    fig.update_yaxes(range=[0, 1.02], title_text="True Positive Rate")
    return _apply_plotly_theme(fig, "Macro-Average ROC Curve Comparison", dark_mode)
