"""CSV and PDF session report generation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from analytics.graph import save_report_charts
from analytics.metrics import (
    SessionMetrics,
    compute_session_metrics,
    derive_blink_series_from_records,
    records_to_dataframe,
)
from config.settings import REPORTS_DIR
from database.db import DatabaseManager
from models.model import ModelStatus, load_model_status


def export_session_csv(
    session_id: int,
    records: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
    db: Optional[DatabaseManager] = None,
) -> Path:
    """Export session telemetry records to a CSV file and optionally log to SQLite."""
    output_dir = Path(output_dir or REPORTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"session_{session_id}_{ts_tag}.csv"

    df = records_to_dataframe(records)
    df.to_csv(csv_path, index=False)

    if db is not None:
        db.save_report(session_id=session_id, report_path=str(csv_path))
    return csv_path


class _ReportPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 14)
        self.cell(
            0,
            8,
            "AI Student Attention Monitoring System - Session Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_font("Helvetica", "", 9)
        self.set_text_color(100, 100, 100)
        self.cell(
            0,
            5,
            "Estimates observable visual attention indicators only (does not measure comprehension or learning).",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(3)
        self.set_text_color(0, 0, 0)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def export_session_pdf(
    session_info: Dict[str, Any],
    records: List[Dict[str, Any]],
    blink_count: Optional[int] = None,
    blink_series: Optional[List[Dict[str, Any]]] = None,
    output_dir: Optional[Path] = None,
    db: Optional[DatabaseManager] = None,
    model_status: Optional[ModelStatus] = None,
) -> Path:
    """Generate a structured PDF session report with metrics, full 5-graph report, and model status."""
    output_dir = Path(output_dir or REPORTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = int(session_info.get("id", 0))
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pdf_path = output_dir / f"session_{session_id}_{ts_tag}.pdf"

    derived_blink_df, inferred_blinks = derive_blink_series_from_records(records)
    effective_blink_count = inferred_blinks if blink_count is None else int(blink_count)
    effective_blink_df = pd.DataFrame(blink_series) if blink_series else derived_blink_df

    metrics: SessionMetrics = compute_session_metrics(records, blink_count=effective_blink_count)
    df = records_to_dataframe(records)
    chart_path = output_dir / f"_tmp_chart_{session_id}_{ts_tag}.png"
    rendered_chart = save_report_charts(df, metrics, chart_path, blink_series=effective_blink_df)
    status = model_status or load_model_status()

    pdf = _ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Section 1: Session & Student Metadata
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Session Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    meta_lines = [
        f"Session ID: {session_id}",
        f"Student: {session_info.get('user_name', 'Demo Student')} ({session_info.get('user_email', 'N/A')})",
        f"Start Time (UTC): {session_info.get('start_time', 'N/A')}",
        f"End Time (UTC): {session_info.get('end_time') or 'Active / Not Ended'}",
        f"Total Tracked Duration: {metrics.total_session_sec:.1f} s (Valid Observed: {metrics.valid_observation_sec:.1f} s)",
        f"Camera Unavailable Duration (excluded from attention %): {metrics.camera_unavailable_sec:.1f} s",
    ]
    for line in meta_lines:
        pdf.cell(0, 6, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # Section 2: Attention, Face, Eye, and Head Statistics
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        7,
        "2. Visual Attention & Behavioral Indicators",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    stats_lines = [
        f"Estimated Visual Attention (Screen-Oriented / Valid Time): {metrics.visual_attention_pct:.1f}%",
        f"Face Detection Rate (of Valid Time): {metrics.face_detection_pct:.1f}% ({metrics.face_detected_sec:.1f} s)",
        f"Screen-Oriented Duration: {metrics.screen_oriented_sec:.1f} s",
        f"Looking Away Duration: {metrics.looking_away_sec:.1f} s",
        f"Prolonged Eyes Closed Duration: {metrics.eyes_closed_sec:.1f} s ({metrics.eye_closure_events} events)",
        f"Face Not Detected Duration: {metrics.face_absent_sec:.1f} s",
        f"Uncertain State Duration: {metrics.uncertain_sec:.1f} s",
        f"Blink Count: {metrics.blink_count} | Blink Rate: {metrics.blink_rate_per_min:.1f} blinks/min",
    ]
    for line in stats_lines:
        pdf.cell(0, 6, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # Head position distribution
    head_str = ", ".join(f"{k}: {v:.1f}s" for k, v in metrics.head_distribution.items())
    pdf.multi_cell(0, 6, f"Head Position Distribution: {head_str or 'No data'}")
    pdf.ln(3)

    # Section 3: Model Information (Honest reporting)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. Classification Model Status", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Active Classifier Mode: {status.mode}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if status.trained:
        pdf.cell(0, 6, f"Dataset: {status.dataset_name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.cell(
            0,
            6,
            f"Accuracy: {status.accuracy} | Precision: {status.precision} | Recall: {status.recall} | F1: {status.f1_score}",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    else:
        pdf.multi_cell(0, 6, f"Note: {status.notes}")

    # Section 4: Full Graph Report on its own dedicated page for readability
    if rendered_chart is not None and rendered_chart.exists():
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(
            0,
            7,
            "4. Full Session Graph Report (All 5 Visualizations)",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(2)
        pdf.image(str(rendered_chart), w=185)

    pdf.output(str(pdf_path))

    # Cleanup temporary chart image
    if rendered_chart is not None and rendered_chart.exists():
        try:
            rendered_chart.unlink()
        except OSError:
            pass

    if db is not None and session_id > 0:
        db.save_report(session_id=session_id, report_path=str(pdf_path))
    return pdf_path
