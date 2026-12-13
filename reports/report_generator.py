"""CSV and PDF session report generation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from analytics.graph import save_report_charts
from analytics.metrics import (
    SessionMetrics,
    compute_session_metrics,
    derive_blink_stats_from_records,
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
    target_dir = Path(output_dir) if output_dir is not None else REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = target_dir / f"session_{session_id}_{ts_tag}.csv"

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
    blink_count: int = 0,
    output_dir: Optional[Path] = None,
    db: Optional[DatabaseManager] = None,
    model_status: Optional[ModelStatus] = None,
    blink_series: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Generate a structured PDF session report with metrics, all 5 graphs, and model status."""
    target_dir = Path(output_dir) if output_dir is not None else REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    session_id = int(session_info.get("id", 0))
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pdf_path = target_dir / f"session_{session_id}_{ts_tag}.pdf"

    derived_blinks, derived_series = derive_blink_stats_from_records(records)
    effective_blink_count = blink_count if blink_count > 0 else derived_blinks
    effective_blink_series = blink_series if blink_series else derived_series

    metrics: SessionMetrics = compute_session_metrics(records, blink_count=effective_blink_count)
    df = records_to_dataframe(records)
    chart_path = target_dir / f"_tmp_chart_{session_id}_{ts_tag}.png"
    rendered_chart = save_report_charts(df, metrics, chart_path, blink_series=effective_blink_series)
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

    # Section 3: Full 5-Graph Report
    if rendered_chart is not None and rendered_chart.exists():
        if pdf.get_y() > 95:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(
            0,
            7,
            "3. Full Session Graph Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.image(str(rendered_chart), w=185)
        pdf.ln(4)

    # Section 4: Model Information (Honest reporting)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "4. Classification Model Status", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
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


def export_classroom_csv(
    classroom_code: str,
    student_df: Any,
    output_dir: Path = REPORTS_DIR,
) -> Path:
    """Phase 2: Export aggregated multi-student classroom summary to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"classroom_{classroom_code}_{ts_tag}.csv"
    student_df.to_csv(csv_path, index=False)
    return csv_path


def export_classroom_pdf(
    classroom_code: str,
    summary: Dict[str, Any],
    output_dir: Path = REPORTS_DIR,
) -> Path:
    """Phase 2: Generate a multi-student batch classroom summary PDF report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pdf_path = output_dir / f"classroom_{classroom_code}_{ts_tag}.pdf"

    pdf = _ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Phase 2 Batch Classroom Summary - {classroom_code}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    summary_lines = [
        f"Generated At (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Unique Students: {summary.get('unique_students', 0)} | Total Sessions: {summary.get('total_sessions', 0)}",
        f"Class Average Visual Attention: {summary.get('avg_visual_attention_pct', 0.0):.1f}%",
        f"Class Average Face Detection: {summary.get('avg_face_detection_pct', 0.0):.1f}%",
        f"Total Valid Observation Time: {summary.get('total_valid_sec', 0.0):.1f} s",
        f"Total Camera Unavailable Time (Excluded): {summary.get('total_camera_unavailable_sec', 0.0):.1f} s",
    ]
    for line in summary_lines:
        pdf.cell(0, 6, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Per-Student Breakdown", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    student_df = summary.get("student_df")
    if student_df is not None and not student_df.empty:
        for _, row in student_df.iterrows():
            pdf.multi_cell(
                pdf.epw,
                5.5,
                (
                    f"- {row['Student']} ({row['Email']}): {row['Sessions']} sessions | "
                    f"Valid {row['Valid Time (s)']}s | Attention {row['Visual Attention (%)']}% | "
                    f"Looking Away {row['Looking Away (s)']}s | Eyes Closed {row['Eyes Closed (s)']}s"
                ),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
    else:
        pdf.cell(0, 6, "No student telemetry records available for this classroom.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.output(str(pdf_path))
    return pdf_path
