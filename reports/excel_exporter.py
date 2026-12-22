"""Generate a formatted Excel examination report with Pandas and OpenPyXL.

Workbook sheets
---------------
1. Student Information  - who was examined, exam, reading, and session details.
2. Monitoring Events    - one row per grouped monitoring event.
3. Examination Summary  - totals, event counts by category, and review counts.
4. Student Roster       - attendance, seats, and teacher confirmation per student.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import config
from config import (
    APP_NAME,
    EVENT_DESCRIPTIONS,
    EVENT_LABELS,
    EVENT_TYPES,
    REVIEW_FLAGGED,
    REVIEW_NORMAL,
    REVIEW_TEACHER,
)
from database.database import Database, now_iso

logger = logging.getLogger(__name__)

SHEET_STUDENT = "Student Information"
SHEET_EVENTS = "Monitoring Events"
SHEET_SUMMARY = "Examination Summary"
SHEET_ROSTER = "Student Roster"
SHEET_NAMES = (SHEET_STUDENT, SHEET_EVENTS, SHEET_SUMMARY, SHEET_ROSTER)

ROSTER_COLUMNS = [
    "Student ID",
    "Student Name",
    "Attendance Status",
    "Attendance Source",
    "Seat ID",
    "Seat",
    "Note",
]

STATUS_LABELS = {
    "initializing": "Initializing - not yet started",
    "attendance": "Attendance phase - in progress",
    "reading": "Reading time - in progress",
    "awaiting_monitoring": "Reading time over - waiting for teacher confirmation",
    "monitoring": "Monitoring - in progress",
    "paused": "Monitoring paused by teacher",
    "active": "In progress",
    "completed": "Completed (ended by teacher)",
    "time_expired": "Completed (time expired)",
    "camera_error": "Camera error - monitoring did not start",
    "cancelled": "Cancelled before monitoring started",
    "error": "Stopped because of an error",
}

EVENT_COLUMNS = [
    "Student Name",
    "Student ID",
    "Event Type",
    "Event Details",
    "Date",
    "Timestamp",
    "End Time",
    "Event Duration (seconds)",
    "Detection Confidence",
    "Review Status",
    "Seat Number",
    "Tracking ID",
    "Recording Filename",
    "Attendance Status",
    "Association",
    "Teacher Confirmed",
]
CATEGORY_COLUMNS = [
    "Event Category",
    "Description",
    "Number of Events",
    "Total Duration (seconds)",
    "Events Requiring Teacher Verification",
]

# Styling constants
_FONT_NAME = "Calibri"
_NAVY = "0F2137"
_TEAL = "0F5E6B"
_LIGHT_BLUE = "E8F1F8"
_ROW_ALT = "F6F9FC"
_BORDER_COLOR = "C9D6E3"
_RED_FILL = "FDE2E1"
_RED_FONT = "9B1C1C"
_AMBER_FILL = "FEF3C7"
_AMBER_FONT = "92400E"
_GREEN_FILL = "D1FAE5"
_GREEN_FONT = "065F46"

_THIN = Side(style="thin", color=_BORDER_COLOR)
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_TOP_LEFT = Alignment(horizontal="left", vertical="top", wrap_text=True)
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def parse_timestamp(value: Any) -> Optional[datetime]:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.strptime(str(value)[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return None


def display_timestamp(value: Any) -> str:
    parsed = parse_timestamp(value)
    if parsed is None:
        return "Not available"
    return parsed.strftime("%d %b %Y, %H:%M:%S")


def status_label(status: str) -> str:
    return STATUS_LABELS.get(status, status.replace("_", " ").title() if status else "Unknown")


def monitored_duration_seconds(session: dict[str, Any]) -> Optional[float]:
    start = parse_timestamp(session.get("monitoring_started_at") or session.get("started_at"))
    end = parse_timestamp(session.get("ended_at"))
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start).total_seconds()), 2)


def _teacher_confirmed(event: dict[str, Any]) -> str:
    association = str(event.get("association_status") or "").strip().lower()
    if association == "confirmed_by_teacher" or event.get("review_status") == REVIEW_NORMAL:
        return "Yes"
    return "No"


def compute_summary(session: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate events for the summary screen and the Excel summary sheet."""
    counts = Counter(str(event.get("event_type", "")) for event in events)
    durations: dict[str, float] = {}
    for event in events:
        etype = str(event.get("event_type", ""))
        durations[etype] = durations.get(etype, 0.0) + float(event.get("duration_seconds") or 0.0)

    verification = sum(1 for e in events if e.get("review_status") == REVIEW_TEACHER)
    flagged = sum(1 for e in events if e.get("review_status") == REVIEW_FLAGGED)
    reviewed = sum(1 for e in events if e.get("review_status") == REVIEW_NORMAL)
    unresolved = sum(1 for e in events if e.get("review_status") != REVIEW_NORMAL)
    with_recordings = sum(1 for e in events if str(e.get("recording_path") or "").strip())
    unconfirmed_identity = sum(1 for e in events if not str(e.get("student_id") or "").strip())
    categories: list[dict[str, Any]] = []
    for etype in EVENT_TYPES:
        categories.append(
            {
                "event_type": etype,
                "label": EVENT_LABELS.get(etype, etype),
                "description": EVENT_DESCRIPTIONS.get(etype, ""),
                "count": int(counts.get(etype, 0)),
                "duration_seconds": round(durations.get(etype, 0.0), 2),
                "verification_count": sum(
                    1
                    for e in events
                    if e.get("event_type") == etype and e.get("review_status") == REVIEW_TEACHER
                ),
            }
        )
    extra_counts = {k: v for k, v in counts.items() if k not in EVENT_LABELS}
    for etype, count in extra_counts.items():
        categories.append(
            {
                "event_type": etype,
                "label": etype.replace("_", " ").title(),
                "description": "Other monitoring event.",
                "count": int(count),
                "duration_seconds": round(durations.get(etype, 0.0), 2),
                "verification_count": 0,
            }
        )

    return {
        "total_events": len(events),
        "events_requiring_verification": verification,
        "events_flagged_for_review": flagged,
        "events_reviewed_normal": reviewed,
        "events_unresolved": unresolved,
        "events_with_recordings": with_recordings,
        "events_unconfirmed_identity": unconfirmed_identity,
        "categories_with_events": sum(1 for c in categories if c["count"] > 0),
        "by_category": categories,
        "monitored_duration_seconds": monitored_duration_seconds(session),
    }


def _build_student_sheet(session: dict[str, Any]) -> pd.DataFrame:
    monitored = monitored_duration_seconds(session)
    rows = [
        ("Student Name", session.get("student_name", "")),
        ("Student ID", session.get("student_id", "")),
        ("Examination Name", session.get("exam_name", "")),
        ("Subject", session.get("subject") or "Not specified"),
        ("Examination Date", session.get("exam_date") or "Not available"),
        ("Attendance Status", session.get("attendance_status") or "Not available"),
        ("Seat Number", session.get("seat_number") or "Not assigned"),
        ("Students in Session", len(session.get("roster") or []) if session.get("roster") else "Not available"),
        ("Attendance Source", session.get("attendance_source") or "Not available"),
        ("Session Start Time", display_timestamp(session.get("started_at"))),
        ("Reading Time (minutes)", int(session.get("reading_time_minutes") or 0)),
        ("Reading Start Time", display_timestamp(session.get("reading_started_at"))),
        ("Reading End Time", display_timestamp(session.get("reading_ended_at"))),
        ("Monitoring Start Time", display_timestamp(session.get("monitoring_started_at"))),
        ("Session End Time", display_timestamp(session.get("ended_at"))),
        ("Planned Duration (minutes)", int(session.get("planned_duration_minutes") or 0)),
        (
            "Monitored Duration",
            "Not available" if monitored is None else f"{monitored:.1f} seconds",
        ),
        ("Session Status", status_label(session.get("status", ""))),
        ("Report Generated At", display_timestamp(now_iso())),
        (
            "Important Review Note",
            "All monitoring events are indicators that need teacher verification. "
            "They are not proof of misconduct and must not be treated as a cheating verdict. "
            "Face recognition only suggests a student identity; check any unconfirmed match manually.",
        ),
    ]
    return pd.DataFrame(rows, columns=["Field", "Details"])


def _build_roster_sheet(session: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in session.get("roster") or []:
        if not isinstance(item, dict):
            continue
        student_id = str(item.get("student_id") or "").strip()
        if not student_id or student_id.lower() in seen:
            continue
        seen.add(student_id.lower())
        rows.append(
            {
                "Student ID": student_id,
                "Student Name": item.get("name") or item.get("student_name") or "",
                "Attendance Status": item.get("status") or item.get("attendance_status") or "Absent",
                "Attendance Source": item.get("source") or "",
                "Seat ID": item.get("seat_id") or "",
                "Seat": item.get("seat_label") or "",
                "Note": item.get("note") or "",
            }
        )
    return pd.DataFrame(rows, columns=ROSTER_COLUMNS)


def _build_events_sheet(events: list[dict[str, Any]], session: dict[str, Any] | None = None) -> pd.DataFrame:
    roster_status: dict[str, str] = {}
    for item in (session or {}).get("roster") or []:
        if isinstance(item, dict) and item.get("student_id"):
            roster_status[str(item["student_id"]).strip().lower()] = str(item.get("attendance_status") or "")
    rows: list[dict[str, Any]] = []
    for event in events:
        recording = str(event.get("recording_path") or "").strip()
        recording_name = Path(recording).name if recording else ""
        student_key = str(event.get("student_id") or "").strip().lower()
        rows.append(
            {
                "Student Name": event.get("student_name", ""),
                "Student ID": event.get("student_id", ""),
                "Event Type": EVENT_LABELS.get(event.get("event_type", ""), event.get("event_type", "")),
                "Event Details": event.get("event_detail", ""),
                "Date": event.get("event_date") or str(event.get("timestamp", ""))[:10],
                "Timestamp": event.get("timestamp", ""),
                "End Time": event.get("end_timestamp", ""),
                "Event Duration (seconds)": round(float(event.get("duration_seconds") or 0.0), 2),
                "Detection Confidence": (
                    None if event.get("confidence") is None else round(float(event["confidence"]), 4)
                ),
                "Review Status": event.get("review_status", ""),
                "Seat Number": event.get("seat_number", ""),
                "Tracking ID": event.get("tracking_id", ""),
                "Recording Filename": recording_name,
                "Attendance Status": roster_status.get(student_key, "Not available" if student_key else "Unidentified"),
                "Association": event.get("association_status", ""),
                "Teacher Confirmed": _teacher_confirmed(event),
            }
        )
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def _build_summary_metrics(session: dict[str, Any], summary: dict[str, Any]) -> pd.DataFrame:
    monitored = summary["monitored_duration_seconds"]
    rows = [
        ("Student Name", session.get("student_name", "")),
        ("Student ID", session.get("student_id", "")),
        ("Examination Name", session.get("exam_name", "")),
        ("Subject", session.get("subject") or "Not specified"),
        ("Examination Date", session.get("exam_date") or "Not available"),
        ("Session Status", status_label(session.get("status", ""))),
        ("Session Start Time", display_timestamp(session.get("started_at"))),
        ("Reading Time (minutes)", int(session.get("reading_time_minutes") or 0)),
        ("Reading Start Time", display_timestamp(session.get("reading_started_at"))),
        ("Reading End Time", display_timestamp(session.get("reading_ended_at"))),
        ("Monitoring Start Time", display_timestamp(session.get("monitoring_started_at"))),
        ("Session End Time", display_timestamp(session.get("ended_at"))),
        ("Planned Duration (minutes)", int(session.get("planned_duration_minutes") or 0)),
        (
            "Monitored Duration",
            "Not available" if monitored is None else f"{monitored:.1f} seconds",
        ),
        ("Total Monitoring Events", summary["total_events"]),
        ("Total Flagged Events", summary["total_events"]),
        ("Events Marked 'Requires Teacher Verification'", summary["events_requiring_verification"]),
        ("Events Marked 'Flagged for Review'", summary["events_flagged_for_review"]),
        ("Events Reviewed (Normal)", summary["events_reviewed_normal"]),
        ("Unresolved Events", summary["events_unresolved"]),
        ("Events with Recordings", summary["events_with_recordings"]),
        ("Events with Unconfirmed Student Identity", summary["events_unconfirmed_identity"]),
        ("Event Categories Triggered", summary["categories_with_events"]),
        ("Report Generated At", display_timestamp(now_iso())),
        (
            "Review Note",
            "All events are indicators for human review. No automatic cheating verdict is produced.",
        ),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _build_category_sheet(summary: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for category in summary["by_category"]:
        rows.append(
            {
                "Event Category": category["label"],
                "Description": category["description"],
                "Number of Events": category["count"],
                "Total Duration (seconds)": category["duration_seconds"],
                "Events Requiring Teacher Verification": category["verification_count"],
            }
        )
    rows.append(
        {
            "Event Category": "TOTAL",
            "Description": "All event categories",
            "Number of Events": summary["total_events"],
            "Total Duration (seconds)": round(
                sum(c["duration_seconds"] for c in summary["by_category"]), 2
            ),
            "Events Requiring Teacher Verification": summary["events_requiring_verification"],
        }
    )
    return pd.DataFrame(rows, columns=CATEGORY_COLUMNS)


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------

def _safe_filename_part(text: str, fallback: str, max_length: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_length].rstrip("._-") or fallback


def build_report_filename(session: dict[str, Any], output_dir: Path | str | None = None) -> Path:
    """Create a meaningful, unique .xlsx path inside the reports directory."""
    directory = Path(output_dir) if output_dir is not None else Path(config.REPORTS_DIR)
    exam_part = _safe_filename_part(session.get("exam_name", ""), "Exam", 36)
    id_part = _safe_filename_part(session.get("student_id", ""), "Student", 24)
    stamp_source = (
        parse_timestamp(session.get("started_at"))
        or parse_timestamp(session.get("created_at"))
        or datetime.now()
    )
    stamp = stamp_source.strftime("%Y%m%d-%H%M%S")
    base_name = f"ExamReport_{exam_part}_{id_part}_{stamp}"
    candidate = directory / f"{base_name}.xlsx"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{base_name}_{counter}.xlsx"
        counter += 1
    return candidate


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------

def _fill(color: str) -> PatternFill:
    return PatternFill("solid", fgColor=color)


def _style_title_rows(ws, title: str, section: str, last_column: int) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_column)
    cell = ws.cell(row=1, column=1, value=title)
    cell.font = Font(name=_FONT_NAME, size=14, bold=True, color="FFFFFF")
    cell.fill = _fill(_NAVY)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 28

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last_column)
    cell = ws.cell(row=2, column=1, value=section)
    cell.font = Font(name=_FONT_NAME, size=11, bold=True, color=_NAVY)
    cell.fill = _fill(_LIGHT_BLUE)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[2].height = 22
    ws.row_dimensions[3].height = 6


def _style_table(ws, header_row: int, last_row: int, last_column: int, center_columns: tuple[int, ...] = ()) -> None:
    for col in range(1, last_column + 1):
        cell = ws.cell(row=header_row, column=col)
        cell.font = Font(name=_FONT_NAME, size=10, bold=True, color="FFFFFF")
        cell.fill = _fill(_TEAL)
        cell.alignment = _CENTER
        cell.border = _BORDER
    ws.row_dimensions[header_row].height = 28

    for row in range(header_row + 1, last_row + 1):
        alt_fill = _fill(_ROW_ALT) if (row - header_row) % 2 == 0 else None
        for col in range(1, last_column + 1):
            cell = ws.cell(row=row, column=col)
            cell.font = Font(name=_FONT_NAME, size=10, color="1F2937")
            cell.border = _BORDER
            cell.alignment = _CENTER if col in center_columns else _TOP_LEFT
            if alt_fill is not None:
                cell.fill = alt_fill


def _set_widths(ws, widths: list[float]) -> None:
    for index, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(index)].width = width


def _finish_sheet(ws, last_row: int, last_column: int) -> None:
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = "1:4"
    ws.sheet_view.zoomScale = 100
    ws.auto_filter.ref = f"A4:{get_column_letter(last_column)}{max(4, last_row)}"


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_exam_report(
    session_id: int,
    db: Database,
    output_dir: Path | str | None = None,
) -> Path:
    """Write a complete Excel workbook for one session and return its path."""
    session = db.get_session(session_id)
    if session is None:
        raise ValueError(f"Examination session {session_id} was not found.")
    events = db.get_events(session_id)
    summary = compute_summary(session, events)

    directory = Path(output_dir) if output_dir is not None else Path(config.REPORTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = build_report_filename(session, directory)

    df_student = _build_student_sheet(session)
    df_events = _build_events_sheet(events, session)
    df_metrics = _build_summary_metrics(session, summary)
    df_categories = _build_category_sheet(summary)
    df_roster = _build_roster_sheet(session)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df_student.to_excel(writer, sheet_name=SHEET_STUDENT, startrow=3, index=False)
        df_events.to_excel(writer, sheet_name=SHEET_EVENTS, startrow=3, index=False)
        df_metrics.to_excel(writer, sheet_name=SHEET_SUMMARY, startrow=3, index=False)
        df_roster.to_excel(writer, sheet_name=SHEET_ROSTER, startrow=3, index=False)

        # The category table is written below the metrics table on Sheet 3.
        metrics_last_row = 4 + len(df_metrics)
        category_title_row = metrics_last_row + 2
        category_header_row = category_title_row + 1
        df_categories.to_excel(
            writer, sheet_name=SHEET_SUMMARY, startrow=category_header_row - 1, index=False
        )

    # ------------------------------------------------------------------ style
    wb = load_workbook(path)
    wb.properties.title = f"Examination Monitoring Report - {session.get('exam_name', '')}"
    wb.properties.subject = "AI-assisted examination monitoring report for teacher review"
    wb.properties.creator = APP_NAME
    wb.properties.keywords = "exam monitoring; teacher review; indicator only"

    # Sheet 1 - Student Information
    ws1 = wb[SHEET_STUDENT]
    _style_title_rows(ws1, APP_NAME, SHEET_STUDENT, 2)
    _style_table(ws1, 4, 4 + len(df_student), 2)
    _set_widths(ws1, [32, 82])
    for row in range(5, 5 + len(df_student)):
        ws1.row_dimensions[row].height = 22
        ws1.cell(row=row, column=1).font = Font(name=_FONT_NAME, size=10, bold=True, color=_NAVY)
    # Highlight the review note row.
    note_row = 5 + len(df_student) - 1
    ws1.cell(row=note_row, column=1).fill = _fill(_AMBER_FILL)
    ws1.cell(row=note_row, column=2).fill = _fill(_AMBER_FILL)
    ws1.cell(row=note_row, column=2).font = Font(name=_FONT_NAME, size=10, italic=True, color=_AMBER_FONT)
    ws1.row_dimensions[note_row].height = 42
    _finish_sheet(ws1, 4 + len(df_student), 2)

    # Sheet 2 - Monitoring Events
    ws2 = wb[SHEET_EVENTS]
    _style_title_rows(ws2, APP_NAME, f"{SHEET_EVENTS} - grouped indicators for teacher review", len(EVENT_COLUMNS))
    events_last_row = 4 + len(df_events)
    _style_table(ws2, 4, events_last_row, len(EVENT_COLUMNS), center_columns=(2, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16))
    _set_widths(ws2, [22, 16, 27, 58, 12, 20, 20, 15, 15, 30, 13, 12, 36, 34, 22, 16])
    ws2.freeze_panes = "A5"
    for row in range(5, events_last_row + 1):
        ws2.row_dimensions[row].height = 34
        duration_cell = ws2.cell(row=row, column=8)
        duration_cell.number_format = "0.0"
        confidence_cell = ws2.cell(row=row, column=9)
        confidence_cell.number_format = "0%"
        status_cell = ws2.cell(row=row, column=10)
        if status_cell.value == REVIEW_TEACHER:
            status_cell.fill = _fill(_RED_FILL)
            status_cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_RED_FONT)
        elif status_cell.value == REVIEW_FLAGGED:
            status_cell.fill = _fill(_AMBER_FILL)
            status_cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_AMBER_FONT)
        elif status_cell.value == REVIEW_NORMAL:
            status_cell.fill = _fill(_GREEN_FILL)
            status_cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_GREEN_FONT)
    if len(df_events) == 0:
        # Friendly note below the empty table.
        note_row = events_last_row + 2
        ws2.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=len(EVENT_COLUMNS))
        cell = ws2.cell(row=note_row, column=1, value="No monitoring events were recorded during this examination session.")
        cell.font = Font(name=_FONT_NAME, size=10, italic=True, color="4B5563")
        cell.alignment = Alignment(horizontal="left", vertical="center")
        _finish_sheet(ws2, events_last_row, len(EVENT_COLUMNS))
        ws2.auto_filter.ref = f"A4:{get_column_letter(len(EVENT_COLUMNS))}4"
    else:
        _finish_sheet(ws2, events_last_row, len(EVENT_COLUMNS))

    # Sheet 3 - Examination Summary
    ws3 = wb[SHEET_SUMMARY]
    _style_title_rows(ws3, APP_NAME, SHEET_SUMMARY, max(len(CATEGORY_COLUMNS), 2))
    metrics_last_row = 4 + len(df_metrics)
    _style_table(ws3, 4, metrics_last_row, 2)
    for row in range(5, metrics_last_row + 1):
        ws3.row_dimensions[row].height = 22
        ws3.cell(row=row, column=1).font = Font(name=_FONT_NAME, size=10, bold=True, color=_NAVY)
    note_row = 5 + len(df_metrics) - 1
    ws3.cell(row=note_row, column=1).fill = _fill(_AMBER_FILL)
    ws3.cell(row=note_row, column=2).fill = _fill(_AMBER_FILL)
    ws3.cell(row=note_row, column=2).font = Font(name=_FONT_NAME, size=10, italic=True, color=_AMBER_FONT)
    ws3.row_dimensions[note_row].height = 34

    ws3.merge_cells(
        start_row=category_title_row, start_column=1,
        end_row=category_title_row, end_column=len(CATEGORY_COLUMNS),
    )
    section_cell = ws3.cell(row=category_title_row, column=1, value="Events Grouped by Category")
    section_cell.font = Font(name=_FONT_NAME, size=11, bold=True, color=_NAVY)
    section_cell.fill = _fill(_LIGHT_BLUE)
    section_cell.alignment = Alignment(horizontal="left", vertical="center")
    ws3.row_dimensions[category_title_row].height = 22

    category_last_row = category_header_row + len(df_categories)
    _style_table(
        ws3, category_header_row, category_last_row, len(CATEGORY_COLUMNS),
        center_columns=(3, 4, 5),
    )
    for row in range(category_header_row + 1, category_last_row + 1):
        ws3.row_dimensions[row].height = 32 if row < category_last_row else 22
        ws3.cell(row=row, column=4).number_format = "0.0"
    total_row = category_last_row
    for col in range(1, len(CATEGORY_COLUMNS) + 1):
        cell = ws3.cell(row=total_row, column=col)
        cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_NAVY)
        cell.fill = _fill(_LIGHT_BLUE)
    _set_widths(ws3, [48, 64, 16, 20, 34])
    ws3.freeze_panes = "A5"
    _finish_sheet(ws3, category_last_row, len(CATEGORY_COLUMNS))

    # Sheet 4 - Student Roster
    ws4 = wb[SHEET_ROSTER]
    _style_title_rows(ws4, APP_NAME, f"{SHEET_ROSTER} - attendance, seats, and teacher confirmation", len(ROSTER_COLUMNS))
    roster_last_row = 4 + len(df_roster)
    _style_table(ws4, 4, roster_last_row, len(ROSTER_COLUMNS), center_columns=(1, 3, 5))
    _set_widths(ws4, [16, 26, 20, 26, 12, 22, 52])
    ws4.freeze_panes = "A5"
    for row in range(5, roster_last_row + 1):
        ws4.row_dimensions[row].height = 26
        status_cell = ws4.cell(row=row, column=3)
        if status_cell.value == "Present":
            status_cell.fill = _fill(_GREEN_FILL)
            status_cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_GREEN_FONT)
        elif status_cell.value == "Unconfirmed":
            status_cell.fill = _fill(_AMBER_FILL)
            status_cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_AMBER_FONT)
        elif status_cell.value == "Absent":
            status_cell.fill = _fill(_RED_FILL)
            status_cell.font = Font(name=_FONT_NAME, size=10, bold=True, color=_RED_FONT)
    if len(df_roster) == 0:
        note_row = roster_last_row + 2
        ws4.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=len(ROSTER_COLUMNS))
        cell = ws4.cell(row=note_row, column=1, value="No student roster was stored for this session.")
        cell.font = Font(name=_FONT_NAME, size=10, italic=True, color="4B5563")
        cell.alignment = Alignment(horizontal="left", vertical="center")
    _finish_sheet(ws4, roster_last_row, len(ROSTER_COLUMNS))

    wb.active = 0
    wb.save(path)
    wb.close()
    logger.info("Excel report saved: %s", path)
    return path
