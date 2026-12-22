"""Generate a demonstration Excel report for a classroom session with simulated data.

The demo session is written to a temporary database, so it does not mix with real
student records. The finished workbook is saved in ``generated_reports``.

Usage (from the project folder):
    python scripts/generate_sample_report.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402
from config import (  # noqa: E402
    EVENT_INSUFFICIENT_VISIBILITY,
    EVENT_MOBILE_PHONE,
    EVENT_MULTIPLE_PEOPLE,
    EVENT_REPEATED_HAND_MOVEMENT,
    EVENT_REPEATED_SIDEWAYS_HEAD,
    EVENT_SUSTAINED_DOWNWARD_HEAD,
    EVENT_UNCERTAIN_ASSOCIATION,
    REVIEW_FLAGGED,
    REVIEW_NORMAL,
    REVIEW_TEACHER,
    AppSettings,
)
from database.database import Database  # noqa: E402
from reports.excel_exporter import compute_summary, export_exam_report  # noqa: E402

DEMO_START = "2026-12-18 10:00:00"
DEMO_END = "2026-12-18 10:58:42"


def generate_sample_report(output_dir: Path | str | None = None) -> Path:
    config.ensure_directories()
    destination = Path(output_dir) if output_dir is not None else config.REPORTS_DIR
    destination.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sem_demo_") as tmp:
        db = Database(Path(tmp) / "demo.db")
        roster = [
            {"student_id": "STU-2026-014", "name": "Ananya Sharma", "attendance_status": "Present", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1"},
            {"student_id": "STU-2026-015", "name": "Rohan Mehta", "attendance_status": "Present", "seat_id": "R1C2", "seat_label": "Row 1, Seat 2"},
            {"student_id": "STU-2026-016", "name": "Isha Kapoor", "attendance_status": "Present", "seat_id": "R1C3", "seat_label": "Row 1, Seat 3"},
        ]
        for item in roster:
            db.upsert_student(item["student_id"], item["name"])

        session_id = db.create_session(
            student_id="CLASSROOM",
            student_name="Classroom session (3 students)",
            exam_name="Mathematics Final",
            planned_duration_minutes=60,
            settings=AppSettings().to_dict(),
            started_at=DEMO_START,
            status="active",
            seat_number="R1C1, R1C2, R1C3",
            attendance_status="3 present of 3 students (2026-12-18)",
            attendance_source="sqlite: attendance.db",
            roster=roster,
            classroom=True,
        )

        demo_events = [
            {
                "event_type": EVENT_MOBILE_PHONE, "student_id": "STU-2026-014", "student_name": "Ananya Sharma",
                "timestamp": "2026-12-18 10:07:00", "end_timestamp": "2026-12-18 10:07:11",
                "duration_seconds": 11.0, "confidence": 0.86, "review_status": REVIEW_TEACHER,
                "event_detail": "Visible mobile phone detected (confidence 86%) in seat R1C1. Only visible objects are reported; objects hidden under a desk cannot be detected.",
                "seat_number": "R1C1", "tracking_id": "4", "association_status": "face_recognition",
            },
            {
                "event_type": EVENT_MULTIPLE_PEOPLE, "student_id": "STU-2026-015", "student_name": "Rohan Mehta",
                "timestamp": "2026-12-18 10:15:05", "end_timestamp": "2026-12-18 10:15:14",
                "duration_seconds": 9.0, "confidence": 0.80, "review_status": REVIEW_TEACHER,
                "event_detail": "2 people detected in seat R1C2 (Row 1, Seat 2). Teacher must confirm identities.",
                "seat_number": "R1C2", "tracking_id": "", "association_status": "seat_assignment",
            },
            {
                "event_type": EVENT_SUSTAINED_DOWNWARD_HEAD, "student_id": "", "student_name": "Unidentified student",
                "timestamp": "2026-12-18 10:25:00", "end_timestamp": "2026-12-18 10:25:07",
                "duration_seconds": 7.0, "confidence": 0.79, "review_status": REVIEW_TEACHER,
                "event_detail": "Sustained downward head position (7.0 s). Identity not confirmed by face recognition.",
                "seat_number": "R1C2", "tracking_id": "7", "association_status": "unidentified",
            },
            {
                "event_type": EVENT_REPEATED_SIDEWAYS_HEAD, "student_id": "STU-2026-014", "student_name": "Ananya Sharma",
                "timestamp": "2026-12-18 10:33:00", "end_timestamp": "2026-12-18 10:33:09",
                "duration_seconds": 9.0, "confidence": 0.82, "review_status": REVIEW_FLAGGED,
                "event_detail": "Repeated sideways head movement: repeated 3 times within 20 s.",
                "seat_number": "R1C1", "tracking_id": "4", "association_status": "face_recognition",
            },
            {
                "event_type": EVENT_UNCERTAIN_ASSOCIATION, "student_id": "", "student_name": "Unidentified student",
                "timestamp": "2026-12-18 10:39:10", "end_timestamp": "2026-12-18 10:39:16",
                "duration_seconds": 6.0, "confidence": 0.74, "review_status": REVIEW_TEACHER,
                "event_detail": "Face match disagrees with the seat's assigned student. Teacher confirmation needed.",
                "seat_number": "R1C3", "tracking_id": "9", "association_status": "conflict",
            },
            {
                "event_type": EVENT_REPEATED_HAND_MOVEMENT, "student_id": "STU-2026-016", "student_name": "Isha Kapoor",
                "timestamp": "2026-12-18 10:44:20", "end_timestamp": "2026-12-18 10:44:26",
                "duration_seconds": 6.0, "confidence": 0.77, "review_status": REVIEW_NORMAL,
                "event_detail": "Repeated visible hand raises (visible wrists only). Reviewed by teacher: normal stretching.",
                "seat_number": "R1C3", "tracking_id": "9", "association_status": "face_recognition",
            },
            {
                "event_type": EVENT_INSUFFICIENT_VISIBILITY, "student_id": "STU-2026-015", "student_name": "Rohan Mehta",
                "timestamp": "2026-12-18 10:50:00", "end_timestamp": "2026-12-18 10:50:05",
                "duration_seconds": 5.0, "confidence": None, "review_status": REVIEW_FLAGGED,
                "event_detail": "Insufficient visual coverage: only 44% of upper-body landmarks are clear.",
                "seat_number": "R1C2", "tracking_id": "7", "association_status": "face_recognition",
            },
        ]
        for event in demo_events:
            event.update(
                {
                    "session_id": session_id,
                    "exam_name": "Mathematics Final",
                    "event_date": event["timestamp"][:10],
                }
            )
            db.add_event(event)

        db.end_session(session_id, ended_at=DEMO_END, status="completed")

        export_dir = Path(tmp) / "report"
        export_dir.mkdir(parents=True, exist_ok=True)
        path = export_exam_report(session_id, db, output_dir=export_dir)
        final_path = destination / "ExamReport_Mathematics_Final_CLASSROOM_20261218-100000.xlsx"
        shutil.copyfile(path, final_path)
        session = db.get_session(session_id)
        events = db.get_events(session_id)
        summary = compute_summary(session, events)
        print(f"Sample report: {final_path}")
        print(
            f"Events: {summary['total_events']} total | "
            f"{summary['events_requiring_verification']} require teacher verification | "
            f"{summary['events_flagged_for_review']} flagged for review | "
            f"{summary['events_reviewed_normal']} reviewed normal | "
            f"{summary['events_unconfirmed_identity']} with unconfirmed identity"
        )
        return final_path


def main() -> int:
    try:
        generate_sample_report()
    except Exception as exc:
        print(f"Could not generate the sample report: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
