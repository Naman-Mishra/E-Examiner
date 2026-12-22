"""Tests for the eExaminer three-phase workflow, attendance tracking, overlays, and report changes."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from config import (
    EVENT_MOBILE_PHONE,
    REVIEW_NORMAL,
    REVIEW_TEACHER,
    AppSettings,
)
from database.database import Database
from detection.object_detection import ObjectFrameResult
from integration.face_identity import FaceMatch
from monitoring.attendance_tracker import (
    STATUS_ABSENT,
    STATUS_PRESENT,
    STATUS_UNCONFIRMED,
    AttendanceTracker,
)
from monitoring.classroom_map import ClassroomMap
from monitoring.event_manager import EventManager
from monitoring.monitoring_engine import MonitoringEngine
from reports.excel_exporter import (
    EVENT_COLUMNS,
    ROSTER_COLUMNS,
    SHEET_EVENTS,
    SHEET_ROSTER,
    SHEET_STUDENT,
    export_exam_report,
)

DEMO_ROSTER = [
    {"student_id": "S001", "name": "Asha Verma", "attendance_status": "Not marked", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1"},
    {"student_id": "S002", "name": "Ravi Kumar", "attendance_status": "Not marked", "seat_id": "R1C2", "seat_label": "Row 1, Seat 2"},
]


def _face(student_id: str, distance: float, matched: bool = True) -> FaceMatch:
    confidence = max(0.0, min(1.0, 1.0 - distance))
    return FaceMatch(
        bbox=(100, 100, 150, 150),
        student_id=student_id,
        distance=distance,
        confidence=confidence,
        matched=matched,
    )


# --------------------------------------------------------------------------- attendance tracker
def test_attendance_tracker_auto_marks_present_only_on_confident_match() -> None:
    tracker = AttendanceTracker(DEMO_ROSTER, threshold=0.40)
    initial = tracker.snapshot()
    assert initial["counts"] == {"registered": 2, "present": 0, "absent": 2, "unconfirmed": 0}

    # A single weak match marks the student unconfirmed, never present.
    snap = tracker.observe_faces(1.0, [_face("S001", distance=0.35)])
    by_id = {e["student_id"]: e for e in snap["entries"]}
    assert by_id["S001"]["status"] == STATUS_UNCONFIRMED
    assert snap["counts"]["present"] == 0 and snap["counts"]["unconfirmed"] == 1

    # A second consistent match confirms the student present.
    snap = tracker.observe_faces(1.5, [_face("S001", distance=0.35)])
    by_id = {e["student_id"]: e for e in snap["entries"]}
    assert by_id["S001"]["status"] == STATUS_PRESENT
    assert by_id["S001"]["source"] == "Face recognition"
    assert snap["counts"]["present"] == 1

    # A strong single match (confidence >= 0.80 and distance <= 0.24) confirms at once.
    snap = tracker.observe_faces(2.0, [_face("S002", distance=0.10)])
    by_id = {e["student_id"]: e for e in snap["entries"]}
    assert by_id["S002"]["status"] == STATUS_PRESENT
    assert snap["counts"]["present"] == 2

    # Unmatched faces are counted but never change attendance.
    snap = tracker.observe_faces(2.5, [_face(None, distance=0.80, matched=False)])
    assert snap["unknown_faces"] == 1
    assert snap["counts"]["present"] == 2


def test_attendance_tracker_teacher_correction_duplicates_and_seats() -> None:
    roster = DEMO_ROSTER + [
        {"student_id": "s001", "name": "Duplicate Asha", "seat_id": "R9C9", "seat_label": "Wrong seat"},
        {"student_id": "S003", "name": "Meera Nair", "attendance_status": "Present on 2026-12-22", "seat_id": "R1C3", "seat_label": "Row 1, Seat 3"},
    ]
    tracker = AttendanceTracker(roster)
    snap = tracker.snapshot()
    # Duplicate student IDs are merged, never listed twice.
    ids = [e["student_id"] for e in snap["entries"]]
    assert sorted(ids) == ["S001", "S002", "S003"]
    by_id = {e["student_id"]: e for e in snap["entries"]}
    assert by_id["S001"]["seat_id"] == "R1C1"
    # An existing Attendify "present" record is kept with its source.
    assert by_id["S003"]["status"] == STATUS_PRESENT
    assert by_id["S003"]["source"] == "Attendify record"

    assert tracker.mark_present("S002") is True
    assert tracker.mark_absent("S003") is True
    assert tracker.set_status("S001", STATUS_UNCONFIRMED, "Teacher", "Check this face") is True
    snap = tracker.snapshot()
    by_id = {e["student_id"]: e for e in snap["entries"]}
    assert by_id["S002"]["status"] == STATUS_PRESENT and by_id["S002"]["source"] == "Teacher confirmation"
    assert by_id["S003"]["status"] == STATUS_ABSENT and by_id["S003"]["source"] == "Teacher correction"
    assert by_id["S001"]["status"] == STATUS_UNCONFIRMED
    # Teacher-marked present is not overwritten by a later weak face match.
    tracker.observe_faces(1.0, [_face("S002", distance=0.35)])
    assert {e["student_id"]: e for e in tracker.entries()}["S002"]["source"] == "Teacher confirmation"
    occupancy = snap["seat_occupancy"]
    assert occupancy["assigned"] == 3 and occupancy["occupied"] == 1
    with pytest.raises(ValueError):
        tracker.set_status("S001", "Cheating", "Teacher")


# --------------------------------------------------------------------------- database
def test_database_phase_fields_and_roster_update(tmp_path: Path) -> None:
    db = Database(tmp_path / "phases.db")
    session_id = db.create_session(
        "CLASSROOM", "Classroom session", "Maths Final", 180, subject="Mathematics",
        reading_time_minutes=15, exam_date="2026-12-22", classroom=True, roster=DEMO_ROSTER,
    )
    session = db.get_session(session_id)
    assert session["subject"] == "Mathematics"
    assert session["reading_time_minutes"] == 15
    assert session["exam_date"] == "2026-12-22"
    assert session["status"] == "initializing"

    started = db.mark_session_started(session_id, status="attendance")
    assert started and db.get_session(session_id)["status"] == "attendance"
    assert db.update_session_fields(
        session_id, status="reading", reading_started_at="2026-12-22 09:00:00"
    ) is True
    assert db.update_session_fields(
        session_id, reading_ended_at="2026-12-22 09:15:00", status="awaiting_monitoring"
    ) is True
    assert db.update_session_fields(
        session_id, monitoring_started_at="2026-12-22 09:15:30", status="monitoring"
    ) is True
    session = db.get_session(session_id)
    assert session["reading_started_at"] == "2026-12-22 09:00:00"
    assert session["reading_ended_at"] == "2026-12-22 09:15:00"
    assert session["monitoring_started_at"] == "2026-12-22 09:15:30"
    assert session["status"] == "monitoring"
    with pytest.raises(ValueError):
        db.update_session_fields(session_id, student_id="HACK")

    tracker = AttendanceTracker(session["roster"])
    tracker.mark_present("S001")
    entries = tracker.entries()
    assert db.update_session_roster(session_id, entries, tracker.summary_text()) is True
    saved = db.get_session(session_id)
    assert len(saved["roster"]) == 2
    assert saved["attendance_status"].startswith("1 present of 2 registered")


# --------------------------------------------------------------------------- Excel report
def test_excel_report_roster_sheet_subject_reading_and_teacher_confirmed(tmp_path: Path) -> None:
    db = Database(tmp_path / "report.db")
    roster = [
        {"student_id": "S001", "name": "Asha Verma", "status": "Present", "source": "Face recognition", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1", "note": "Auto-confirmed by a confident face match."},
        {"student_id": "S002", "name": "Ravi Kumar", "status": "Unconfirmed", "source": "Face recognition (weak)", "seat_id": "R1C2", "seat_label": "Row 1, Seat 2", "note": "Teacher confirmation needed."},
    ]
    session_id = db.create_session(
        "CLASSROOM", "Classroom session (2 students)", "Maths Final", 180,
        settings={}, started_at="2026-12-22 09:00:00", status="completed",
        subject="Mathematics", reading_time_minutes=15, exam_date="2026-12-22",
        seat_number="R1C1, R1C2", attendance_status="1 present of 2 registered",
        attendance_source="sqlite: attendance.db", roster=roster, classroom=True,
    )
    db.update_session_fields(
        session_id, reading_started_at="2026-12-22 09:00:00",
        reading_ended_at="2026-12-22 09:15:00", monitoring_started_at="2026-12-22 09:15:30",
    )
    db.end_session(session_id, "2026-12-22 10:16:10", "completed")
    unconfirmed_id = db.add_event(
        {
            "session_id": session_id, "student_id": "", "student_name": "Unidentified student",
            "exam_name": "Maths Final", "event_type": EVENT_MOBILE_PHONE,
            "event_detail": "Visible phone in seat R1C2.", "event_date": "2026-12-22",
            "timestamp": "2026-12-22 09:40:00", "end_timestamp": "2026-12-22 09:40:05",
            "duration_seconds": 5.0, "confidence": 0.9, "review_status": REVIEW_TEACHER,
            "seat_number": "R1C2", "tracking_id": "3", "association_status": "unidentified",
        }
    )
    confirmed_id = db.add_event(
        {
            "session_id": session_id, "student_id": "S001", "student_name": "Asha Verma",
            "exam_name": "Maths Final", "event_type": EVENT_MOBILE_PHONE,
            "event_detail": "Visible phone in seat R1C1.", "event_date": "2026-12-22",
            "timestamp": "2026-12-22 09:42:00", "end_timestamp": "2026-12-22 09:42:04",
            "duration_seconds": 4.0, "confidence": 0.86, "review_status": REVIEW_TEACHER,
            "seat_number": "R1C1", "tracking_id": "4", "association_status": "face_recognition",
        }
    )
    db.update_event_identity(unconfirmed_id, "S002", "Ravi Kumar", "R1C2", confirmed_by_teacher=True)
    db.update_event_review_status(confirmed_id, REVIEW_NORMAL)

    path = export_exam_report(session_id, db, output_dir=tmp_path / "reports")
    wb = load_workbook(path)
    try:
        assert wb.properties.creator == "eExaminer"
        assert SHEET_ROSTER in wb.sheetnames
        # Student Information sheet has the new examination fields.
        ws1 = wb[SHEET_STUDENT]
        fields = {
            ws1.cell(row=row, column=1).value: ws1.cell(row=row, column=2).value
            for row in range(5, ws1.max_row + 1)
            if ws1.cell(row=row, column=1).value
        }
        assert fields["Subject"] == "Mathematics"
        assert fields["Reading Time (minutes)"] == 15
        assert "09:00:00" in fields["Reading Start Time"]
        assert "09:15:00" in fields["Reading End Time"]
        assert "09:15:30" in fields["Monitoring Start Time"]
        # Monitored duration uses the monitoring start when present: 09:15:30 -> 10:16:10 = 3640 s.
        assert fields["Monitored Duration"] == "3640.0 seconds"

        # Events sheet appends the Teacher Confirmed column without changing old positions.
        ws2 = wb[SHEET_EVENTS]
        headers = [ws2.cell(row=4, column=c).value for c in range(1, len(EVENT_COLUMNS) + 1)]
        assert headers == EVENT_COLUMNS
        assert EVENT_COLUMNS[-1] == "Teacher Confirmed"
        rows = [row for row in ws2.iter_rows(min_row=5, values_only=True) if row[0] is not None]
        assert len(rows) == 2
        assert rows[0][15] == "Yes" and rows[1][15] == "Yes"

        # Student Roster sheet lists attendance, seat, and source per student.
        ws4 = wb[SHEET_ROSTER]
        roster_headers = [ws4.cell(row=4, column=c).value for c in range(1, len(ROSTER_COLUMNS) + 1)]
        assert roster_headers == ROSTER_COLUMNS
        roster_rows = {
            row[0]: row for row in ws4.iter_rows(min_row=5, values_only=True) if row[0] is not None
        }
        assert set(roster_rows) == {"S001", "S002"}
        assert roster_rows["S001"][2] == "Present"
        assert roster_rows["S002"][2] == "Unconfirmed"
        assert roster_rows["S002"][5] == "Row 1, Seat 2"
    finally:
        wb.close()


# --------------------------------------------------------------------------- class name

def test_classroom_map_class_name_and_whole_class_engine_mode(tmp_path: Path) -> None:
    from monitoring.classroom_map import ClassroomMap, load_classroom_map, save_classroom_map
    from monitoring.monitoring_controller import MonitoringController

    classroom = ClassroomMap()
    classroom.class_name = "Class 10-A"
    classroom.generate_grid(1, 2)
    path = save_classroom_map(classroom, tmp_path / "map.json")
    loaded = load_classroom_map(path)
    assert loaded.class_name == "Class 10-A"
    assert loaded.seat_ids == ["R1C1", "R1C2"]
    state = MonitoringController._attendance_seating_state({"assigned": 0, "occupied": 0})
    assert state["level"] == "neutral"
    assert "Whole class view" in state["value"]


# --------------------------------------------------------------------------- overlays
class _RecorderStub:
    def recording_state(self, now: float) -> dict[str, str]:
        return {"level": "neutral", "value": "REC", "detail": ""}


def test_overlay_defaults_hide_seat_grid_and_options_control_annotations() -> None:
    engine = object.__new__(MonitoringEngine)
    classroom = ClassroomMap()
    classroom.generate_grid(1, 2)
    engine.classroom = classroom
    engine.recorder = _RecorderStub()
    engine.overlay = MonitoringEngine._overlay_from_settings(AppSettings())
    # Defaults: no permanent seat grid.
    assert engine.overlay["show_seat_regions"] is False
    assert engine.overlay["show_skeletons"] is True

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    objects = ObjectFrameResult()
    engine.overlay = {
        "show_skeletons": False, "show_boxes": False, "show_identity_labels": False,
        "show_seat_regions": False, "show_phone_boxes": False, "show_hud": False,
    }
    clean = engine._annotate(frame, [], {}, {}, objects, {}, 0.0, 30.0)
    assert np.array_equal(clean, frame)

    engine.overlay["show_seat_regions"] = True
    with_seats = engine._annotate(frame, [], {}, {}, objects, {}, 0.0, 30.0)
    assert not np.array_equal(with_seats, frame)

    engine.set_overlay({"show_seat_regions": False, "show_hud": True, "unknown_key": True})
    assert engine.overlay["show_seat_regions"] is False
    assert engine.overlay["show_hud"] is True
    assert "unknown_key" not in engine.overlay
    hud_only = engine._annotate(frame, [], {}, {}, objects, {}, 0.0, 30.0)
    assert not np.array_equal(hud_only, frame)


# --------------------------------------------------------------------------- controller workflow
class _FakeFace:
    available = True
    error = ""

    def detect(self, frame):
        return []


class _FakeCap:
    def __init__(self) -> None:
        self.released = False

    def read(self):
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


class _FakeEngine:
    """Records when monitoring actually processes frames."""

    process_calls: list[float] = []
    attendance_calls: list[float] = []
    instances: list["_FakeEngine"] = []

    def __init__(self, db, session_id, settings=None, **kwargs) -> None:
        self.db = db
        self.session_id = session_id
        self.settings = settings or AppSettings()
        self.classroom = kwargs.get("classroom_map") or ClassroomMap()
        self.face_available = True
        self.face_error = ""
        self.object_available = True
        self.object_error = ""
        self.face_engine = _FakeFace()
        self.overlay = MonitoringEngine._overlay_from_settings(self.settings)
        self.event_manager = EventManager(db, session_id, cooldown_seconds=5.0)
        self.shutdown_called = False
        _FakeEngine.instances.append(self)

    def set_overlay(self, options) -> None:
        for key, value in (options or {}).items():
            if key in self.overlay:
                self.overlay[key] = bool(value)

    def detect_faces(self, frame):
        return []

    def annotate_attendance(self, frame, faces, statuses, fps=0.0):
        _FakeEngine.attendance_calls.append(fps)
        return frame

    def process_frame(self, now, frame, frame_index, fps=0.0):
        _FakeEngine.process_calls.append(now)
        return {
            "frame": frame, "fps": fps, "events": self.event_manager.get_events(),
            "total_events": self.event_manager.get_event_count(),
            "students": {"level": "ok", "value": "1 student visible", "detail": ""},
            "seating": {"level": "ok", "value": "1/1 seat", "detail": ""},
            "posture": {"level": "ok", "value": "Posture normal", "detail": ""},
            "hands": {"level": "ok", "value": "Hands normal", "detail": ""},
            "phone": {"level": "ok", "value": "No phone", "detail": ""},
            "recording": {"level": "ok", "value": "Buffering", "detail": ""},
            "people_count": 1, "recognized_count": 1, "unidentified_count": 0,
            "conflict_count": 0, "insufficient_coverage_count": 0,
            "seat_occupancy": {"R1C1": 1},
        }

    def shutdown(self, now) -> None:
        self.shutdown_called = True
        self.event_manager.finalize(now)


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def _make_controller(tmp_path: Path, monkeypatch, reading_minutes: int = 0):
    from monitoring import monitoring_controller as mc

    _FakeEngine.process_calls = []
    _FakeEngine.attendance_calls = []
    _FakeEngine.instances = []
    caps: list[_FakeCap] = []

    def fake_open_camera(*args, **kwargs):
        cap = _FakeCap()
        caps.append(cap)
        return cap

    monkeypatch.setattr(mc, "open_camera", fake_open_camera)
    monkeypatch.setattr(mc, "MonitoringEngine", _FakeEngine)
    db = Database(tmp_path / "workflow.db")
    session_id = db.create_session(
        "CLASSROOM", "Classroom session (2 students)", "Maths Final", 5,
        settings=AppSettings().to_dict(), status="initializing", subject="Mathematics",
        reading_time_minutes=reading_minutes, exam_date="2026-12-22",
        roster=DEMO_ROSTER, classroom=True,
    )
    controller = mc.MonitoringController(
        db, session_id, AppSettings(),
        classroom_map=None, recordings_dir=tmp_path / "recordings",
    )
    return db, session_id, controller, caps


def test_controller_enforces_attendance_reading_and_monitoring_gate(tmp_path: Path, monkeypatch) -> None:
    db, session_id, controller, caps = _make_controller(tmp_path, monkeypatch, reading_minutes=0)
    assert controller.pause() is False and controller.start_reading() is False
    controller.start()
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "attendance")

    snap = controller.get_snapshot()
    assert snap["attendance_counts"]["registered"] == 2
    assert len(snap["attendance_roster"]) == 2
    assert snap["camera_connected"] is True
    assert db.get_session(session_id)["status"] == "attendance"
    assert controller.pause() is False  # cannot pause before monitoring
    # Attendance phase never runs the monitoring engine or event detection.
    time.sleep(0.15)
    assert _FakeEngine.process_calls == []

    # Teacher confirmation in the attendance phase updates the roster and database.
    assert controller.confirm_attendance("S001", True) is True
    snap = controller.get_snapshot()
    assert snap["attendance_counts"]["present"] == 1
    saved_roster = {item["student_id"]: item for item in db.get_session(session_id)["roster"]}
    assert saved_roster["S001"]["status"] == "Present"
    assert controller.set_overlay({"show_seat_regions": True})["show_seat_regions"] is True
    assert _FakeEngine.instances[0].overlay["show_seat_regions"] is True

    # Phase 2: Start Examination starts reading time; monitoring stays off.
    assert controller.start_reading() is True
    assert controller.start_reading() is False  # cannot restart reading
    assert _wait_for(lambda: controller.get_snapshot()["phase"] in ("reading", "awaiting_monitoring"))
    # reading time is 0 minutes, so it moves to awaiting_monitoring and waits for the teacher.
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "awaiting_monitoring")
    snap = controller.get_snapshot()
    assert snap["awaiting_confirmation"] is True
    assert snap["reading_remaining_seconds"] == 0.0
    time.sleep(0.15)
    assert _FakeEngine.process_calls == []  # no misconduct monitoring during reading/waiting
    session = db.get_session(session_id)
    assert session["reading_started_at"] and session["reading_ended_at"]
    assert session["monitoring_started_at"] is None
    assert session["status"] == "awaiting_monitoring"

    # Phase 3: monitoring starts only when the teacher confirms.
    assert controller.start_monitoring() is True
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "monitoring")
    assert _wait_for(lambda: len(_FakeEngine.process_calls) > 0)
    session = db.get_session(session_id)
    assert session["monitoring_started_at"] and session["status"] == "monitoring"
    snap = controller.get_snapshot()
    assert snap["monitoring_active"] is True

    # Pause freezes processing and the examination timer; resume continues.
    assert controller.pause() is True
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "paused")
    calls_at_pause = len(_FakeEngine.process_calls)
    time.sleep(0.2)
    assert len(_FakeEngine.process_calls) == calls_at_pause
    assert db.get_session(session_id)["status"] == "paused"
    assert controller.resume() is True
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "monitoring")
    assert _wait_for(lambda: len(_FakeEngine.process_calls) > calls_at_pause)

    assert controller.stop(timeout=10.0) is True
    snap = controller.get_snapshot()
    assert snap["phase"] == "ended"
    assert _FakeEngine.instances[0].shutdown_called is True
    assert caps[0].released is True
    session = db.get_session(session_id)
    assert session["status"] == "completed"
    assert session["ended_at"]


def test_controller_reading_timer_waits_for_teacher_confirmation(tmp_path: Path, monkeypatch) -> None:
    db, session_id, controller, _caps = _make_controller(tmp_path, monkeypatch, reading_minutes=1)
    controller.start()
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "attendance")
    assert controller.start_reading() is True
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "reading")
    snap = controller.get_snapshot()
    assert 0.0 < snap["reading_remaining_seconds"] <= 60.0
    assert snap["reading_active"] is True
    assert snap["exam_remaining_seconds"] == 300.0  # exam timer has not started
    time.sleep(0.15)
    assert _FakeEngine.process_calls == []
    # Teacher can start monitoring straight from the reading phase if needed.
    assert controller.start_monitoring() is True
    assert _wait_for(lambda: controller.get_snapshot()["phase"] == "monitoring")
    assert controller.stop(timeout=10.0) is True
    session = db.get_session(session_id)
    assert session["reading_started_at"] and session["reading_ended_at"]
    assert session["monitoring_started_at"]
