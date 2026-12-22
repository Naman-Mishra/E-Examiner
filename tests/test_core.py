"""Automated checks for settings, database, event grouping, trackers, detectors, and Excel export."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from config import (
    DEFAULT_EVENT_RULES,
    EVENT_FACE_NOT_DETECTED,
    EVENT_MOBILE_PHONE,
    EVENT_MULTIPLE_FACES,
    EVENT_REPEATED_HEAD_MOVEMENT,
    EVENT_SUSTAINED_GAZE_DEVIATION,
    EVENT_TYPES,
    REVIEW_FLAGGED,
    REVIEW_TEACHER,
    AppSettings,
    GazeThresholds,
    HeadThresholds,
    gaze_thresholds_for,
    head_thresholds_for,
    load_settings,
    save_settings,
)
from database.database import Database
from detection.face_detection import FaceBox, FaceDetectionResult, FaceDetector
from detection.gaze_estimation import GazeDeviationTracker, GazeEstimator, GazeResult
from detection.head_pose import (
    HeadMovementTracker,
    HeadPoseEstimator,
    HeadPoseResult,
)
from detection.multiple_face_detection import MultipleFaceDetector
from detection.phone_detection import PhoneDetector
from monitoring.event_manager import EventManager, EventSignal
from reports.excel_exporter import (
    CATEGORY_COLUMNS,
    EVENT_COLUMNS,
    SHEET_EVENTS,
    SHEET_STUDENT,
    SHEET_SUMMARY,
    SHEET_NAMES,
    export_exam_report,
)

DEMO_START = "2026-01-10 09:00:00"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_manager(tmp_path: Path, cooldown: float = 10.0):
    db = Database(tmp_path / "test.db")
    db.upsert_student("STU-001", "Ananya Sharma")
    session_id = db.create_session(
        "STU-001", "Ananya Sharma", "Math Final", 60, settings={}, started_at=DEMO_START, status="active"
    )
    manager = EventManager(
        db,
        session_id,
        cooldown_seconds=cooldown,
        clock=lambda: datetime(2026, 1, 10, 9, 0, 0),
    )
    return db, session_id, manager


def make_signals(active_type: str | None = None, confidence=None, detail: str = "") -> dict[str, EventSignal]:
    signals = {etype: EventSignal(active=False) for etype in EVENT_TYPES}
    if active_type is not None:
        signals[active_type] = EventSignal(active=True, confidence=confidence, detail=detail)
    return signals


def run(
    manager: EventManager,
    start: float,
    end: float,
    step: float = 0.1,
    active_type: str | None = None,
    confidence=None,
    detail: str = "",
) -> None:
    t = start
    while t <= end + 1e-9:
        manager.update(make_signals(active_type, confidence, detail), round(t, 6))
        t += step


# ---------------------------------------------------------------------------
# Settings and database
# ---------------------------------------------------------------------------

def test_settings_clamp_and_roundtrip(tmp_path: Path) -> None:
    raw = AppSettings(
        phone_confidence_threshold=2.0,
        head_sensitivity=-3.0,
        gaze_sensitivity=5.0,
        event_cooldown_seconds=1.0,
        camera_index=99,
    ).clamped()
    assert raw.phone_confidence_threshold == 0.90
    assert raw.head_sensitivity == 0.10
    assert raw.gaze_sensitivity == 1.00
    assert raw.event_cooldown_seconds == 5.0
    assert raw.camera_index == 9
    path = tmp_path / "settings.json"
    saved = save_settings(raw, path)
    loaded = load_settings(path)
    assert loaded == saved
    # Damaged files fall back to defaults instead of crashing.
    path.write_text("not-json", encoding="utf-8")
    assert load_settings(path) == AppSettings()


def test_sensitivity_mapping_is_monotonic() -> None:
    low, high = head_thresholds_for(0.1), head_thresholds_for(1.0)
    assert high.yaw_degrees < low.yaw_degrees
    assert high.pitch_degrees < low.pitch_degrees
    assert high.sustained_seconds < low.sustained_seconds
    assert high.min_episode_seconds < low.min_episode_seconds
    glow, ghigh = gaze_thresholds_for(0.1), gaze_thresholds_for(1.0)
    assert ghigh.horizontal_ratio < glow.horizontal_ratio
    assert ghigh.vertical_ratio < glow.vertical_ratio
    assert ghigh.sustained_seconds < glow.sustained_seconds


def test_database_students_sessions_and_events(tmp_path: Path) -> None:
    db = Database(tmp_path / "db.sqlite")
    db.upsert_student("S-1", "First Name")
    db.upsert_student("S-1", "Updated Name")
    assert db.get_student("S-1")["name"] == "Updated Name"
    session_id = db.create_session("S-1", "Updated Name", "Physics", 45, settings={"camera_index": 0})
    assert db.get_session(session_id)["status"] == "initializing"
    assert db.get_session(session_id)["settings"] == {"camera_index": 0}
    db.mark_session_started(session_id, "2026-01-10 09:00:00")
    event_id = db.add_event(
        {
            "session_id": session_id,
            "student_id": "S-1",
            "student_name": "Updated Name",
            "exam_name": "Physics",
            "event_type": EVENT_MOBILE_PHONE,
            "event_detail": "Phone visible",
            "event_date": "2026-01-10",
            "timestamp": "2026-01-10 09:05:00",
            "end_timestamp": "2026-01-10 09:05:00",
            "duration_seconds": 0.0,
            "confidence": 0.8,
            "review_status": REVIEW_TEACHER,
        }
    )
    db.update_event(event_id, "2026-01-10 09:05:05", 5.0, 0.88, "Phone visible (updated)")
    db.end_session(session_id, "2026-01-10 10:00:00", "completed")
    session = db.get_session(session_id)
    assert session["status"] == "completed"
    assert session["ended_at"] == "2026-01-10 10:00:00"
    events = db.get_events(session_id)
    assert len(events) == 1 and events[0]["duration_seconds"] == 5.0 and events[0]["confidence"] == 0.88
    listed = db.list_sessions()
    assert listed[0]["event_count"] == 1 and listed[0]["verification_count"] == 1
    assert db.count_sessions() == 1 and db.check_connection()


# ---------------------------------------------------------------------------
# Event manager: debounce, grouping, cooldown
# ---------------------------------------------------------------------------

def test_short_signals_are_ignored(tmp_path: Path) -> None:
    _, _, manager = make_manager(tmp_path)

    # Face absent for 2 seconds (< 3 second grace period).
    run(manager, 0.0, 2.0, active_type=EVENT_FACE_NOT_DETECTED)
    assert manager.get_event_count() == 0
    run(manager, 2.1, 3.0)

    # Phone visible for 0.4 seconds (< 0.5 second minimum).
    run(manager, 10.0, 10.4, active_type=EVENT_MOBILE_PHONE, confidence=0.9)
    run(manager, 10.5, 11.0)
    assert manager.get_event_count() == 0

    # Two faces for 0.5 seconds (< 0.6 second minimum).
    run(manager, 20.0, 20.5, active_type=EVENT_MULTIPLE_FACES, confidence=0.9)
    run(manager, 20.6, 21.0)
    assert manager.get_event_count() == 0


def test_face_absence_grouping_cooldown_and_repeat(tmp_path: Path) -> None:
    db, session_id, manager = make_manager(tmp_path, cooldown=20.0)

    run(manager, 0.0, 10.0, active_type=EVENT_FACE_NOT_DETECTED)
    events = manager.get_events()
    assert len(events) == 1
    assert events[0]["review_status"] == REVIEW_FLAGGED
    assert events[0]["confidence"] is None

    # Face returns; the event closes after the 1 second clear window.
    run(manager, 10.1, 12.0)
    first = db.get_events(session_id)[0]
    assert 7.0 <= first["duration_seconds"] <= 10.0
    assert first["end_timestamp"] > first["timestamp"]

    # Same absence again during cooldown: suppressed, even for a long absence.
    run(manager, 12.1, 20.0, active_type=EVENT_FACE_NOT_DETECTED)
    assert manager.get_event_count() == 1
    run(manager, 20.1, 20.6)

    # After the cooldown a new episode is logged once.
    run(manager, 31.2, 36.0, active_type=EVENT_FACE_NOT_DETECTED)
    assert manager.get_event_count() == 2
    run(manager, 36.1, 37.0)
    manager.finalize(37.1)
    events = db.get_events(session_id)
    assert len(events) == 2
    assert 3.5 <= events[1]["duration_seconds"] <= 4.9


def test_phone_continuous_visible_logs_once_and_merges_confidence(tmp_path: Path) -> None:
    db, session_id, manager = make_manager(tmp_path, cooldown=20.0)

    run(manager, 0.0, 10.0, active_type=EVENT_MOBILE_PHONE, confidence=0.66)
    assert manager.get_event_count() == 1
    run(manager, 10.1, 20.0, active_type=EVENT_MOBILE_PHONE, confidence=0.81)
    assert manager.get_event_count() == 1
    run(manager, 20.1, 21.0, active_type=EVENT_MOBILE_PHONE, confidence=0.73)
    assert manager.get_event_count() == 1

    # Phone leaves; event closes after the 1.2 second clear window.
    run(manager, 21.1, 23.0)
    first = mgr_events = manager.get_events()[0]
    assert mgr_events["confidence"] == 0.81
    assert mgr_events["review_status"] == REVIEW_TEACHER
    assert 20.0 <= first["duration_seconds"] <= 21.01

    # Reappears during cooldown: no new event.
    run(manager, 23.1, 25.0, active_type=EVENT_MOBILE_PHONE, confidence=0.9)
    assert manager.get_event_count() == 1
    run(manager, 25.1, 25.6)

    # After cooldown it is logged as a new event.
    run(manager, 42.4, 45.0, active_type=EVENT_MOBILE_PHONE, confidence=0.70)
    assert manager.get_event_count() == 2
    run(manager, 45.1, 47.0)
    manager.finalize(47.0)
    events = db.get_events(session_id)
    assert len(events) == 2
    assert events[0]["confidence"] == 0.81 and events[1]["confidence"] == 0.70
    assert 2.5 <= events[1]["duration_seconds"] <= 2.7


def test_multiple_faces_short_gap_does_not_split_event(tmp_path: Path) -> None:
    db, session_id, manager = make_manager(tmp_path, cooldown=10.0)
    run(manager, 0.0, 2.0, active_type=EVENT_MULTIPLE_FACES, confidence=0.80)
    run(manager, 2.1, 2.6)  # short gap (0.5 s < 1.0 s clear window)
    run(manager, 2.7, 5.0, active_type=EVENT_MULTIPLE_FACES, confidence=0.90)
    run(manager, 5.1, 8.0)
    manager.finalize(8.0)
    events = db.get_events(session_id)
    assert len(events) == 1
    assert events[0]["confidence"] == 0.90
    assert events[0]["review_status"] == REVIEW_TEACHER
    assert 4.7 <= events[0]["duration_seconds"] <= 5.01


def test_finalize_closes_open_event_and_discards_pending(tmp_path: Path) -> None:
    db, session_id, manager = make_manager(tmp_path)
    run(manager, 0.0, 4.0, active_type=EVENT_SUSTAINED_GAZE_DEVIATION, confidence=0.7)
    finalized = manager.finalize(4.0)
    assert len(finalized) == 1
    events = db.get_events(session_id)
    assert len(events) == 1 and events[0]["duration_seconds"] == pytest.approx(4.0, abs=0.11)
    assert manager.update(make_signals(EVENT_MOBILE_PHONE, 0.9), 10.0).new_events == []

    # Pending (too short) signal must not be written by finalize.
    _, _, manager2 = make_manager(tmp_path / "second", cooldown=5.0)
    run(manager2, 0.0, 0.3, active_type=EVENT_MOBILE_PHONE, confidence=0.9)
    manager2.finalize(0.3)
    assert manager2.get_event_count() == 0


def test_default_rules_match_config_contract() -> None:
    assert DEFAULT_EVENT_RULES[EVENT_FACE_NOT_DETECTED].min_active_seconds == 3.0
    assert DEFAULT_EVENT_RULES[EVENT_MOBILE_PHONE].review_status == REVIEW_TEACHER
    assert DEFAULT_EVENT_RULES[EVENT_MULTIPLE_FACES].review_status == REVIEW_TEACHER
    assert DEFAULT_EVENT_RULES[EVENT_REPEATED_HEAD_MOVEMENT].review_status == REVIEW_FLAGGED
    assert set(DEFAULT_EVENT_RULES) == set(EVENT_TYPES)


# ---------------------------------------------------------------------------
# Head movement and gaze trackers
# ---------------------------------------------------------------------------

def _head_pose(direction: str) -> HeadPoseResult:
    return HeadPoseResult(success=True, direction=direction, rel_yaw=30.0, rel_pitch=25.0, confidence=0.9)


def _feed_head(tracker: HeadMovementTracker, start: float, end: float, direction: str, step: float = 0.1):
    status = tracker.status()
    t = start
    while t <= end + 1e-9:
        status = tracker.update(round(t, 4), _head_pose(direction))
        t += step
    return status


def test_head_tracker_ignores_brief_episodes() -> None:
    cfg = HeadThresholds(25.0, 20.0, 0.4, 2.0, 3, 10.0, 0.8)
    tracker = HeadMovementTracker(cfg)
    _feed_head(tracker, 0.0, 0.3, "Left")
    _feed_head(tracker, 0.4, 1.4, "Forward")
    status = _feed_head(tracker, 1.5, 1.8, "Right")
    _feed_head(tracker, 1.9, 3.0, "Forward")
    assert status.active is False
    assert status.episodes_in_window == 0
    # A deviation shorter than min_episode_seconds does not count as an episode.
    _feed_head(tracker, 3.1, 3.45, "Left")
    assert tracker.status().episodes_in_window == 0


def test_head_tracker_repeated_movements_and_return_clear() -> None:
    cfg = HeadThresholds(25.0, 20.0, 0.4, 2.0, 3, 10.0, 0.8)
    tracker = HeadMovementTracker(cfg)
    _feed_head(tracker, 0.0, 0.5, "Left")
    _feed_head(tracker, 0.6, 1.6, "Forward")
    _feed_head(tracker, 1.7, 2.2, "Right")
    _feed_head(tracker, 2.3, 3.3, "Forward")
    status = _feed_head(tracker, 3.4, 3.9, "Left")
    assert status.active is True
    assert "Repeated head movement" in status.detail
    assert status.episodes_in_window == 3
    assert status.confidence is not None and status.confidence >= 0.7

    # A short return to centre keeps the event active.
    still_active = _feed_head(tracker, 4.0, 4.7, "Forward")
    assert still_active.active is True
    # A clear return of >= 0.8 s ends the active state.
    ended = _feed_head(tracker, 4.8, 5.2, "Forward")
    assert ended.active is False


def test_head_tracker_sustained_deviation() -> None:
    cfg = HeadThresholds(25.0, 20.0, 0.4, 2.0, 3, 10.0, 0.8)
    tracker = HeadMovementTracker(cfg)
    status = _feed_head(tracker, 0.0, 1.9, "Down")
    assert status.active is False
    status = _feed_head(tracker, 2.0, 2.3, "Down")
    assert status.active is True
    assert "Sustained downward" in status.detail
    # Failed pose does not clear or create an alert.
    paused = tracker.update(2.4, HeadPoseResult(success=False, direction="Unknown"))
    assert paused.active is True
    _feed_head(tracker, 2.5, 3.0, "Forward")
    ended = _feed_head(tracker, 3.1, 3.6, "Forward")
    assert ended.active is False


def _gaze_result(direction: str, confidence: float = 0.8) -> GazeResult:
    return GazeResult(success=True, direction=direction, confidence=confidence)


def _feed_gaze(tracker: GazeDeviationTracker, start: float, end: float, direction: str, step: float = 0.1):
    status = tracker.status()
    t = start
    while t <= end + 1e-9:
        status = tracker.update(round(t, 4), _gaze_result(direction))
        t += step
    return status


def test_gaze_tracker_requires_sustained_deviation() -> None:
    cfg = GazeThresholds(0.1, 0.12, 1.5, 0.8)
    tracker = GazeDeviationTracker(cfg)
    brief = _feed_gaze(tracker, 0.0, 1.0, "Right")
    _feed_gaze(tracker, 1.1, 1.8, "Center")
    # Brief deviation does not leave a lingering trigger.
    assert brief.active is False
    assert tracker.status().active is False

    active = _feed_gaze(tracker, 2.0, 3.8, "Left")
    assert active.active is True
    assert "Sustained leftward gaze deviation" in active.detail
    # Short look-back to centre keeps the alert active; 0.8 s clear ends it.
    assert _feed_gaze(tracker, 3.9, 4.6, "Center").active is True
    assert _feed_gaze(tracker, 4.7, 5.3, "Center").active is False


# ---------------------------------------------------------------------------
# Detection logic
# ---------------------------------------------------------------------------

def _gaze_landmarks(horizontal: float, vertical: float, width: int = 640, height: int = 480) -> np.ndarray:
    points = np.zeros((478, 3), dtype=np.float32)
    # Image-left eye (landmarks 33 outer, 133 inner, 159 top, 145 bottom, 468 iris)
    points[33] = (100 / width, 200 / height, 0)
    points[133] = (140 / width, 200 / height, 0)
    points[159] = (120 / width, 195 / height, 0)
    points[145] = (120 / width, 205 / height, 0)
    points[468] = ((100 + horizontal * 40) / width, (195 + vertical * 10) / height, 0)
    # Image-right eye (landmarks 362 inner, 263 outer, 386 top, 374 bottom, 473 iris)
    points[362] = (200 / width, 200 / height, 0)
    points[263] = (240 / width, 200 / height, 0)
    points[386] = (220 / width, 195 / height, 0)
    points[374] = (220 / width, 205 / height, 0)
    points[473] = ((200 + horizontal * 40) / width, (195 + vertical * 10) / height, 0)
    return points


def test_gaze_estimator_calibrates_and_classifies_directions() -> None:
    estimator = GazeEstimator(GazeThresholds(0.10, 0.12, 1.5), calibration_frames=2)
    shape = (480, 640, 3)
    for _ in range(2):
        result = estimator.estimate(_gaze_landmarks(0.5, 0.5), shape, head_forward=True)
    assert result.success and result.baseline_ready
    assert estimator.estimate(_gaze_landmarks(0.5, 0.5), shape).direction == "Center"
    assert estimator.estimate(_gaze_landmarks(0.65, 0.5), shape).direction == "Right"
    assert estimator.estimate(_gaze_landmarks(0.35, 0.5), shape).direction == "Left"
    assert estimator.estimate(_gaze_landmarks(0.5, 0.75), shape).direction == "Down"
    assert estimator.estimate(_gaze_landmarks(0.5, 0.25), shape).direction == "Up"
    failed = estimator.estimate(None, shape)
    assert failed.success is False and failed.direction == "Unknown"


def test_head_pose_estimator_handles_missing_landmarks() -> None:
    estimator = HeadPoseEstimator(yaw_threshold=25.0, pitch_threshold=20.0)
    result = estimator.estimate(None, (480, 640, 3))
    assert result.success is False
    assert result.direction == "Unknown"
    assert result.error


def test_multiple_face_detector_counts_extra_faces() -> None:
    detector = MultipleFaceDetector(max_allowed_faces=1)
    one = detector.evaluate(FaceDetectionResult(faces=[FaceBox(10, 10, 100, 100, 0.95)]))
    assert one.face_count == 1 and one.is_multiple is False and one.confidence is None
    three = detector.evaluate(
        FaceDetectionResult(
            faces=[
                FaceBox(10, 10, 100, 100, 0.96),
                FaceBox(200, 20, 90, 90, 0.88),
                FaceBox(400, 30, 80, 80, 0.71),
            ]
        )
    )
    assert three.is_multiple is True
    assert three.extra_count == 2
    assert three.confidence == pytest.approx(0.71)
    empty = detector.evaluate(FaceDetectionResult())
    assert empty.face_count == 0 and empty.is_multiple is False


def test_face_detector_on_blank_frame() -> None:
    with FaceDetector() as detector:
        result = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        assert result.error == ""
        assert result.face_count == 0
        assert result.landmarks is None
        bad = detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
        assert bad.error


def test_phone_detector_reports_missing_model(tmp_path: Path) -> None:
    detector = PhoneDetector(model_path=tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError) as info:
        detector.load()
    assert "not found" in str(info.value).lower()
    result = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    assert result.available is False and result.detected is False and result.error


# ---------------------------------------------------------------------------
# Excel report
# ---------------------------------------------------------------------------

def test_excel_report_structure_and_content(tmp_path: Path) -> None:
    db, session_id, manager = make_manager(tmp_path, cooldown=10.0)
    run(manager, 0.0, 5.0, active_type=EVENT_MOBILE_PHONE, confidence=0.86, detail="Mobile phone visible (86%).")
    run(manager, 5.1, 8.0)
    run(manager, 20.0, 23.0, active_type=EVENT_MULTIPLE_FACES, confidence=0.77, detail="2 faces visible.")
    run(manager, 23.1, 26.0)
    manager.finalize(26.0)
    db.end_session(session_id, ended_at="2026-01-10 10:00:00", status="completed")

    output_dir = tmp_path / "reports"
    path = export_exam_report(session_id, db, output_dir=output_dir)
    assert path.exists() and path.suffix == ".xlsx"
    assert path.name.startswith("ExamReport_Math_Final_STU-001_20260110-090000")

    wb = load_workbook(path)
    assert wb.sheetnames == list(SHEET_NAMES)

    # Sheet 1 - Student Information
    ws1 = wb[SHEET_STUDENT]
    fields = {
        ws1.cell(row=row, column=1).value: ws1.cell(row=row, column=2).value
        for row in range(5, ws1.max_row + 1)
        if ws1.cell(row=row, column=1).value
    }
    assert fields["Student Name"] == "Ananya Sharma"
    assert fields["Student ID"] == "STU-001"
    assert fields["Examination Name"] == "Math Final"
    assert fields["Examination Date"] == "2026-01-10"
    assert "09:00:00" in fields["Session Start Time"]
    assert "10:00:00" in fields["Session End Time"]
    assert "not proof of misconduct" in fields["Important Review Note"]

    # Sheet 2 - Monitoring Events
    ws2 = wb[SHEET_EVENTS]
    headers = [ws2.cell(row=4, column=c).value for c in range(1, len(EVENT_COLUMNS) + 1)]
    assert headers == EVENT_COLUMNS
    data_rows = [row for row in ws2.iter_rows(min_row=5, values_only=True) if row[0] is not None]
    assert len(data_rows) == 2
    assert data_rows[0][2] == "Mobile phone detected"
    assert data_rows[0][8] == pytest.approx(0.86)
    assert data_rows[0][9] == REVIEW_TEACHER
    assert data_rows[1][2] == "Multiple faces detected"
    assert data_rows[1][9] == REVIEW_TEACHER
    # Confidence cells use percent formatting.
    assert ws2.cell(row=5, column=9).number_format == "0%"

    # Sheet 3 - Examination Summary
    ws3 = wb[SHEET_SUMMARY]
    metrics = {}
    for row in range(5, ws3.max_row + 1):
        key = ws3.cell(row=row, column=1).value
        if key and ws3.cell(row=row, column=2).value is not None:
            metrics[key] = ws3.cell(row=row, column=2).value
    assert metrics["Total Monitoring Events"] == 2
    assert metrics["Events Marked 'Requires Teacher Verification'"] == 2
    assert metrics["Events Marked 'Flagged for Review'"] == 0
    assert metrics["Monitored Duration"] == "3600.0 seconds"
    section_row = next(
        cell.row for cell in ws3["A"] if cell.value == "Events Grouped by Category"
    )
    cat_headers = [ws3.cell(row=section_row + 1, column=c).value for c in range(1, 6)]
    assert cat_headers == CATEGORY_COLUMNS
    cat_rows = {}
    for row in range(section_row + 2, ws3.max_row + 1):
        label = ws3.cell(row=row, column=1).value
        if label:
            cat_rows[label] = ws3.cell(row=row, column=3).value
    assert cat_rows["Mobile phone detected"] == 1
    assert cat_rows["Multiple faces detected"] == 1
    assert cat_rows["Face not detected"] == 0
    assert cat_rows["TOTAL"] == 2
    wb.close()

    # A second export must not overwrite the first file.
    second = export_exam_report(session_id, db, output_dir=output_dir)
    assert second != path and second.exists()


def test_excel_export_handles_session_with_no_events(tmp_path: Path) -> None:
    db = Database(tmp_path / "empty.db")
    db.upsert_student("S-2", "Rohan Mehta")
    session_id = db.create_session(
        "S-2", "Rohan Mehta", "Chemistry Unit Test", 30, started_at=DEMO_START, status="completed"
    )
    db.end_session(session_id, ended_at="2026-01-10 09:30:00", status="completed")
    path = export_exam_report(session_id, db, output_dir=tmp_path / "reports")
    wb = load_workbook(path)
    ws_events = wb[SHEET_EVENTS]
    assert [ws_events.cell(row=4, column=c).value for c in range(1, len(EVENT_COLUMNS) + 1)] == EVENT_COLUMNS
    # Rows 5+ hold no event data; the only text is the merged note below the table.
    data_rows = [
        row for row in ws_events.iter_rows(min_row=5, max_row=ws_events.max_row - 1, max_col=1, values_only=True)
        if row[0] is not None
    ]
    assert data_rows == []
    note_values = [str(cell.value or "") for row in ws_events.iter_rows() for cell in row]
    assert any("No monitoring events were recorded" in text for text in note_values)
    wb.close()
    with pytest.raises(ValueError):
        export_exam_report(99999, db, output_dir=tmp_path / "reports")
