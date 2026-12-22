"""Automated checks for the classroom upgrade: attendance, face gallery, seat map,
posture/hand analysis, identity association, multi-subject events, clip recording,
teacher confirmation, and the extended Excel report.
"""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import Workbook, load_workbook

from config import (
    DEFAULT_EVENT_RULES,
    EVENT_INSUFFICIENT_VISIBILITY,
    EVENT_MOBILE_PHONE,
    EVENT_MULTIPLE_PEOPLE,
    EVENT_OUTSIDE_REGION,
    EVENT_REPEATED_HAND_MOVEMENT,
    EVENT_REPEATED_SIDEWAYS_HEAD,
    EVENT_SUSTAINED_DOWNWARD_HEAD,
    EVENT_TYPES,
    EVENT_UNCERTAIN_ASSOCIATION,
    EVENT_UNUSUAL_BODY_POSTURE,
    REVIEW_FLAGGED,
    REVIEW_NORMAL,
    REVIEW_TEACHER,
    AppSettings,
    posture_thresholds_for,
)
from database.database import Database
from detection.hand_analysis import HandMovementAnalyzer
from detection.pose_tracker import (
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PersonPose,
)
from detection.posture_analysis import StudentPostureTracker
from integration.attendance import load_attendance_snapshot, normalise_attendance_status
from integration.face_identity import (
    FaceIdentityEngine,
    FaceMatch,
    load_attendance_recognizer,
    load_face_gallery,
)
from monitoring.classroom_map import ClassroomMap, load_classroom_map, save_classroom_map
from monitoring.event_manager import EventManager, EventSignal
from monitoring.identity_association import IdentityAssociator
from monitoring.video_recorder import (
    EventClipRecorder,
    RollingFrameBuffer,
    cleanup_expired_recordings,
    resolve_recording_path,
)
from reports.excel_exporter import (
    EVENT_COLUMNS,
    SHEET_EVENTS,
    SHEET_NAMES,
    SHEET_STUDENT,
    SHEET_SUMMARY,
    compute_summary,
    export_exam_report,
)

FRAME_SHAPE = (480, 640, 3)
FRAME_W, FRAME_H = 640, 480


# --------------------------------------------------------------------------- helpers
def make_person(
    track_id: int = 1,
    cx: float = 0.5,
    cy: float = 0.5,
    mode: str = "forward",
    wrists: str = "desk",
) -> PersonPose:
    """Build a synthetic 17-keypoint person around (cx, cy) in normalised coordinates."""
    x1 = cx * FRAME_W - 80
    x2 = cx * FRAME_W + 80
    y1 = cy * FRAME_H - 135
    y2 = cy * FRAME_H + 135
    kp = np.zeros((17, 3), dtype=np.float32)

    def setp(i: int, nx: float, ny: float, conf: float = 0.95) -> None:
        kp[i] = (nx, ny, conf)

    if mode == "low_visibility":
        setp(NOSE, cx, cy - 0.115, 0.9)
        setp(LEFT_SHOULDER, cx - 0.08, cy - 0.05, 0.9)
        for point in (RIGHT_SHOULDER, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_ELBOW, RIGHT_ELBOW,
                      LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP):
            setp(point, cx, cy, 0.05)
        return PersonPose(track_id=track_id, bbox=(x1, y1, x2, y2), confidence=0.9, keypoints=kp)

    # Head reference points (eyes and ears) and nose
    for point in (LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR):
        setp(point, cx, cy - 0.12)
    if mode == "down":
        setp(NOSE, cx, cy - 0.02)
    elif mode == "side":
        setp(NOSE, cx + 0.10, cy - 0.115)
    else:
        setp(NOSE, cx, cy - 0.115)

    if mode == "tilt":
        setp(LEFT_SHOULDER, cx - 0.08, cy - 0.015)
        setp(RIGHT_SHOULDER, cx + 0.08, cy - 0.085)
    else:
        setp(LEFT_SHOULDER, cx - 0.08, cy - 0.05)
        setp(RIGHT_SHOULDER, cx + 0.08, cy - 0.05)

    setp(LEFT_ELBOW, cx - 0.11, cy + 0.05)
    setp(RIGHT_ELBOW, cx + 0.11, cy + 0.05)
    setp(LEFT_HIP, cx - 0.07, cy + 0.20)
    setp(RIGHT_HIP, cx + 0.07, cy + 0.20)

    if wrists == "raised":
        setp(LEFT_WRIST, cx - 0.07, cy + 0.12)
        setp(RIGHT_WRIST, cx + 0.04, cy - 0.13)
    elif wrists == "raised_left":
        setp(LEFT_WRIST, cx - 0.04, cy - 0.13)
        setp(RIGHT_WRIST, cx + 0.07, cy + 0.12)
    elif wrists == "hidden":
        setp(LEFT_WRIST, cx, cy, 0.05)
        setp(RIGHT_WRIST, cx, cy, 0.05)
    else:  # desk / writing position
        setp(LEFT_WRIST, cx - 0.07, cy + 0.12)
        setp(RIGHT_WRIST, cx + 0.07, cy + 0.12)
    return PersonPose(track_id=track_id, bbox=(x1, y1, x2, y2), confidence=0.9, keypoints=kp)


def feed_posture(tracker: StudentPostureTracker, start: float, end: float, person_fn, step: float = 0.05):
    t = start
    analysis = None
    while t <= end + 1e-9:
        analysis = tracker.update(round(t, 4), person_fn(), FRAME_SHAPE)
        t += step
    return analysis


def calibrate(tracker: StudentPostureTracker, start: float = 0.0, frames: int = 22, step: float = 0.05) -> float:
    t = start
    for _ in range(frames):
        tracker.update(round(t, 4), make_person(), FRAME_SHAPE)
        t += step
    assert tracker.baseline_ready
    return round(t, 4)


def make_classroom() -> ClassroomMap:
    classroom = ClassroomMap()
    classroom.generate_grid(1, 2)
    return classroom


def make_seated_person(track_id: int, seat, mode: str = "forward") -> PersonPose:
    cx, cy = seat.center
    return make_person(track_id, cx=cx, cy=cy + 0.05, mode=mode)


def make_face_for(person: PersonPose, student_id, distance: float = 0.10, matched: bool = True) -> FaceMatch:
    x1, y1, x2, y2 = person.bbox
    cx = (x1 + x2) / 2.0
    cy = y1 + 55.0
    confidence = float(np.clip(1.0 - distance, 0.0, 1.0))
    return FaceMatch(
        bbox=(int(cx - 22), int(cy - 22), int(cx + 22), int(cy + 22)),
        student_id=student_id,
        distance=distance,
        confidence=confidence,
        matched=matched,
    )


def make_big_person(track_id: int, cx: float = 0.25, cy: float = 0.5) -> PersonPose:
    """Full-resolution synthetic person with a large box for analyzer tests."""
    x1 = cx * FRAME_W - 110
    x2 = cx * FRAME_W + 110
    y1 = cy * FRAME_H - 180
    y2 = cy * FRAME_H + 180
    kp = np.zeros((17, 3), dtype=np.float32)

    def setp(i: int, nx: float, ny: float, conf: float = 0.95) -> None:
        kp[i] = (nx, ny, conf)

    for point in (LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR):
        setp(point, cx, cy - 0.10)
    setp(NOSE, cx, cy - 0.095)
    setp(LEFT_SHOULDER, cx - 0.07, cy - 0.04)
    setp(RIGHT_SHOULDER, cx + 0.07, cy - 0.04)
    setp(LEFT_ELBOW, cx - 0.10, cy + 0.04)
    setp(RIGHT_ELBOW, cx + 0.10, cy + 0.04)
    setp(LEFT_WRIST, cx - 0.06, cy + 0.12)
    setp(RIGHT_WRIST, cx + 0.06, cy + 0.12)
    setp(LEFT_HIP, cx - 0.06, cy + 0.17)
    setp(RIGHT_HIP, cx + 0.06, cy + 0.17)
    return PersonPose(track_id=track_id, bbox=(x1, y1, x2, y2), confidence=0.92, keypoints=kp)


# --------------------------------------------------------------------------- attendance
def _make_attendance_sqlite(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE students (id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT UNIQUE, name TEXT, created TEXT);
        CREATE TABLE attendance (id INTEGER PRIMARY KEY AUTOINCREMENT, student_fk INTEGER, date TEXT, time TEXT);
        CREATE TABLE face_samples (id INTEGER PRIMARY KEY AUTOINCREMENT, student_fk INTEGER, embedding BLOB);
        INSERT INTO students (student_id, name, created) VALUES ('S001', 'Asha Verma', '2026-01-01');
        INSERT INTO students (student_id, name, created) VALUES ('S002', 'Ravi Kumar', '2026-01-01');
        INSERT INTO attendance (student_fk, date, time) VALUES (1, '2026-02-10', '09:00:00');
        """
    )
    conn.commit()
    conn.close()


def test_attendance_sqlite_is_read_only_and_marks_present(tmp_path: Path) -> None:
    db_path = tmp_path / "attendance.db"
    _make_attendance_sqlite(db_path)
    before = db_path.read_bytes()
    snapshot = load_attendance_snapshot(db_path, date="2026-02-10")
    assert snapshot.available and snapshot.kind == "sqlite"
    assert [s.student_id for s in snapshot.students] == ["S001", "S002"]
    assert snapshot.get("S001").attendance_status.startswith("Present on 2026-02-10")
    assert snapshot.get("S002").attendance_status.startswith("Not marked")
    assert snapshot.total_count == 2 and snapshot.present_count == 1
    assert db_path.read_bytes() == before  # source file was not modified


def test_attendance_excel_and_csv_read_only(tmp_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.append(["Roll No", "Name", "Attendance", "Seat"])
    ws.append(["101", "Asha Verma", "Present", "R1C1"])
    ws.append(["102", "Ravi Kumar", "Absent", "R1C2"])
    xlsx = tmp_path / "attendance.xlsx"
    wb.save(xlsx)
    before = xlsx.read_bytes()
    snapshot = load_attendance_snapshot(xlsx)
    assert snapshot.available and snapshot.kind == "excel"
    assert snapshot.total_count == 2 and snapshot.present_count == 1
    asha = snapshot.get("101")
    assert asha.name == "Asha Verma" and asha.present and asha.seat_number == "R1C1"
    assert snapshot.get("102").attendance_status == "Absent"
    assert xlsx.read_bytes() == before

    csv_path = tmp_path / "attendance.csv"
    csv_path.write_text("Student ID,Name,Status\n201,Meera Nair,yes\n202,Kabir Shah,no\n", encoding="utf-8")
    csv_snapshot = load_attendance_snapshot(csv_path)
    assert csv_snapshot.available and csv_snapshot.kind == "csv"
    assert csv_snapshot.present_count == 1 and csv_snapshot.get("201").present
    assert normalise_attendance_status("P") == "Present"
    assert normalise_attendance_status("absent") == "Absent"


def test_attendance_missing_file_reports_error(tmp_path: Path) -> None:
    snapshot = load_attendance_snapshot(tmp_path / "does_not_exist.xlsx")
    assert not snapshot.available and snapshot.error and snapshot.students == []


# --------------------------------------------------------------------------- face gallery
def test_face_gallery_reads_embeddings_read_only_and_skips_invalid(tmp_path: Path) -> None:
    db_path = tmp_path / "attendance.db"
    _make_attendance_sqlite(db_path)
    emb1 = np.zeros(512, dtype=np.float32)
    emb1[0] = 1.0
    emb2 = np.zeros(512, dtype=np.float32)
    emb2[1] = 1.0
    zero = np.zeros(512, dtype=np.float32)
    conn = sqlite3.connect(db_path)
    conn.execute("INSERT INTO face_samples (student_fk, embedding) VALUES (1, ?)", (emb1.tobytes(),))
    conn.execute("INSERT INTO face_samples (student_fk, embedding) VALUES (2, ?)", (emb2.tobytes(),))
    conn.execute("INSERT INTO face_samples (student_fk, embedding) VALUES (2, ?)", (zero.tobytes(),))
    conn.commit()
    conn.close()
    before = db_path.read_bytes()
    gallery = load_face_gallery(db_path)
    assert gallery.available and gallery.count == 2
    assert gallery.labels == ["S001", "S002"]
    assert gallery.embeddings.shape == (2, 512)
    assert np.allclose(np.linalg.norm(gallery.embeddings, axis=1), 1.0)
    assert db_path.read_bytes() == before  # face database was not modified


def test_face_gallery_empty_and_disabled_engine_fail_safely(tmp_path: Path) -> None:
    db_path = tmp_path / "attendance.db"
    _make_attendance_sqlite(db_path)
    gallery = load_face_gallery(db_path)
    assert not gallery.available and "No enrolled face samples" in gallery.error
    engine = FaceIdentityEngine(attendance_source=db_path, enabled=False)
    assert engine.load() is False and "turned off" in engine.error
    # No enrolled samples: the engine must not load FaceEngine and must report why.
    engine2 = FaceIdentityEngine(attendance_source=db_path)
    assert engine2.load() is False
    assert engine2.detect(np.zeros(FRAME_SHAPE, dtype=np.uint8)) == []


def test_attendance_recognizer_match_threshold_if_available() -> None:
    import config

    if not Path(config.ATTENDANCE_RECOGNIZER_PATH).is_file():
        pytest.skip("attendance recognizer.py is not available on this computer")
    module, error = load_attendance_recognizer()
    assert module is not None and error == ""
    a = np.zeros(512, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(512, dtype=np.float32)
    b[1] = 1.0
    embs = np.stack([a, b])
    labels = ["S001", "S002"]
    fks = [1, 2]
    assert module.match_embedding(a, embs, labels, fks, threshold=0.4) == ("S001", 0.0)
    matched_id, distance = module.match_embedding(b, embs, labels, fks, threshold=0.4)
    assert matched_id == "S002" and distance < 0.01
    other = np.full(512, 1.0 / np.sqrt(512), dtype=np.float32)
    matched_id, distance = module.match_embedding(other, embs, labels, fks, threshold=0.4)
    assert matched_id is None and distance > 0.4


# --------------------------------------------------------------------------- seat map
def test_classroom_map_grid_assign_and_roundtrip(tmp_path: Path) -> None:
    classroom = make_classroom()
    assert classroom.seats and classroom.seat_ids == ["R1C1", "R1C2"]
    classroom.assign("R1C1", "S001", "Asha Verma")
    assert classroom.assignment_for_seat("R1C1")["student_id"] == "S001"
    assert classroom.seat_for_student("S001").seat_id == "R1C1"
    assert classroom.assigned_count == 1
    seat = classroom.seat("R1C1")
    assert classroom.seat_at(*seat.center).seat_id == "R1C1"
    assert classroom.nearest_seat(0.5, 0.5) is not None
    path = save_classroom_map(classroom, tmp_path / "classroom_map.json")
    loaded = load_classroom_map(path)
    assert loaded.seat_ids == classroom.seat_ids
    assert loaded.assignment_for_seat("R1C1") == {"student_id": "S001", "name": "Asha Verma"}
    with pytest.raises(ValueError):
        classroom.assign("R9C9", "S001", "Asha Verma")
    # A damaged file falls back to an empty map.
    path.write_text("not-json", encoding="utf-8")
    assert load_classroom_map(path).seats == []


# --------------------------------------------------------------------------- posture / hands
def test_posture_thresholds_become_more_sensitive() -> None:
    low, high = posture_thresholds_for(0.1), posture_thresholds_for(1.0)
    assert high.sustained_seconds < low.sustained_seconds
    assert high.head_down_delta < low.head_down_delta
    assert high.min_visibility < low.min_visibility
    assert high.seat_absence_seconds < low.seat_absence_seconds


def test_posture_normal_writing_and_reading_not_flagged() -> None:
    tracker = StudentPostureTracker(posture_thresholds_for(0.55))
    start = calibrate(tracker)
    analysis = feed_posture(tracker, start, start + 8.0, lambda: make_person(wrists="desk"), step=0.1)
    assert analysis.signals.calibration_ready
    assert not analysis.signals.down_active
    assert not analysis.signals.sideways_active
    assert not analysis.signals.posture_active
    assert not analysis.signals.hand_active
    assert not analysis.signals.low_visibility
    assert analysis.observation.coverage_ok


def test_posture_sustained_downward_head_flagged_after_time() -> None:
    tracker = StudentPostureTracker(posture_thresholds_for(0.55))
    start = calibrate(tracker)
    brief = feed_posture(tracker, start, start + 0.25, lambda: make_person(mode="down"), step=0.05)
    assert not brief.signals.down_active
    start = round(start + 0.3, 4)
    feed_posture(tracker, start, start + 0.9, lambda: make_person(), step=0.05)
    start = round(start + 1.0, 4)
    cfg = posture_thresholds_for(0.55)
    early = feed_posture(tracker, start, start + cfg.sustained_seconds - 0.5, lambda: make_person(mode="down"), step=0.05)
    assert not early.signals.down_active
    active = feed_posture(
        tracker,
        round(start + cfg.sustained_seconds - 0.4, 4),
        start + cfg.sustained_seconds + 0.3,
        lambda: make_person(mode="down"),
        step=0.05,
    )
    assert active.signals.down_active
    assert "downward" in active.signals.down_detail.lower()
    assert active.signals.confidence is not None and active.signals.confidence >= 0.68
    # Returning to the usual posture clears the signal after the clear window.
    cleared = feed_posture(tracker, start + 6.0, start + 7.2, lambda: make_person(), step=0.05)
    assert not cleared.signals.down_active


def test_posture_repeated_sideways_head_and_body_posture() -> None:
    tracker = StudentPostureTracker(posture_thresholds_for(0.55))
    t = calibrate(tracker)
    cfg = posture_thresholds_for(0.55)
    for index in range(cfg.repeat_count):
        feed_posture(tracker, t, t + 0.5, lambda: make_person(mode="side"), step=0.05)
        t = round(t + 0.6, 4)
        if index < cfg.repeat_count - 1:
            feed_posture(tracker, t, t + 1.0, lambda: make_person(), step=0.05)
            t = round(t + 1.1, 4)
    status = tracker.status()
    assert status.sideways_active and "sideways" in status.sideways_detail.lower()

    posture_tracker = StudentPostureTracker(posture_thresholds_for(0.55))
    t2 = calibrate(posture_tracker)
    analysis = feed_posture(posture_tracker, t2, t2 + cfg.sustained_seconds + 0.5, lambda: make_person(mode="tilt"), step=0.05)
    assert analysis.signals.posture_active
    assert "posture" in analysis.signals.posture_detail.lower()


def test_posture_low_visibility_reports_insufficient_coverage_not_guess() -> None:
    tracker = StudentPostureTracker(posture_thresholds_for(0.55))
    cfg = posture_thresholds_for(0.55)
    analysis = feed_posture(
        tracker, 0.0, cfg.visibility_sustained_seconds + 0.5,
        lambda: make_person(mode="low_visibility"), step=0.1,
    )
    assert not analysis.observation.coverage_ok
    assert analysis.signals.low_visibility
    assert "insufficient visual coverage" in analysis.signals.visibility_detail.lower()
    assert not analysis.signals.down_active and not analysis.signals.posture_active


def test_hand_analysis_visible_only_ignores_writing_and_flags_visible_raise() -> None:
    cfg = posture_thresholds_for(0.55)
    analyzer = HandMovementAnalyzer(cfg)
    t = 0.0
    for _ in range(40):
        obs, signal = analyzer.update(round(t, 4), make_person(wrists="desk"))
        t += 0.05
        assert not obs.raised and not signal.active
    assert obs.wrists_visible == 2

    # Hidden wrists must never be reported as a hand event.
    hidden_obs, hidden_signal = analyzer.update(round(t, 4), make_person(wrists="hidden"))
    assert hidden_obs.wrists_visible == 0 and not hidden_signal.active
    assert "not visible" in hidden_obs.detail.lower()

    # Sustained visible raise triggers a review signal.
    raised_since = round(t + 0.1, 4)
    t = raised_since
    signal = analyzer.status()
    while t <= raised_since + cfg.hand_sustained_seconds + 0.3:
        obs, signal = analyzer.update(round(t, 4), make_person(wrists="raised"))
        t += 0.05
    assert obs.raised and signal.active
    assert "visible wrist" in signal.detail.lower()


def test_hand_analysis_repeated_visible_raises() -> None:
    cfg = posture_thresholds_for(0.55)
    analyzer = HandMovementAnalyzer(cfg)
    t = 0.0
    for index in range(cfg.hand_raise_episodes):
        start = t
        while t <= start + 0.5:
            analyzer.update(round(t, 4), make_person(wrists="raised_left"))
            t += 0.05
        if index < cfg.hand_raise_episodes - 1:
            gap = t
            while t <= gap + 1.0:
                analyzer.update(round(t, 4), make_person(wrists="desk"))
                t += 0.05
    assert analyzer.status().active
    assert "repeated visible hand raises" in analyzer.status().detail.lower()


# --------------------------------------------------------------------------- identity association
def test_identity_requires_consistent_face_matches_and_not_seat_only() -> None:
    classroom = make_classroom()
    seat = classroom.seat("R1C1")
    classroom.assign("R1C1", "S001", "Asha Verma")
    associator = IdentityAssociator(classroom, {"S001": "Asha Verma", "S002": "Ravi Kumar"}, confirm_frames=2)
    person = make_seated_person(3, seat)
    states = associator.update(1.0, [person], [], frame_shape=FRAME_SHAPE)
    state = states[3]
    assert state.seat_id == "R1C1" and state.seat_student_id == "S001"
    assert not state.recognized and state.student_id == ""  # seat alone is not identity

    weak_face = make_face_for(person, "S001", distance=0.35)  # confidence 0.65, not strong
    associator.update(1.5, [person], [weak_face], frame_shape=FRAME_SHAPE)
    state = associator.get(3)
    assert state.status == "unidentified" and state.pending_count == 1 and not state.recognized

    associator.update(2.0, [person], [weak_face], frame_shape=FRAME_SHAPE)
    state = associator.get(3)
    assert state.recognized and state.student_id == "S001" and state.student_name == "Asha Verma"
    assert state.source == "face" and state.status == "recognized"
    assert state.seat_label and state.confirmed_frames >= 2


def test_identity_strong_match_confirms_once_and_unmatched_faces_stay_unidentified() -> None:
    classroom = make_classroom()
    seat = classroom.seat("R1C1")
    associator = IdentityAssociator(classroom, {"S001": "Asha Verma"}, confirm_frames=2)
    person = make_seated_person(5, seat)
    strong = make_face_for(person, "S001", distance=0.10)
    states = associator.update(1.0, [person], [strong], frame_shape=FRAME_SHAPE)
    assert states[5].recognized and states[5].student_id == "S001"

    unmatched = make_face_for(person, None, distance=0.70, matched=False)
    associator2 = IdentityAssociator(classroom, {"S001": "Asha Verma"})
    states2 = associator2.update(1.0, [person], [unmatched], frame_shape=FRAME_SHAPE)
    assert not states2[5].recognized and states2[5].student_id == ""


def test_identity_conflicts_with_seat_or_changed_face_need_teacher() -> None:
    classroom = make_classroom()
    classroom.assign("R1C1", "S001", "Asha Verma")
    seat = classroom.seat("R1C1")
    associator = IdentityAssociator(classroom, {"S001": "Asha Verma", "S002": "Ravi Kumar"}, confirm_frames=2)
    person = make_seated_person(2, seat)
    wrong_face = make_face_for(person, "S002", distance=0.10)
    states = associator.update(1.0, [person], [wrong_face], frame_shape=FRAME_SHAPE)
    state = states[2]
    assert state.status == "conflict" and state.student_id == ""
    assert "disagrees with seat" in state.note

    open_map = ClassroomMap()
    open_map.generate_grid(1, 1)
    seat2 = open_map.seat("R1C1")
    associator2 = IdentityAssociator(open_map, {"S001": "Asha Verma", "S002": "Ravi Kumar"}, confirm_frames=2)
    person2 = make_seated_person(7, seat2)
    face1 = make_face_for(person2, "S001", distance=0.10)
    face2 = make_face_for(person2, "S002", distance=0.10)
    associator2.update(1.0, [person2], [face1], frame_shape=FRAME_SHAPE)
    assert associator2.get(7).recognized and associator2.get(7).student_id == "S001"
    associator2.update(1.5, [person2], [face2], frame_shape=FRAME_SHAPE)
    associator2.update(2.0, [person2], [face2], frame_shape=FRAME_SHAPE)
    state2 = associator2.get(7)
    assert state2.status == "conflict" and state2.student_id == ""
    assert "changed from" in state2.note


def test_identity_cleared_after_track_jump_or_disappearance() -> None:
    classroom = ClassroomMap()
    classroom.generate_grid(1, 1)
    seat = classroom.seat("R1C1")
    associator = IdentityAssociator(classroom, {"S001": "Asha Verma"}, confirm_frames=2, grace_seconds=2.0)
    person = make_seated_person(4, seat)
    strong = make_face_for(person, "S001", distance=0.10)
    associator.update(1.0, [person], [strong], frame_shape=FRAME_SHAPE)
    assert associator.get(4).recognized
    # Same tracking ID, but the body box jumps far away: trust is broken.
    jumped = make_person(4, cx=0.95, cy=0.5)
    associator.update(1.2, [jumped], [], frame_shape=FRAME_SHAPE)
    state = associator.get(4)
    assert state.status == "uncertain" and state.student_id == ""
    assert "tracking jumped" in state.note
    # Track disappears beyond the grace window: its state is removed.
    associator.update(1.2 + 2.2, [], [], frame_shape=FRAME_SHAPE)
    assert associator.get(4) is None


# --------------------------------------------------------------------------- multi-subject events
def test_event_rules_include_classroom_categories_and_review_labels() -> None:
    for etype in (
        EVENT_SUSTAINED_DOWNWARD_HEAD, EVENT_REPEATED_SIDEWAYS_HEAD, EVENT_UNUSUAL_BODY_POSTURE,
        EVENT_REPEATED_HAND_MOVEMENT, EVENT_MULTIPLE_PEOPLE, EVENT_OUTSIDE_REGION,
        EVENT_INSUFFICIENT_VISIBILITY, EVENT_UNCERTAIN_ASSOCIATION,
    ):
        assert etype in EVENT_TYPES and etype in DEFAULT_EVENT_RULES
    assert DEFAULT_EVENT_RULES[EVENT_UNCERTAIN_ASSOCIATION].review_status == REVIEW_TEACHER
    assert DEFAULT_EVENT_RULES[EVENT_MULTIPLE_PEOPLE].review_status == REVIEW_TEACHER
    assert DEFAULT_EVENT_RULES[EVENT_SUSTAINED_DOWNWARD_HEAD].review_status == REVIEW_FLAGGED


def test_event_manager_keeps_subjects_separate_and_marks_unidentified(tmp_path: Path) -> None:
    db = Database(tmp_path / "classroom.db")
    db.upsert_student("S001", "Asha Verma")
    db.upsert_student("S002", "Ravi Kumar")
    start = datetime(2026, 2, 10, 9, 0, 0)
    clock_seconds = [0.0]
    session_id = db.create_session(
        "CLASSROOM", "Classroom session (2 students)", "Maths Test", 60, settings={},
        started_at="2026-02-10 09:00:00", status="active", classroom=True,
        roster=[
            {"student_id": "S001", "name": "Asha Verma", "attendance_status": "Present", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1"},
            {"student_id": "S002", "name": "Ravi Kumar", "attendance_status": "Present", "seat_id": "R1C2", "seat_label": "Row 1, Seat 2"},
        ],
    )
    manager = EventManager(
        db, session_id, cooldown_seconds=20.0,
        clock=lambda: start + timedelta(seconds=clock_seconds[0]),
    )

    def signals() -> dict:
        return {
            (EVENT_REPEATED_HAND_MOVEMENT, "track:1"): EventSignal(
                active=True, confidence=0.82, detail="Repeated visible hand raises (visible wrists only).",
                student_id="S001", student_name="Asha Verma", seat_number="R1C1", tracking_id="1",
                association_status="face_recognition",
            ),
            (EVENT_REPEATED_HAND_MOVEMENT, "track:2"): EventSignal(
                active=True, confidence=0.75, detail="Repeated visible hand raises (visible wrists only).",
                student_id="", student_name="Unidentified student", seat_number="R1C2", tracking_id="2",
                association_status="unidentified", review_status=REVIEW_TEACHER,
            ),
            (EVENT_MOBILE_PHONE, "seat:R1C1"): EventSignal(
                active=True, confidence=0.88, detail="Visible mobile phone in seat R1C1.",
                student_id="S001", student_name="Asha Verma", seat_number="R1C1", tracking_id="",
                association_status="seat_assignment",
            ),
        }

    t = 0.0
    while t <= 1.0 + 1e-9:
        clock_seconds[0] = t
        manager.update(signals(), round(t, 4))
        t += 0.1
    finalized = manager.finalize(1.0)
    assert len(finalized) == 3
    events = db.get_events(session_id)
    assert len(events) == 3
    by_track = {e["tracking_id"]: e for e in events if e["event_type"] == EVENT_REPEATED_HAND_MOVEMENT}
    assert set(by_track) == {"1", "2"}
    assert by_track["1"]["student_id"] == "S001" and by_track["1"]["student_name"] == "Asha Verma"
    assert by_track["1"]["seat_number"] == "R1C1" and by_track["1"]["review_status"] == REVIEW_FLAGGED
    assert by_track["2"]["student_id"] == "" and by_track["2"]["student_name"] == "Unidentified student"
    assert by_track["2"]["review_status"] == REVIEW_TEACHER
    phone = next(e for e in events if e["event_type"] == EVENT_MOBILE_PHONE)
    assert phone["seat_number"] == "R1C1" and phone["association_status"] == "seat_assignment"
    assert phone["review_status"] == REVIEW_TEACHER


# --------------------------------------------------------------------------- recordings
def test_rolling_buffer_resizes_and_limits_window() -> None:
    buffer = RollingFrameBuffer(max_seconds=1.0, max_width=320)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :, 1] = 200
    for i in range(20):
        buffer.push(i * 0.1, frame)
    frames = buffer.snapshot(0.5)
    assert frames
    assert all(f.shape == (240, 320, 3) for f in frames)
    assert 1.0 <= buffer.fps() <= 30.0


def test_event_clip_recorder_writes_readable_mp4_links_and_dedupes(tmp_path: Path) -> None:
    db = Database(tmp_path / "rec.db")
    start = datetime(2026, 2, 10, 9, 0, 0)
    session_id = db.create_session(
        "CLASSROOM", "Classroom session (1 student)", "Maths Test", 60, settings={},
        started_at="2026-02-10 09:00:00", status="active", classroom=True,
        roster=[{"student_id": "S001", "name": "Asha Verma", "attendance_status": "Present", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1"}],
    )
    event_id = db.add_event(
        {
            "session_id": session_id, "student_id": "S001", "student_name": "Asha Verma",
            "exam_name": "Maths Test", "event_type": EVENT_MOBILE_PHONE,
            "event_detail": "Visible phone in seat R1C1.", "event_date": "2026-02-10",
            "timestamp": "2026-02-10 09:00:05", "end_timestamp": "2026-02-10 09:00:05",
            "duration_seconds": 0.0, "confidence": 0.9, "review_status": REVIEW_TEACHER,
            "seat_number": "R1C1", "tracking_id": "3", "association_status": "face_recognition",
        }
    )
    event = db.get_event(event_id)
    recordings_dir = tmp_path / "recordings"
    recorder = EventClipRecorder(
        recordings_dir=recordings_dir, db=db, enabled=True, pre_seconds=0.6, post_seconds=0.6,
        max_width=320, exam_dir="Maths Test",
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :, 0] = 80
    frame[:, :, 1] = 160
    t = 0.0
    while t < 0.95:
        recorder.submit_frame(t, frame)
        t += 0.05
    job = recorder.start_event_recording(event, now=1.0)
    assert job is not None
    assert recorder.start_event_recording(event, now=1.0) is None  # deduplicated per event
    while t <= 1.7:
        recorder.submit_frame(t, frame)
        t += 0.05
    recorder.finish_all(timeout=5.0)
    summaries = recorder.job_summaries()
    assert len(summaries) == 1 and summaries[0]["status"] == "saved", summaries
    stored = db.get_event(event_id)["recording_path"]
    assert stored
    path = resolve_recording_path(stored)
    assert path is not None and path.exists() and path.stat().st_size > 0
    assert path.suffix == ".mp4"
    assert "seat-R1C1" in path.name and "track-3" in path.name and "S001" in str(path.parent)
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        ok, clip_frame = capture.read()
        assert ok and clip_frame is not None and clip_frame.shape[1] == 320
    finally:
        capture.release()
    assert event_id in recorder.recorded_paths()


def test_recording_disabled_and_retention_cleanup(tmp_path: Path) -> None:
    class DummyDB:
        pass

    disabled = EventClipRecorder(recordings_dir=tmp_path / "rec", db=DummyDB(), enabled=False)
    disabled.submit_frame(0.0, np.zeros((60, 80, 3), dtype=np.uint8))
    assert disabled.start_event_recording({"id": 1, "event_type": EVENT_MOBILE_PHONE}, 0.0) is None
    assert disabled.recording_state(0.0)["value"] == "Recording off"

    folder = tmp_path / "cleanup"
    old_dir = folder / "Exam" / "S001"
    old_dir.mkdir(parents=True)
    old_clip = old_dir / "old.mp4"
    new_clip = old_dir / "new.mp4"
    old_clip.write_bytes(b"old")
    new_clip.write_bytes(b"new")
    now = time.time()
    old_stamp = now - 40 * 86400
    os.utime(old_clip, (old_stamp, old_stamp))
    removed = cleanup_expired_recordings(folder, retention_days=30, now=now)
    assert removed == [str(old_clip)]
    assert not old_clip.exists() and new_clip.exists()


# --------------------------------------------------------------------------- database + Excel
def test_teacher_review_and_identity_confirmation_persist(tmp_path: Path) -> None:
    db = Database(tmp_path / "confirm.db")
    session_id = db.create_session("CLASSROOM", "Classroom session", "Maths Test", 60, classroom=True)
    event_id = db.add_event(
        {
            "session_id": session_id, "student_id": "", "student_name": "Unidentified student",
            "exam_name": "Maths Test", "event_type": EVENT_SUSTAINED_DOWNWARD_HEAD,
            "event_detail": "Head lowered.", "event_date": "2026-02-10",
            "timestamp": "2026-02-10 09:10:00", "end_timestamp": "2026-02-10 09:10:04",
            "duration_seconds": 4.0, "confidence": 0.8, "review_status": REVIEW_TEACHER,
            "seat_number": "R1C2", "tracking_id": "7", "association_status": "unidentified",
        }
    )
    assert db.update_event_review_status(event_id, REVIEW_NORMAL) is True
    assert db.get_event(event_id)["review_status"] == REVIEW_NORMAL
    with pytest.raises(ValueError):
        db.update_event_review_status(event_id, "Cheating")
    assert db.update_event_identity(event_id, "S002", "Ravi Kumar", "R1C2", confirmed_by_teacher=True) is True
    event = db.get_event(event_id)
    assert event["student_id"] == "S002" and event["student_name"] == "Ravi Kumar"
    assert event["association_status"] == "confirmed_by_teacher"
    assert db.update_event_identity(99999, "S002", "Ravi Kumar") is False


def test_classroom_excel_report_fields_metrics_and_no_biometrics(tmp_path: Path) -> None:
    db = Database(tmp_path / "excel.db")
    db.upsert_student("S001", "Asha Verma")
    db.upsert_student("S002", "Ravi Kumar")
    roster = [
        {"student_id": "S001", "name": "Asha Verma", "attendance_status": "Present", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1"},
        {"student_id": "S002", "name": "Ravi Kumar", "attendance_status": "Present", "seat_id": "R1C2", "seat_label": "Row 1, Seat 2"},
    ]
    session_id = db.create_session(
        "CLASSROOM", "Classroom session (2 students)", "Maths Test", 60,
        settings=AppSettings().to_dict(), started_at="2026-02-10 09:00:00", status="active",
        seat_number="R1C1, R1C2", attendance_status="2 present of 2 students (2026-02-10)",
        attendance_source="sqlite: attendance.db", roster=roster, classroom=True,
    )
    clip = tmp_path / "recordings" / "Exam" / "S001" / "clip.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"fake")
    phone_id = db.add_event(
        {
            "session_id": session_id, "student_id": "S001", "student_name": "Asha Verma",
            "exam_name": "Maths Test", "event_type": EVENT_MOBILE_PHONE,
            "event_detail": "Visible mobile phone detected in seat R1C1.", "event_date": "2026-02-10",
            "timestamp": "2026-02-10 09:05:00", "end_timestamp": "2026-02-10 09:05:06",
            "duration_seconds": 6.0, "confidence": 0.91, "review_status": REVIEW_TEACHER,
            "seat_number": "R1C1", "tracking_id": "3", "recording_path": str(clip),
            "association_status": "face_recognition",
        }
    )
    head_id = db.add_event(
        {
            "session_id": session_id, "student_id": "", "student_name": "Unidentified student",
            "exam_name": "Maths Test", "event_type": EVENT_SUSTAINED_DOWNWARD_HEAD,
            "event_detail": "Head lowered.", "event_date": "2026-02-10",
            "timestamp": "2026-02-10 09:10:00", "end_timestamp": "2026-02-10 09:10:04",
            "duration_seconds": 4.0, "confidence": 0.78, "review_status": REVIEW_TEACHER,
            "seat_number": "R1C2", "tracking_id": "7", "association_status": "unidentified",
        }
    )
    db.update_event_review_status(head_id, REVIEW_NORMAL)
    db.update_event_identity(phone_id, "S001", "Asha Verma", "R1C1", confirmed_by_teacher=True)
    db.end_session(session_id, ended_at="2026-02-10 10:00:00", status="completed")

    session = db.get_session(session_id)
    events = db.get_events(session_id)
    summary = compute_summary(session, events)
    assert summary["total_events"] == 2
    assert summary["events_reviewed_normal"] == 1
    assert summary["events_unresolved"] == 1
    assert summary["events_with_recordings"] == 1
    assert summary["events_unconfirmed_identity"] == 1  # the unidentified head event

    path = export_exam_report(session_id, db, output_dir=tmp_path / "reports")
    wb = load_workbook(path)
    try:
        assert wb.sheetnames == list(SHEET_NAMES)
        ws1 = wb[SHEET_STUDENT]
        fields = {
            ws1.cell(row=row, column=1).value: ws1.cell(row=row, column=2).value
            for row in range(5, ws1.max_row + 1) if ws1.cell(row=row, column=1).value
        }
        assert fields["Student Name"] == "Classroom session (2 students)"
        assert fields["Student ID"] == "CLASSROOM"
        assert fields["Attendance Status"] == "2 present of 2 students (2026-02-10)"
        assert fields["Seat Number"] == "R1C1, R1C2"
        assert fields["Students in Session"] == 2
        assert fields["Attendance Source"] == "sqlite: attendance.db"

        ws2 = wb[SHEET_EVENTS]
        headers = [ws2.cell(row=4, column=c).value for c in range(1, len(EVENT_COLUMNS) + 1)]
        assert headers == EVENT_COLUMNS
        rows = [row for row in ws2.iter_rows(min_row=5, values_only=True) if row[0] is not None]
        assert len(rows) == 2
        phone_row, head_row = rows
        assert phone_row[0] == "Asha Verma" and phone_row[1] == "S001"
        assert phone_row[2] == "Mobile phone detected"
        assert phone_row[9] == REVIEW_TEACHER
        assert phone_row[10] == "R1C1" and phone_row[11] == "3"
        assert phone_row[12] == "clip.mp4"
        assert phone_row[13] == "Present"
        assert phone_row[14] == "confirmed_by_teacher"
        assert head_row[0] == "Unidentified student" and head_row[1] in ("", None)
        assert head_row[2] == "Sustained downward head movement"
        assert head_row[9] == REVIEW_NORMAL
        assert head_row[10] == "R1C2" and head_row[11] == "7"
        assert head_row[13] in ("Unidentified", "", None)

        ws3 = wb[SHEET_SUMMARY]
        metrics = {}
        for row in range(5, ws3.max_row + 1):
            key = ws3.cell(row=row, column=1).value
            if key and ws3.cell(row=row, column=2).value is not None:
                metrics[key] = ws3.cell(row=row, column=2).value
        assert metrics["Total Monitoring Events"] == 2
        assert metrics["Events Reviewed (Normal)"] == 1
        assert metrics["Unresolved Events"] == 1
        assert metrics["Events with Recordings"] == 1
        assert metrics["Events with Unconfirmed Student Identity"] == 1

        # Privacy: no face templates or embeddings are written to the workbook.
        all_text = " ".join(
            str(cell.value).lower()
            for sheet in wb.worksheets
            for row in sheet.iter_rows()
            for cell in row
            if cell.value is not None
        )
        for forbidden in ("embedding", "face_samples", "512-d"):
            assert forbidden not in all_text
    finally:
        wb.close()
