"""Runtime verification for the classroom monitoring app.

Checks installed versions, model files, attendance integration, existing face
recognizer availability, pose/object models on a blank frame, and a short live
camera run through the classroom controller with a temporary database, seating
chart, recordings folder, and Excel export.

Usage (from the project folder):
    python scripts/verify_system.py
    python scripts/verify_system.py --camera-seconds 6
    python scripts/verify_system.py --skip-camera
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

import config  # noqa: E402
from config import (  # noqa: E402
    POSE_MODEL_PATH,
    AppSettings,
    posture_thresholds_for,
)
from database.database import Database  # noqa: E402
from detection.object_detection import ClassroomObjectDetector  # noqa: E402
from detection.pose_tracker import YoloPoseTracker  # noqa: E402
from integration.attendance import load_attendance_snapshot  # noqa: E402
from integration.face_identity import (  # noqa: E402
    FaceIdentityEngine,
    load_attendance_recognizer,
    load_face_gallery,
)
from monitoring.classroom_map import ClassroomMap  # noqa: E402
from monitoring.monitoring_controller import (  # noqa: E402
    MonitoringController,
    probe_camera,
)
from reports.excel_exporter import EVENT_COLUMNS, SHEET_NAMES, export_exam_report  # noqa: E402


def check_versions() -> None:
    import customtkinter
    import insightface
    import mediapipe
    import onnxruntime
    import openpyxl
    import pandas
    import torch
    import ultralytics

    print("Runtime versions")
    print(f"  Python       {sys.version.split()[0]}")
    print(f"  OpenCV       {cv2.__version__}")
    print(f"  MediaPipe    {mediapipe.__version__}")
    print(f"  Ultralytics  {ultralytics.__version__}")
    print(f"  PyTorch      {torch.__version__}")
    print(f"  NumPy        {np.__version__}")
    print(f"  Pandas       {pandas.__version__}")
    print(f"  OpenPyXL     {openpyxl.__version__}")
    print(f"  CustomTk     {customtkinter.__version__}")
    print(f"  InsightFace  {getattr(insightface, '__version__', 'unknown')}")
    print(f"  ONNX Runtime {onnxruntime.__version__}")
    print(f"  Object model {'found' if config.YOLO_MODEL_PATH.is_file() else 'MISSING'} ({config.YOLO_MODEL_PATH})")
    print(f"  Pose model   {'found' if POSE_MODEL_PATH.is_file() else 'MISSING'} ({POSE_MODEL_PATH})")


def check_integration_primitives() -> list[str]:
    failures: list[str] = []
    print("\nAttendance integration and model checks")
    try:
        snapshot = load_attendance_snapshot()
        status = snapshot.summary_text() if snapshot.available else snapshot.error
        print(f"  Attendance source: {snapshot.kind} | {status}")
        if not snapshot.available:
            failures.append(f"Attendance source could not be read: {snapshot.error}")
    except Exception as exc:
        failures.append(f"Attendance source check failed: {exc}")

    module, error = load_attendance_recognizer()
    if module is None:
        failures.append(f"Attendance recognizer could not be imported: {error}")
        print(f"  Attendance recognizer: FAIL ({error})")
    else:
        has_api = hasattr(module, "FaceEngine") and hasattr(module, "match_embedding")
        print(f"  Attendance recognizer: imported from {config.ATTENDANCE_RECOGNIZER_PATH} (API ok: {has_api})")
        if not has_api:
            failures.append("Attendance recognizer does not expose FaceEngine and match_embedding.")

    gallery = load_face_gallery()
    print(f"  Enrolled face samples: {gallery.count}" + (f" ({gallery.error})" if gallery.error else ""))
    engine = FaceIdentityEngine()
    loaded = engine.load()
    if loaded:
        print(f"  Face identity engine: ready with {engine.gallery_count} enrolled face sample(s)")
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        print(f"  Face detection on blank frame: {len(engine.detect(blank))} face(s)")
    else:
        print(f"  Face identity engine: inactive ({engine.error})")
        if gallery.count == 0 and module is not None:
            print("    Note: monitoring runs with all students unidentified until the attendance app enrolls faces.")
        else:
            failures.append(f"Face identity engine could not start: {engine.error}")

    try:
        pose = YoloPoseTracker(confidence=0.30)
        pose.load()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = pose.process(blank)
        print(f"  Pose model on blank frame: {result.count} person(s), error={result.error or 'none'}")
        if result.error:
            failures.append(f"Pose model failed on a blank frame: {result.error}")
        pose.close()
    except Exception as exc:
        failures.append(f"Pose model could not load: {exc}")
        print(f"  Pose model: FAIL ({exc})")

    try:
        objects = ClassroomObjectDetector(phone_confidence=0.45)
        objects.load()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        obj_result = objects.detect(blank)
        print(f"  Object model on blank frame: phones={len(obj_result.phones)}, error={obj_result.error or 'none'}")
        if obj_result.error:
            failures.append(f"Object model failed on a blank frame: {obj_result.error}")
    except Exception as exc:
        failures.append(f"Object model could not load: {exc}")
        print(f"  Object model: FAIL ({exc})")

    cfg = posture_thresholds_for(0.55)
    print(
        "  Posture defaults (sensitivity 0.55): "
        f"sustained {cfg.sustained_seconds:.2f}s, repeat {cfg.repeat_count}, "
        f"hand raise {cfg.hand_raise_episodes}, seat absence {cfg.seat_absence_seconds:.2f}s"
    )
    return failures


def check_live_camera(seconds: float = 6.0) -> list[str]:
    """Run a real classroom session briefly with temporary files and export the report."""
    failures: list[str] = []
    print("\nLive classroom camera and controller check")
    settings = AppSettings()

    with tempfile.TemporaryDirectory(prefix="sem_verify_") as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "verify.db")
        db.upsert_student("VERIFY-001", "Verification Student")
        classroom = ClassroomMap()
        classroom.generate_grid(1, 1)
        classroom.assign("R1C1", "VERIFY-001", "Verification Student")
        roster = [
            {
                "student_id": "VERIFY-001",
                "name": "Verification Student",
                "attendance_status": "Present (verification)",
                "seat_id": "R1C1",
                "seat_label": classroom.seat_label("R1C1"),
            }
        ]
        session_id = db.create_session(
            "CLASSROOM", "Classroom session (1 student)", "Camera Verification", 5,
            settings=settings.to_dict(), status="initializing",
            seat_number="R1C1", attendance_status="1 present of 1 students (verification)",
            attendance_source="temporary verification roster", roster=roster, classroom=True,
            subject="Verification", reading_time_minutes=1,
        )
        controller = MonitoringController(
            db, session_id, settings,
            classroom_map=classroom,
            recordings_dir=tmp_path / "recordings",
        )

        def wait_phase(targets: tuple[str, ...], timeout: float = 60.0) -> dict:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                snap_now = controller.get_snapshot()
                if snap_now.get("fatal_error") or snap_now.get("phase") in targets or snap_now.get("phase") == "ended":
                    return snap_now
                time.sleep(0.1)
            return controller.get_snapshot()

        controller.start()
        snap = wait_phase(("attendance",))
        attendance_ready = snap.get("phase") == "attendance"
        if snap.get("fatal_error"):
            failures.append(f"Live camera failed: {snap['fatal_error']}")
        elif not attendance_ready:
            failures.append(f"Session did not reach the attendance phase: {snap.get('phase')!r}")
        else:
            counts = snap.get("attendance_counts") or {}
            print(f"  Attendance phase active: {counts} "
                  f"(roster={len(snap.get('attendance_roster') or [])})")
        reading_ready = False
        if attendance_ready and not failures:
            if not controller.start_reading():
                failures.append("start_reading() was rejected in the attendance phase.")
            else:
                snap = wait_phase(("reading", "awaiting_monitoring"))
                reading_ready = snap.get("phase") in ("reading", "awaiting_monitoring")
                if not reading_ready:
                    failures.append(f"start_reading() did not enter reading time: {snap.get('phase')!r}")
                else:
                    print(f"  Reading phase active: phase={snap.get('phase')} "
                          f"reading_remaining={snap.get('reading_remaining_seconds')}s")
        ready = False
        if reading_ready and not failures:
            if not controller.start_monitoring():
                failures.append("start_monitoring() was rejected after the reading phase.")
            else:
                snap = wait_phase(("monitoring",))
                ready = snap.get("phase") == "monitoring"
                if not ready:
                    failures.append(f"start_monitoring() did not start monitoring: {snap.get('phase')!r}")

        if ready and not failures:
            start = time.monotonic()
            iterations = 0
            frames = 0
            active_fps = 0.0
            while time.monotonic() - start < seconds:
                snap = controller.get_snapshot()
                iterations += 1
                if snap.get("frame") is not None:
                    frames += 1
                if snap.get("fps"):
                    active_fps = float(snap["fps"])
                if snap.get("phase") == "ended":
                    break
                time.sleep(0.15)
            stop_started = time.monotonic()
            stopped = controller.stop(timeout=15.0)
            stop_elapsed = time.monotonic() - stop_started
            snap = controller.get_snapshot()
            stored = db.get_events(session_id)
            session = db.get_session(session_id)
            print(f"  Monitoring active: {ready}; snapshots with frames: {frames}/{iterations}")
            print(f"  Processing FPS while active: {active_fps:.1f}  (snapshot polls: {iterations} in {seconds:.1f}s)")
            print(f"  Face recognition available: {snap.get('face_recognition_available')} ({snap.get('face_recognition_error') or 'ok'})")
            print(f"  Status cards: students={snap.get('students', {}).get('value')!r} "
                  f"seating={snap.get('seating', {}).get('value')!r} phone={snap.get('phone', {}).get('value')!r}")
            print(f"  stop() returned {stopped} in {stop_elapsed:.2f}s; phase={snap.get('phase')}; session status={session.get('status')}")
            print(f"  Stored events during brief run: {len(stored)}")
            if not stopped or snap.get("phase") != "ended":
                failures.append("Controller did not stop cleanly.")
            if frames == 0:
                failures.append("No camera frames reached the snapshot during live monitoring.")
            if session.get("status") not in ("completed", "time_expired"):
                failures.append(f"Unexpected session status after stop: {session.get('status')}")
            if snap.get("fatal_error"):
                failures.append(f"Live monitoring error: {snap['fatal_error']}")
            if not probe_camera(settings.camera_index):
                failures.append("Camera could not be opened again after stop; release may have failed.")
            else:
                print("  Camera re-opened successfully after stop (released properly).")

            report_path = export_exam_report(session_id, db, output_dir=tmp_path / "reports")
            workbook = load_workbook(report_path)
            try:
                if workbook.sheetnames != list(SHEET_NAMES):
                    failures.append(f"Unexpected workbook sheets: {workbook.sheetnames}")
                ws = workbook["Monitoring Events"]
                headers = [ws.cell(row=4, column=c).value for c in range(1, len(EVENT_COLUMNS) + 1)]
                if headers != EVENT_COLUMNS:
                    failures.append(f"Unexpected event columns: {headers}")
                if "Student Roster" not in workbook.sheetnames:
                    failures.append("Student Roster sheet is missing from the report.")
            finally:
                workbook.close()
            print(f"  Excel report from live session: {report_path.name} ({report_path.stat().st_size} bytes)")
        elif not failures:
            failures.append("Monitoring did not reach the active phase in time.")
            controller.stop(timeout=5.0)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify camera, models, integrations, controller, and Excel export.")
    parser.add_argument("--skip-camera", action="store_true", help="Skip the live webcam test.")
    parser.add_argument("--camera-seconds", type=float, default=6.0, help="Duration of the live camera check.")
    args = parser.parse_args()

    check_versions()
    failures: list[str] = []
    failures.extend(check_integration_primitives())

    if not args.skip_camera:
        failures.extend(check_live_camera(max(2.0, args.camera_seconds)))
    else:
        print("\nLive camera check skipped by request.")

    print("\nVerification summary")
    if failures:
        for failure in failures:
            print(f"  FAIL: {failure}")
        print(f"Result: {len(failures)} check(s) failed.")
        return 1
    print("Result: all requested checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
