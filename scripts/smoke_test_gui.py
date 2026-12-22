"""Automated end-to-end GUI smoke test for the classroom workflow.

Creates a temporary attendance database, classroom map, recordings folder, and
application database, opens the real window, and walks through:

Dashboard -> Camera & Class (class name + live preview) -> Examination Setup
(auto-assigned seats from attendance) -> Live Monitoring (real short camera
session) -> Summary -> seeded classroom session (review status, confirm student,
play recording, Excel export) -> Examination History -> Settings.

Message boxes and external file opening are patched so the test never blocks.
Nothing is saved outside the temporary folder unless ``--screenshots-dir`` is given.

Usage (from the project folder):
    python scripts/smoke_test_gui.py
    python scripts/smoke_test_gui.py --screenshots-dir "C:/temp/gui_shots"
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402


def _pump(app, seconds: float = 0.0, until=None, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + (timeout if until is not None else seconds)
    while time.monotonic() < deadline:
        try:
            if app.state() == "iconic":
                app.deiconify()
        except Exception:
            pass
        app.update()
        if until is not None and until():
            return True
        time.sleep(0.02)
    if until is not None:
        app.update()
        return bool(until())
    return True


def _make_attendance_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE students (id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT UNIQUE, name TEXT, created TEXT);
        CREATE TABLE attendance (id INTEGER PRIMARY KEY AUTOINCREMENT, student_fk INTEGER, date TEXT, time TEXT);
        CREATE TABLE face_samples (id INTEGER PRIMARY KEY AUTOINCREMENT, student_fk INTEGER, embedding BLOB);
        INSERT INTO students (student_id, name, created) VALUES ('S001', 'Asha Verma', '2026-01-01');
        INSERT INTO students (student_id, name, created) VALUES ('S002', 'Ravi Kumar', '2026-01-01');
        """
    )
    conn.commit()
    conn.close()


def _seed_classroom_session(db, settings: dict, clip_path: Path) -> tuple[int, int]:
    """Add one completed classroom session with 6 events. Returns (session_id, unidentified_event_id)."""
    db.upsert_student("S001", "Asha Verma")
    db.upsert_student("S002", "Ravi Kumar")
    roster = [
        {"student_id": "S001", "name": "Asha Verma", "attendance_status": "Present", "seat_id": "R1C1", "seat_label": "Row 1, Seat 1"},
        {"student_id": "S002", "name": "Ravi Kumar", "attendance_status": "Present", "seat_id": "R1C2", "seat_label": "Row 1, Seat 2"},
    ]
    start, end = "2026-12-18 10:00:00", "2026-12-18 10:58:42"
    session_id = db.create_session(
        "CLASSROOM", "Classroom session (2 students)", "Mathematics Final", 60,
        settings=settings, started_at=start, status="active",
        seat_number="R1C1, R1C2", attendance_status="2 present of 2 students (2026-12-18)",
        attendance_source="sqlite: attendance.db", roster=roster, classroom=True,
    )
    rows = [
        {
            "event_type": "MOBILE_PHONE_DETECTED", "student_id": "S001", "student_name": "Asha Verma",
            "event_detail": "Visible mobile phone detected (86%) in seat R1C1.", "timestamp": "2026-12-18 10:07:00",
            "end_timestamp": "2026-12-18 10:07:11", "duration_seconds": 11.0, "confidence": 0.86,
            "review_status": "Requires Teacher Verification", "seat_number": "R1C1", "tracking_id": "4",
            "association_status": "face_recognition", "recording_path": str(clip_path),
        },
        {
            "event_type": "MULTIPLE_PEOPLE", "student_id": "S002", "student_name": "Ravi Kumar",
            "event_detail": "2 people detected in seat R1C2.", "timestamp": "2026-12-18 10:15:05",
            "end_timestamp": "2026-12-18 10:15:14", "duration_seconds": 9.0, "confidence": 0.80,
            "review_status": "Requires Teacher Verification", "seat_number": "R1C2", "tracking_id": "",
            "association_status": "seat_assignment", "recording_path": "",
        },
        {
            "event_type": "SUSTAINED_DOWNWARD_HEAD", "student_id": "", "student_name": "Unidentified student",
            "event_detail": "Sustained downward head position (7.0 s).", "timestamp": "2026-12-18 10:25:00",
            "end_timestamp": "2026-12-18 10:25:07", "duration_seconds": 7.0, "confidence": 0.79,
            "review_status": "Requires Teacher Verification", "seat_number": "R1C2", "tracking_id": "7",
            "association_status": "unidentified", "recording_path": "",
        },
        {
            "event_type": "REPEATED_SIDEWAYS_HEAD", "student_id": "S001", "student_name": "Asha Verma",
            "event_detail": "Repeated sideways head movement.", "timestamp": "2026-12-18 10:33:00",
            "end_timestamp": "2026-12-18 10:33:09", "duration_seconds": 9.0, "confidence": 0.82,
            "review_status": "Flagged for Review", "seat_number": "R1C1", "tracking_id": "4",
            "association_status": "face_recognition", "recording_path": "",
        },
        {
            "event_type": "REPEATED_HAND_MOVEMENT", "student_id": "S002", "student_name": "Ravi Kumar",
            "event_detail": "Repeated visible hand raises (visible wrists only).", "timestamp": "2026-12-18 10:37:40",
            "end_timestamp": "2026-12-18 10:37:45", "duration_seconds": 5.5, "confidence": 0.81,
            "review_status": "Flagged for Review", "seat_number": "R1C2", "tracking_id": "7",
            "association_status": "face_recognition", "recording_path": "",
        },
        {
            "event_type": "INSUFFICIENT_CAMERA_VISIBILITY", "student_id": "", "student_name": "Unidentified student",
            "event_detail": "Insufficient visual coverage.", "timestamp": "2026-12-18 10:52:30",
            "end_timestamp": "2026-12-18 10:52:34", "duration_seconds": 4.0, "confidence": None,
            "review_status": "Requires Teacher Verification", "seat_number": "R1C3", "tracking_id": "9",
            "association_status": "conflict", "recording_path": "",
        },
    ]
    unidentified_id = 0
    for row in rows:
        event = {
            "session_id": session_id, "student_id": row["student_id"], "student_name": row["student_name"],
            "exam_name": "Mathematics Final", "event_type": row["event_type"], "event_detail": row["event_detail"],
            "event_date": row["timestamp"][:10], "timestamp": row["timestamp"], "end_timestamp": row["end_timestamp"],
            "duration_seconds": row["duration_seconds"], "confidence": row["confidence"],
            "review_status": row["review_status"], "seat_number": row["seat_number"],
            "tracking_id": row["tracking_id"], "recording_path": row["recording_path"],
            "association_status": row["association_status"],
        }
        event_id = db.add_event(event)
        if row["event_type"] == "SUSTAINED_DOWNWARD_HEAD":
            unidentified_id = event_id
    db.end_session(session_id, ended_at=end, status="completed")
    return session_id, unidentified_id


def run_smoke(screenshots_dir: Path | None = None) -> int:
    import customtkinter as ctk
    from PIL import ImageGrab

    from config import AppSettings
    from database.database import Database
    from ui.app import ExamMonitorApp

    steps: list[str] = []
    callback_errors: list[str] = []
    dialog_calls: list[tuple[str, str]] = []
    app = None
    failures: list[str] = []
    opened_paths: list[Path] = []

    def fake_open_path(path):
        opened_paths.append(Path(path))
        return True

    def visible_button(app_window, text: str):
        found = []

        def walk(widget):
            for child in widget.winfo_children():
                if isinstance(child, ctk.CTkButton):
                    try:
                        mapped = bool(child.winfo_ismapped())
                        label = " ".join(str(child.cget("text")).split())
                    except Exception:
                        mapped, label = False, ""
                    if mapped and label == text:
                        found.append(child)
                walk(child)

        walk(app_window)
        return found[0] if found else None

    def click(app_window, text: str, where: str = "") -> bool:
        try:
            if app_window.state() in ("iconic", "withdrawn"):
                app_window.deiconify()
                app_window.lift()
        except Exception:
            pass
        app_window.update()
        button = visible_button(app_window, text)
        if button is None:
            labels = []
            def collect(widget):
                for child in widget.winfo_children():
                    if isinstance(child, ctk.CTkButton):
                        try:
                            labels.append((str(child.cget("text")), bool(child.winfo_ismapped())))
                        except Exception:
                            pass
                    collect(child)
            collect(app_window)
            failures.append(
                f"Button not found or not visible: {text!r} ({where}); screen={app_window.current_screen_name!r}; "
                f"state={app_window.state()}; buttons={labels}"
            )
            return False
        button.invoke()
        app_window.update()
        return True

    def screenshot(app_window, name: str) -> None:
        if screenshots_dir is None:
            return
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        try:
            app_window.lift()
            app_window.attributes("-topmost", True)
            app_window.update()
            time.sleep(0.25)
            app_window.update()
            full = ImageGrab.grab()
            scale_x = full.width / float(app_window.winfo_screenwidth())
            scale_y = full.height / float(app_window.winfo_screenheight())
            x, y = app_window.winfo_rootx(), app_window.winfo_rooty()
            w, h = app_window.winfo_width(), app_window.winfo_height()
            left = max(0, int(round(x * scale_x)))
            top = max(0, int(round(y * scale_y)))
            right = min(full.width, int(round((x + w) * scale_x)))
            bottom = min(full.height, int(round((y + h) * scale_y)))
            image = full.crop((left, top, right, bottom))
            image.save(screenshots_dir / f"{name}.png")
            steps.append(f"screenshot {name} ({image.width}x{image.height})")
            app_window.attributes("-topmost", False)
        except Exception as exc:
            try:
                app_window.attributes("-topmost", False)
            except Exception:
                pass
            steps.append(f"screenshot {name} skipped: {exc}")

    def fake_askyesno(title=None, message=None, **options):
        dialog_calls.append(("askyesno", str(title or "")))
        return str(title or "") in ("End examination", "Start monitoring")

    def fake_error(title=None, message=None, **options):
        dialog_calls.append(("error", f"{title}: {message}"))

    def fake_info(title=None, message=None, **options):
        dialog_calls.append(("info", f"{title}: {message}"))

    def fake_warning(title=None, message=None, **options):
        dialog_calls.append(("warning", f"{title}: {message}"))

    with tempfile.TemporaryDirectory(prefix="sem_gui_smoke_") as tmp:
        tmp_path = Path(tmp)
        original_reports_dir = config.REPORTS_DIR
        original_recordings_dir = config.RECORDINGS_DIR
        original_map_path = config.CLASSROOM_MAP_PATH
        config.REPORTS_DIR = tmp_path / "generated_reports"
        config.RECORDINGS_DIR = tmp_path / "recordings"
        config.CLASSROOM_MAP_PATH = tmp_path / "classroom_map.json"
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        attendance_db = tmp_path / "attendance.db"
        _make_attendance_db(attendance_db)
        db = Database(tmp_path / "smoke.db")
        settings_path = tmp_path / "settings.json"
        clip_path = config.RECORDINGS_DIR / "Mathematics_Final" / "S001" / "clip.mp4"
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        clip_path.write_bytes(b"clip")
        initial_settings = AppSettings(attendance_source_path=str(attendance_db))

        try:
            with patch("tkinter.messagebox.askyesno", side_effect=fake_askyesno), \
                 patch("tkinter.messagebox.showerror", side_effect=fake_error), \
                 patch("tkinter.messagebox.showinfo", side_effect=fake_info), \
                 patch("tkinter.messagebox.showwarning", side_effect=fake_warning), \
                 patch("ui.examination_summary.open_local_path", side_effect=fake_open_path), \
                 patch("ui.live_monitoring.open_local_path", side_effect=fake_open_path), \
                 patch("ui.reports.open_local_path", side_effect=fake_open_path):
                ctk.set_appearance_mode("dark")
                ctk.set_default_color_theme("blue")
                app = ExamMonitorApp(db=db, settings=initial_settings, settings_path=settings_path)
                app.report_callback_exception = lambda exc, val, tb: callback_errors.append(
                    "".join(traceback.format_exception(exc, val, tb))
                )
                _pump(app, 1.6)
                if app.current_screen_name != "dashboard":
                    failures.append("Application did not open on the dashboard.")
                steps.append("dashboard loaded")
                screenshot(app, "01_dashboard")

                # ---- Dashboard quick actions and sidebar navigation ----
                click(app, "Refresh Status", "dashboard")
                _pump(app, 0.8)
                click(app, "Open Setup", "dashboard")
                _pump(app, 0.3)
                if app.current_screen_name != "registration":
                    failures.append("Dashboard Open Setup did not open Examination Setup.")
                click(app, "Back to Dashboard", "registration")
                _pump(app, 0.4)
                click(app, "View History", "dashboard")
                _pump(app, 0.3)
                if app.current_screen_name != "reports":
                    failures.append("Dashboard View History did not open Examination History.")
                click(app, "Dashboard", "sidebar")
                _pump(app, 0.4)
                if app.current_screen_name != "dashboard":
                    failures.append("Sidebar Dashboard did not return to the dashboard.")
                click(app, "Open Settings", "dashboard")
                _pump(app, 0.3)
                if app.current_screen_name != "settings":
                    failures.append("Dashboard Open Settings did not open Settings.")
                click(app, "Dashboard", "sidebar")
                _pump(app, 0.4)
                if app.current_screen_name != "dashboard":
                    failures.append("Sidebar Dashboard did not return to the dashboard.")
                click(app, "Calibrate", "dashboard")
                _pump(app, 0.4)
                if app.current_screen_name != "calibration":
                    failures.append("Dashboard Calibrate did not open Camera & Class.")
                steps.append("dashboard quick actions and sidebar navigation worked")

                # ---- Camera & Class: class name + preview (no grid) ----
                calibration = app._screens["calibration"]
                calibration.class_var.set("Class 10-A")
                click(app, "Save Class", "calibration")
                _pump(app, 0.3)
                if config.CLASSROOM_MAP_PATH.is_file():
                    saved_map = json.loads(config.CLASSROOM_MAP_PATH.read_text(encoding="utf-8"))
                    if saved_map.get("class_name") != "Class 10-A":
                        failures.append(f"Class name was not saved: {saved_map.get('class_name')!r}")
                    if saved_map.get("seats"):
                        failures.append("Save Class still stored a seat grid.")
                else:
                    failures.append("Save Class did not save the classroom map.")
                steps.append("class name saved without a seat grid")
                screenshot(app, "02_calibration")

                click(app, "Start Preview", "calibration")
                preview_ok = _pump(
                    app,
                    until=lambda: str(calibration.preview_status.cget("text")).startswith("Preview active")
                    or "issue" in str(calibration.preview_status.cget("text")).lower()
                    or "could not" in str(calibration.preview_status.cget("text")).lower(),
                    timeout=35.0,
                )
                preview_text = str(calibration.preview_status.cget("text"))
                if not preview_ok or not preview_text.startswith("Preview active"):
                    failures.append(f"Calibration preview did not become active: {preview_text!r}")
                else:
                    steps.append(f"calibration preview active; {calibration.people_label.cget('text')}")
                    screenshot(app, "03_calibration_preview")
                click(app, "Stop Preview", "calibration")
                _pump(app, until=lambda: not calibration._previewing, timeout=8.0)
                if calibration._previewing:
                    failures.append("Calibration preview did not stop cleanly.")
                else:
                    steps.append("calibration preview stopped and camera released")

                # ---- Examination Setup: roster from Attendify, consent ----
                app.navigate("registration", force=True)
                _pump(app, 0.4)
                registration = app._screens["registration"]
                if registration._snapshot is None or registration._snapshot.total_count != 2:
                    failures.append("Examination Setup did not load the 2 attendance students.")
                if "Class 10-A" not in str(registration.class_label.cget("text")):
                    failures.append(f"Examination Setup did not show the saved class: {registration.class_label.cget('text')!r}")
                registration.exam_var.set("Automated Classroom Check")
                registration.subject_var.set("Mathematics")
                registration.date_var.set("2026-12-22")
                registration.reading_var.set("0")
                registration.duration_var.set("5")
                registration.consent_var.set(False)
                registration._start_clicked()
                app.update()
                if app.current_screen_name != "registration" or "Consent" not in str(registration.error_label.cget("text")):
                    failures.append("Examination Setup did not enforce the consent confirmation.")
                registration.consent_var.set(True)
                _pump(app, 0.2)
                screenshot(app, "04_setup")
                click(app, "Start Attendance →", "registration")
                _pump(app, 0.3)

                if app.current_screen_name != "live" or app.controller is None:
                    failures.append("Start Attendance did not open the live screen.")
                else:
                    steps.append("examination setup submitted; attendance phase requested")

                    def phase_in(targets: tuple) -> bool:
                        controller = app.controller
                        if controller is None:
                            return True
                        snap = controller.get_snapshot()
                        return bool(snap.get("fatal_error")) or snap.get("phase") in targets or snap.get("phase") == "ended"

                    _pump(app, until=lambda: phase_in(("attendance",)), timeout=65.0)
                    snap = app.controller.get_snapshot() if app.controller is not None else {}
                    if snap.get("fatal_error"):
                        failures.append(f"Examination reported a fatal error: {snap['fatal_error']}")
                    else:
                        counts = snap.get("attendance_counts") or {}
                        if snap.get("phase") != "attendance":
                            failures.append(f"Session did not start in the attendance phase: {snap.get('phase')!r}")
                        elif counts.get("registered") != 2:
                            failures.append(f"Attendance roster was not loaded for 2 students: {counts}")
                        else:
                            steps.append(f"attendance phase active; roster counts={counts}")
                        _pump(app, 0.5)  # let the live screen apply the attendance snapshot
                        # Phase 2: Start Examination begins reading time (0 min in this test).
                        click(app, "Start Examination →", "live")
                        _pump(app, until=lambda: phase_in(("reading", "awaiting_monitoring")), timeout=10.0)
                        if not phase_in(("reading", "awaiting_monitoring")):
                            failures.append(
                                f"Start Examination did not enter reading time: "
                                f"{app.controller.get_snapshot().get('phase')!r}"
                            )
                        else:
                            steps.append("Start Examination started reading time")
                        # Phase 3: monitoring is gated on the teacher's Start Monitoring click.
                        _pump(app, until=lambda: phase_in(("awaiting_monitoring",)), timeout=10.0)
                        if app.controller.get_snapshot().get("phase") != "awaiting_monitoring":
                            failures.append(
                                f"Reading time did not wait for confirmation: "
                                f"{app.controller.get_snapshot().get('phase')!r}"
                            )
                        else:
                            _pump(app, 0.4)  # let the Start Monitoring button appear
                            click(app, "Start Monitoring ▶", "live")
                            _pump(app, until=lambda: phase_in(("monitoring",)), timeout=15.0)
                        snap = app.controller.get_snapshot()
                        if snap.get("fatal_error"):
                            failures.append(f"Examination reported a fatal error: {snap['fatal_error']}")
                        elif snap.get("phase") != "monitoring":
                            failures.append(f"Start Monitoring did not start monitoring: {snap.get('phase')!r}")
                        else:
                            steps.append("Start Monitoring entered monitoring after teacher confirmation")
                            _pump(app, 2.8)
                        snap = app.controller.get_snapshot()
                        live = app._screens["live"]
                        steps.append(
                            f"live monitoring phase={snap.get('phase')} fps={snap.get('fps')} "
                            f"events={snap.get('total_events')} students='{snap.get('students', {}).get('value')}' "
                            f"recording='{snap.get('recording', {}).get('value')}'"
                        )
                        for key in ("students", "seating", "posture", "hands", "phone", "recording"):
                            if key not in snap:
                                failures.append(f"Live snapshot is missing the {key} status card data.")
                        if live.recording_pill.cget("text") in ("", "● REC —"):
                            failures.append("Live recording pill did not update from the snapshot.")
                        screenshot(app, "05_live_monitoring")
                        click(app, "End Examination", "live")
                        reached_summary = _pump(app, until=lambda: app.current_screen_name == "summary", timeout=15.0)
                        if not reached_summary:
                            failures.append("End Examination did not open the summary screen.")
                        else:
                            steps.append("End Examination returned to the summary screen")
                            _pump(app, 0.4)
                            screenshot(app, "06_summary_after_live")
                            live_session_id = app.current_session_id
                            live_session = db.get_session(live_session_id)
                            if live_session is None or live_session.get("status") not in ("completed", "time_expired"):
                                failures.append(f"Live session was not closed correctly: {live_session}")
                            if app.controller is not None:
                                failures.append("Controller reference was not cleared after ending the examination.")

                # ---- Seeded classroom summary: confirm, review, play clip, export ----
                seeded_id, unidentified_id = _seed_classroom_session(db, app.settings.to_dict(), clip_path)
                app.navigate("summary", session_id=seeded_id, force=True)
                _pump(app, 0.5)
                summary = app._screens["summary"]
                if summary.session is None or summary.session.get("id") != seeded_id:
                    failures.append("Summary screen did not load the selected session.")
                if summary.summary is None or summary.summary.get("total_events") != 6:
                    failures.append("Summary screen event totals are incorrect for the seeded session.")
                steps.append("seeded classroom summary loaded with 6 events")
                screenshot(app, "07_summary_with_events")

                summary._confirm_student(unidentified_id, "Ravi Kumar (S002)")
                app.update()
                confirmed = db.get_event(unidentified_id)
                if confirmed["student_id"] != "S002" or confirmed["association_status"] != "confirmed_by_teacher":
                    failures.append(f"Confirm Student did not update the event: {confirmed}")
                else:
                    steps.append("teacher confirmation assigned an unidentified event to S002")

                summary._change_review_status(unidentified_id, "Normal")
                app.update()
                if db.get_event(unidentified_id)["review_status"] != "Normal":
                    failures.append("Review status change was not saved.")
                else:
                    steps.append("review status changed to Normal")

                click(app, "Play Recording", "summary")
                if not opened_paths or opened_paths[-1] != clip_path:
                    failures.append(f"Play Recording did not open the event clip. Opened: {opened_paths[-1:]}")
                else:
                    steps.append("Play Recording opened the saved clip path")

                click(app, "Open Recordings Folder", "summary")
                if not opened_paths or opened_paths[-1] != config.RECORDINGS_DIR:
                    failures.append("Summary Open Recordings Folder did not open the recordings folder.")

                app.navigate("summary", session_id=seeded_id, force=True)
                _pump(app, 0.4)
                summary = app._screens["summary"]
                click(app, "Export to Excel", "summary")
                _pump(app, 0.4)
                report_files = list(config.REPORTS_DIR.glob("*.xlsx"))
                status_text = str(summary.export_status.cget("text")) if summary.export_status is not None else ""
                if not report_files or not status_text.startswith("Report saved:"):
                    failures.append(f"Export to Excel failed. Status: {status_text!r}")
                else:
                    steps.append(f"Excel export created {report_files[0].name}")
                screenshot(app, "08_summary_after_export")
                click(app, "Back to Dashboard", "summary")
                _pump(app, 0.4)
                if app.current_screen_name != "dashboard":
                    failures.append("Summary Back to Dashboard did not return to the dashboard.")

                # ---- Examination History ----
                app.navigate("reports", force=True)
                _pump(app, 0.5)
                reports = app._screens["reports"]
                if len(reports.rows_scroll.winfo_children()) < 2:
                    failures.append("Examination History did not list the saved sessions.")
                steps.append(f"history screen listed {len(reports.rows_scroll.winfo_children())} session rows")
                screenshot(app, "09_examination_history")
                click(app, "Refresh", "reports")
                _pump(app, 0.3)
                if len(reports.rows_scroll.winfo_children()) < 2:
                    failures.append("History Refresh cleared the session list.")
                click(app, "Open Recordings Folder", "reports")
                if not opened_paths or opened_paths[-1] != config.RECORDINGS_DIR:
                    failures.append("History Open Recordings Folder did not open the recordings folder.")
                click(app, "Summary", "reports row")
                _pump(app, 0.4)
                if app.current_screen_name != "summary":
                    failures.append("History Summary button did not open the selected summary.")
                click(app, "Back to Dashboard", "summary")
                _pump(app, 0.4)
                app.navigate("reports", force=True)
                _pump(app, 0.4)
                reports = app._screens["reports"]
                before_export = len(list(config.REPORTS_DIR.glob("*.xlsx")))
                click(app, "Export", "reports row")
                _pump(app, 0.5)
                after_export = len(list(config.REPORTS_DIR.glob("*.xlsx")))
                reports_status = str(reports._status_label.cget("text")) if reports._status_label is not None else ""
                if after_export <= before_export or not reports_status.startswith("Report saved:"):
                    failures.append(f"History Export button failed. Status: {reports_status!r}")
                steps.append("history buttons (Refresh, folders, Summary, Export) worked")

                # ---- Settings ----
                app.navigate("settings", force=True)
                _pump(app, 0.4)
                settings_screen = app._screens["settings"]
                screenshot(app, "10_settings")
                click(app, "Check cameras", "settings")
                if not settings_screen._scanning:
                    failures.append("Check cameras button did not start a camera scan.")
                scan_done = _pump(app, until=lambda: not settings_screen._scanning, timeout=25.0)
                scan_text = str(settings_screen.camera_status_label.cget("text"))
                if not scan_done:
                    failures.append("Check cameras scan did not finish.")
                elif "Working camera(s) found" not in scan_text:
                    failures.append(f"Check cameras did not report a working camera: {scan_text!r}")
                else:
                    steps.append(f"Check cameras worked: {scan_text}")

                settings_screen._on_slider("phone", 0.60)
                settings_screen._on_slider("cooldown", 35.0)
                settings_screen._on_slider("head", 0.70)
                settings_screen._on_slider("pose_confidence", 0.42)
                settings_screen._on_slider("posture", 0.60)
                settings_screen._on_slider("face_threshold", 0.38)
                settings_screen._on_slider("rec_pre", 3.0)
                settings_screen._on_slider("rec_post", 5.0)
                settings_screen._on_slider("rec_retention", 14.0)
                settings_screen.attendance_path_var.set(str(attendance_db))
                settings_screen.resolution_var.set("640x480")
                settings_screen.face_enabled_var.set(True)
                settings_screen.recording_enabled_var.set(True)
                settings_screen._on_camera_selected("Camera 0")
                click(app, "Save Settings", "settings")
                _pump(app, 0.3)
                if not settings_path.is_file():
                    failures.append("Save Settings did not write the settings file.")
                else:
                    saved = json.loads(settings_path.read_text(encoding="utf-8"))
                    expected = {
                        "phone_confidence_threshold": 0.60,
                        "event_cooldown_seconds": 35.0,
                        "head_sensitivity": 0.70,
                        "pose_confidence": 0.42,
                        "posture_sensitivity": 0.60,
                        "face_match_threshold": 0.38,
                        "recording_pre_seconds": 3.0,
                        "recording_post_seconds": 5.0,
                        "recording_retention_days": 14,
                        "camera_resolution": "640x480",
                        "attendance_source_path": str(attendance_db),
                        "face_recognition_enabled": True,
                        "recording_enabled": True,
                    }
                    wrong = {
                        key: (saved.get(key), value)
                        for key, value in expected.items()
                        if saved.get(key) != value and not (
                            isinstance(value, float) and abs(float(saved.get(key, -1)) - value) < 1e-6
                        )
                    }
                    if wrong:
                        failures.append(f"Settings were not saved correctly: {wrong}")
                    else:
                        steps.append("all classroom settings saved to JSON")

                click(app, "Restore Defaults", "settings")
                _pump(app, 0.3)
                if app.settings != AppSettings():
                    failures.append("Restore Defaults did not reset settings to defaults.")
                else:
                    steps.append("defaults restored")

                app.navigate("dashboard", force=True)
                _pump(app, 0.5)
                screenshot(app, "11_dashboard_after_use")
                if app.controller is not None and app.controller.is_active():
                    failures.append("A monitoring controller is still active at the end of the test.")
                app._on_close()
                _pump(app, 0.2)
                app = None
        except Exception as exc:
            failures.append(f"Unhandled test exception: {exc}\n{traceback.format_exc()}")
        finally:
            if app is not None:
                try:
                    if app.controller is not None:
                        app.controller.stop(timeout=5.0)
                    app.destroy()
                except Exception:
                    pass
            config.REPORTS_DIR = original_reports_dir
            config.RECORDINGS_DIR = original_recordings_dir
            config.CLASSROOM_MAP_PATH = original_map_path

    if callback_errors:
        failures.append("Tk callback errors:\n" + "\n".join(callback_errors))
    error_dialogs = [call for call in dialog_calls if call[0] in ("error", "warning")]
    if error_dialogs:
        failures.append(f"Unexpected error dialogs: {error_dialogs}")

    for step in steps:
        print(f"  [ok] {step}")
    print(f"  Dialog calls: {dialog_calls}")
    if failures:
        print("\nGUI_SMOKE_FAIL")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nGUI_SMOKE_OK")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated classroom GUI workflow smoke test.")
    parser.add_argument("--screenshots-dir", type=Path, default=None)
    args = parser.parse_args()
    return run_smoke(args.screenshots_dir.resolve() if args.screenshots_dir else None)


if __name__ == "__main__":
    sys.exit(main())
