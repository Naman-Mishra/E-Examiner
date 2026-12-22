"""Threaded examination controller for eExaminer.

The controller owns the webcam and runs the three-phase examination workflow on
a background thread, publishing an immutable-style snapshot that the GUI reads
on the Tk main thread with short ``after`` polling:

1. ``attendance`` - face recognition marks students present from the Attendify
   roster. No misconduct monitoring runs in this phase.
2. ``reading`` - started by the teacher with ``start_reading()``. A separate
   reading countdown runs. Attendance face recognition stays active, and no
   examination timer or misconduct monitoring runs.
3. ``awaiting_monitoring`` - shown when reading time ends. The workflow waits
   for the teacher's explicit ``start_monitoring()`` confirmation.
4. ``monitoring`` - full classroom monitoring and the examination countdown.
   The teacher can ``pause()`` and ``resume()`` monitoring and can ``stop()``
   the session at any time.

The webcam is always released in the worker's ``finally`` block. Event clips
are written by separate recorder threads so the camera loop stays responsive.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2

import config
from config import (
    CAMERA_FPS,
    MAX_CAMERA_INDEX_TO_SCAN,
    AppSettings,
    camera_dimensions,
)
from database.database import ISO_FORMAT, Database, now_iso
from monitoring.attendance_tracker import AttendanceTracker
from monitoring.classroom_map import ClassroomMap
from monitoring.event_manager import EventManager
from monitoring.monitoring_engine import (
    OVERLAY_KEYS,
    MonitoringEngine,
    _state,
    overlay_from_settings,
)

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the selected camera cannot be opened."""


# OpenCV/DirectShow can corrupt memory if two threads open a camera at the same time.
# Probes, previews, and live sessions take this lock so only one camera user is active.
_CAMERA_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Camera helpers (also used by the dashboard, settings, and calibration screens)
# ---------------------------------------------------------------------------

def _backend_candidates() -> list[int]:
    if sys.platform.startswith("win"):
        return [cv2.CAP_DSHOW, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def open_camera(
    camera_index: int,
    width: int = 960,
    height: int = 540,
    fps: int = CAMERA_FPS,
):
    """Open and configure a webcam. Raises ``CameraError`` with a clear message."""
    if camera_index < 0:
        raise CameraError("Camera index cannot be negative.")
    for backend in _backend_candidates():
        cap = None
        try:
            cap = cv2.VideoCapture(int(camera_index), backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                cap.set(cv2.CAP_PROP_FPS, int(fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
        except Exception:
            pass
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    raise CameraError(
        f"Camera {camera_index} could not be opened. Check that it is connected and "
        "not being used by another application."
    )


def probe_camera(camera_index: int, attempts: int = 6, width: int = 640, height: int = 480) -> bool:
    """Return True if a camera can be opened and delivers at least one frame."""
    with _CAMERA_LOCK:
        cap = None
        try:
            cap = open_camera(camera_index, width, height)
            for _ in range(max(1, attempts)):
                ok, frame = cap.read()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    return True
                time.sleep(0.05)
            return False
        except Exception:
            return False
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


def enumerate_cameras(max_index: int = MAX_CAMERA_INDEX_TO_SCAN) -> list[int]:
    """Probe camera indexes 0..max_index-1 and return the ones that work."""
    return [index for index in range(max(0, int(max_index))) if probe_camera(index)]


# ---------------------------------------------------------------------------
# Monitoring controller
# ---------------------------------------------------------------------------

class MonitoringController:
    """Run one examination session's phased workflow in a background thread."""

    def __init__(
        self,
        db: Database,
        session_id: int,
        settings: Optional[AppSettings] = None,
        model_path: Optional[Path | str] = None,
        pose_model_path: Optional[Path | str] = None,
        classroom_map: Optional[ClassroomMap] = None,
        recordings_dir: Optional[Path | str] = None,
    ) -> None:
        session = db.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} does not exist.")
        self.db = db
        self.session_id = int(session_id)
        self.session = session
        self.settings = (settings or AppSettings()).clamped()
        self.object_model_path = Path(model_path) if model_path is not None else None
        self.pose_model_path = Path(pose_model_path) if pose_model_path is not None else None
        self.classroom_map = classroom_map
        self.recordings_dir = Path(recordings_dir) if recordings_dir is not None else None
        self.event_manager = EventManager(
            db, session_id, cooldown_seconds=self.settings.event_cooldown_seconds
        )
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._fatal_error = ""
        self._engine: Optional[MonitoringEngine] = None
        self._control_phase = "idle"
        self._overlay = overlay_from_settings(self.settings)
        reading_minutes = max(0, int(session.get("reading_time_minutes") or 0))
        self._reading_total = float(reading_minutes) * 60.0
        planned_seconds = float(session["planned_duration_minutes"]) * 60.0
        self.planned_seconds = planned_seconds
        self._attendance_tracker = AttendanceTracker(
            session.get("roster") or [],
            threshold=self.settings.face_match_threshold,
            strong_confidence=config.ATTENDANCE_STRONG_CONFIDENCE,
            confirm_frames=config.ATTENDANCE_CONFIRM_FRAMES,
        )
        attendance = self._attendance_fields_locked()
        self._snapshot: dict[str, Any] = {
            "phase": "idle",
            "session_id": self.session_id,
            "exam_name": session.get("exam_name", ""),
            "subject": session.get("subject", ""),
            "exam_date": session.get("exam_date", ""),
            "class_name": str((session.get("settings") or {}).get("class_name") or ""),
            "frame": None,
            "fps": 0.0,
            "elapsed_seconds": 0.0,
            "remaining_seconds": planned_seconds,
            "planned_seconds": planned_seconds,
            "exam_total_seconds": planned_seconds,
            "exam_remaining_seconds": planned_seconds,
            "reading_total_seconds": self._reading_total,
            "reading_remaining_seconds": self._reading_total,
            "camera_connected": False,
            "fatal_error": "",
            "status_message": "Ready to start.",
            "auto_ended": False,
            "started_at": session.get("started_at"),
            "reading_started_at": session.get("reading_started_at"),
            "reading_ended_at": session.get("reading_ended_at"),
            "monitoring_started_at": session.get("monitoring_started_at"),
            "phone_model_available": None,
            "phone_error": "",
            "face_recognition_available": None,
            "face_recognition_error": "",
            "pose_model_available": None,
            "students": _state("neutral", "Waiting for camera", ""),
            "seating": _state("neutral", "Waiting for camera", ""),
            "posture": _state("neutral", "Waiting for camera", ""),
            "hands": _state("neutral", "Waiting for camera", ""),
            "phone": _state("neutral", "Waiting for camera", ""),
            "recording": _state("neutral", "Recording stopped", "Starts when monitoring starts."),
            "events": self.event_manager.get_events(),
            "total_events": self.event_manager.get_event_count(),
            "reviewable_events": self.event_manager.get_event_count(),
            "recording_jobs": [],
            "people_count": 0,
            "recognized_count": 0,
            "unidentified_count": 0,
            "conflict_count": 0,
            "insufficient_coverage_count": 0,
            "monitoring_active": False,
            "reading_active": False,
            "awaiting_confirmation": False,
            "overlay": dict(self._overlay),
            "seat_visual_occupancy": {},
        }
        self._snapshot.update(attendance)

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        with self._lock:
            if self._control_phase == "idle":
                self._control_phase = "attendance"
        self._thread = threading.Thread(
            target=self._run, name=f"exam-monitor-{self.session_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> bool:
        """Ask the worker to finish, wait for it, and return True if it has stopped."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        return not (thread is not None and thread.is_alive())

    def is_active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_snapshot(self) -> dict[str, Any]:
        """Return a copy of the latest snapshot for the GUI thread."""
        with self._lock:
            snapshot = dict(self._snapshot)
            snapshot["events"] = list(self._snapshot.get("events", []))
            snapshot["recording_jobs"] = list(self._snapshot.get("recording_jobs", []))
            snapshot["attendance_roster"] = list(self._snapshot.get("attendance_roster", []))
            snapshot["overlay"] = dict(self._snapshot.get("overlay", {}))
            return snapshot

    def _publish(self, **changes: Any) -> None:
        with self._lock:
            self._snapshot.update(changes)

    # ------------------------------------------------------- teacher controls
    def start_reading(self) -> bool:
        """Phase 2: start the reading countdown. Allowed only in the attendance phase."""
        with self._lock:
            if not self.is_active() or self._control_phase != "attendance":
                return False
            stamp = now_iso()
            self._control_phase = "reading"
            self._publish(
                phase="reading",
                reading_active=True,
                monitoring_active=False,
                awaiting_confirmation=False,
                reading_started_at=stamp,
                status_message="Reading time started. Face recognition stays active for attendance; monitoring is off.",
                recording=_state("neutral", "Monitoring not started", "Recording starts when monitoring starts."),
            )
        try:
            self.db.update_session_fields(
                self.session_id, status="reading", reading_started_at=stamp
            )
        except Exception:
            logger.exception("Could not record the reading start in the database")
        return True

    def start_monitoring(self) -> bool:
        """Phase 3: start monitoring only after the teacher confirms it."""
        with self._lock:
            if not self.is_active():
                return False
            if self._control_phase not in ("attendance", "reading", "awaiting_monitoring"):
                return False
            previous = self._control_phase
            stamp = now_iso()
            self._control_phase = "monitoring"
            fields: dict[str, Any] = {"status": "monitoring", "monitoring_started_at": stamp}
            if previous == "reading":
                fields["reading_ended_at"] = stamp
            self._publish(
                phase="monitoring",
                monitoring_active=True,
                reading_active=False,
                awaiting_confirmation=False,
                monitoring_started_at=stamp,
                status_message="Monitoring active. All processing stays on this computer.",
            )
        try:
            self.db.update_session_fields(self.session_id, **fields)
        except Exception:
            logger.exception("Could not record the monitoring start in the database")
        return True

    def pause(self) -> bool:
        """Pause monitoring and freeze the examination countdown."""
        with self._lock:
            if self._control_phase != "monitoring":
                return False
            self._control_phase = "paused"
            self._publish(
                phase="paused",
                monitoring_active=False,
                status_message="Monitoring paused by the teacher. No events are being generated.",
            )
        try:
            self.db.update_session_fields(self.session_id, status="paused")
        except Exception:
            logger.exception("Could not record the pause in the database")
        return True

    def resume(self) -> bool:
        """Resume a paused monitoring phase."""
        with self._lock:
            if self._control_phase != "paused":
                return False
            self._control_phase = "monitoring"
            self._publish(
                phase="monitoring",
                monitoring_active=True,
                status_message="Monitoring resumed. All processing stays on this computer.",
            )
        try:
            self.db.update_session_fields(self.session_id, status="monitoring")
        except Exception:
            logger.exception("Could not record the resume in the database")
        return True

    def confirm_attendance(self, student_id: str, present: bool = True) -> bool:
        """Teacher confirmation or correction of one student's attendance."""
        with self._lock:
            tracker = self._attendance_tracker
            if tracker is None:
                return False
            changed = tracker.mark_present(student_id) if present else tracker.mark_absent(student_id)
            if changed:
                self._apply_attendance_snapshot_locked(tracker.snapshot())
            if not changed:
                return False
            entries = tracker.entries()
            summary = tracker.summary_text()
        try:
            self.db.update_session_roster(self.session_id, entries, summary)
        except Exception:
            logger.exception("Could not save the attendance correction")
        return True

    def set_overlay(self, options: Optional[dict[str, Any]]) -> dict[str, bool]:
        """Change the live camera overlay options."""
        with self._lock:
            for key, value in (options or {}).items():
                if key in OVERLAY_KEYS:
                    self._overlay[key] = bool(value)
            overlay = dict(self._overlay)
            self._snapshot["overlay"] = overlay
            engine = self._engine
        if engine is not None:
            engine.set_overlay(overlay)
        return overlay

    # -------------------------------------------------------------- attendance
    def _attendance_fields_locked(self, tracker: Optional[AttendanceTracker] = None) -> dict[str, Any]:
        """Build the attendance snapshot fields (call with ``self._lock`` held)."""
        tracker = tracker or self._attendance_tracker
        snap = tracker.snapshot()
        occupancy = dict(snap["seat_occupancy"])
        classroom = getattr(self._engine, "classroom", None) or self.classroom_map
        total_seats = len(classroom.seats) if classroom is not None else 0
        occupancy["total_seats"] = max(total_seats, occupancy.get("assigned", 0))
        return {
            "attendance_roster": snap["entries"],
            "attendance_counts": snap["counts"],
            "attendance_summary": snap["summary"],
            "unknown_faces": snap["unknown_faces"],
            "seat_occupancy": occupancy,
        }

    def _apply_attendance_snapshot_locked(self, snap: dict[str, Any]) -> None:
        occupancy = dict(snap.get("seat_occupancy") or {})
        classroom = getattr(self._engine, "classroom", None) or self.classroom_map
        total_seats = len(classroom.seats) if classroom is not None else 0
        occupancy["total_seats"] = max(total_seats, occupancy.get("assigned", 0))
        counts = snap.get("counts") or {}
        self._snapshot.update(
            {
                "attendance_roster": list(snap.get("entries") or []),
                "attendance_counts": counts,
                "attendance_summary": snap.get("summary", ""),
                "unknown_faces": snap.get("unknown_faces", 0),
                "seat_occupancy": occupancy,
                "students": self._attendance_students_state(counts),
                "seating": self._attendance_seating_state(occupancy),
            }
        )

    @staticmethod
    def _attendance_students_state(counts: dict[str, int]) -> dict[str, str]:
        registered = int(counts.get("registered", 0))
        present = int(counts.get("present", 0))
        unconfirmed = int(counts.get("unconfirmed", 0))
        absent = int(counts.get("absent", 0))
        if registered == 0:
            return _state("warn", "No students in roster", "Load the roster from Attendify in Examination Setup.")
        level = "ok" if present == registered else ("warn" if present or unconfirmed else "warn")
        return _state(
            level,
            f"{present} of {registered} present",
            f"{unconfirmed} unconfirmed · {absent} absent · face recognition active",
        )

    @staticmethod
    def _attendance_seating_state(occupancy: dict[str, int]) -> dict[str, str]:
        assigned = int(occupancy.get("assigned", 0))
        occupied = int(occupancy.get("occupied", 0))
        if assigned == 0:
            return _state(
                "neutral", "Whole class view",
                "No seat grid is used; the camera covers the whole classroom.",
            )
        level = "ok" if occupied >= assigned else "warn"
        return _state(
            level,
            f"{occupied}/{assigned} assigned seats occupied",
            "Uses present attendance and seat assignments.",
        )

    @staticmethod
    def _phase_message(phase: str) -> str:
        if phase == "attendance":
            return (
                "Attendance phase: face recognition marks students present from Attendify. "
                "Press Start Examination when the roster is ready."
            )
        if phase == "reading":
            return "Reading time: face recognition stays active for attendance. Monitoring is off."
        if phase == "awaiting_monitoring":
            return "Reading time is over. Press Start Monitoring to begin the examination."
        if phase == "monitoring":
            return "Monitoring active. All processing stays on this computer."
        if phase == "paused":
            return "Monitoring paused by the teacher. No events are being generated."
        return ""

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        engine: Optional[MonitoringEngine] = None
        cap = None
        started = False
        auto_ended = False
        last_now: Optional[float] = None
        session_closed = False
        camera_connected = False
        camera_lock_held = False
        events: list[dict] = self.event_manager.get_events()
        final_status = "completed"
        elapsed_final = 0.0
        remaining_final = self.planned_seconds
        reading_remaining_final = self._reading_total
        camera_width, camera_height = camera_dimensions(self.settings.camera_resolution)
        planned_seconds = self.planned_seconds
        tracker = self._attendance_tracker
        current = "attendance"
        reading_deadline: Optional[float] = None
        exam_deadline: Optional[float] = None
        exam_start_mono: Optional[float] = None
        total_paused = 0.0
        paused_at: Optional[float] = None
        frame_index = 0
        fps = 0.0
        last_frame_mono: Optional[float] = None
        last_roster_save = 0.0
        last_roster_sig: Optional[tuple] = None

        try:
            self._publish(
                phase="initializing",
                status_message="Loading classroom pose model, Attendify face recognition, and object detector...",
                camera_connected=False,
                recording=_state("neutral", "Starting...", "Recording starts with monitoring."),
            )
            try:
                engine = MonitoringEngine(
                    self.db,
                    self.session_id,
                    settings=self.settings,
                    object_model_path=self.object_model_path,
                    pose_model_path=self.pose_model_path,
                    classroom_map=self.classroom_map,
                    recordings_dir=self.recordings_dir,
                )
            except Exception as exc:
                self._fatal_error = f"Monitoring models could not be initialized: {exc}"
                raise RuntimeError(self._fatal_error) from exc
            engine.set_overlay(self._overlay)
            with self._lock:
                self._engine = engine
                self._snapshot.update(self._attendance_fields_locked())

            self._publish(
                pose_model_available=True,
                face_recognition_available=engine.face_available,
                face_recognition_error=engine.face_error,
                phone_model_available=engine.object_available,
                phone_error=engine.object_error,
            )

            _CAMERA_LOCK.acquire()
            camera_lock_held = True
            try:
                cap = open_camera(self.settings.camera_index, camera_width, camera_height)
            except CameraError as exc:
                self._fatal_error = str(exc)
                raise

            if self._stop_event.is_set():
                final_status = "cancelled"
                return

            started_at = self.db.mark_session_started(self.session_id, status="attendance") or datetime.now().strftime(ISO_FORMAT)
            started = True
            camera_connected = True
            with self._lock:
                if self._control_phase == "idle":
                    self._control_phase = "attendance"
                att_fields = self._attendance_fields_locked(tracker)
                counts = att_fields.get("attendance_counts") or {}
            self._publish(
                phase="attendance",
                status_message=self._phase_message("attendance"),
                camera_connected=True,
                started_at=started_at,
                remaining_seconds=planned_seconds,
                elapsed_seconds=0.0,
                exam_remaining_seconds=planned_seconds,
                exam_total_seconds=planned_seconds,
                reading_total_seconds=self._reading_total,
                reading_remaining_seconds=self._reading_total,
                recording=_state("neutral", "Monitoring not started", "Recording starts when monitoring starts."),
                pose_model_available=True,
                face_recognition_available=engine.face_available,
                face_recognition_error=engine.face_error,
                phone_model_available=engine.object_available,
                phone_error=engine.object_error,
                **att_fields,
            )

            while not self._stop_event.is_set():
                now_loop = time.monotonic()

                # ---- Phase transitions requested by the teacher ------------
                with self._lock:
                    desired = self._control_phase
                if desired != current:
                    if desired == "reading" and current == "attendance":
                        current = "reading"
                        reading_deadline = now_loop + self._reading_total
                        self._publish(
                            phase="reading",
                            reading_active=True,
                            monitoring_active=False,
                            awaiting_confirmation=False,
                            reading_remaining_seconds=round(max(0.0, self._reading_total), 2),
                            status_message=self._phase_message("reading"),
                            recording=_state("neutral", "Monitoring not started", "Recording starts when monitoring starts."),
                        )
                    elif desired == "monitoring" and current == "paused":
                        if paused_at is not None:
                            total_paused += max(0.0, now_loop - paused_at)
                            paused_at = None
                        current = "monitoring"
                        self._publish(
                            phase="monitoring",
                            monitoring_active=True,
                            status_message="Monitoring resumed. All processing stays on this computer.",
                        )
                    elif desired == "monitoring" and current in ("attendance", "reading", "awaiting_monitoring"):
                        current = "monitoring"
                        if exam_deadline is None:
                            exam_start_mono = now_loop
                            exam_deadline = now_loop + planned_seconds
                            total_paused = 0.0
                        self._publish(
                            phase="monitoring",
                            monitoring_active=True,
                            reading_active=False,
                            awaiting_confirmation=False,
                            reading_remaining_seconds=(
                                round(max(0.0, reading_deadline - now_loop), 2)
                                if reading_deadline is not None else 0.0
                            ),
                            status_message=self._phase_message("monitoring"),
                        )
                    elif desired == "paused" and current == "monitoring":
                        paused_at = now_loop
                        current = "paused"
                        self._publish(
                            phase="paused",
                            monitoring_active=False,
                            status_message=self._phase_message("paused"),
                        )

                # ---- Reading countdown ends: wait for explicit confirmation -
                if current == "reading" and reading_deadline is not None:
                    if reading_deadline - now_loop <= 0.0:
                        current = "awaiting_monitoring"
                        with self._lock:
                            if self._control_phase == "reading":
                                self._control_phase = "awaiting_monitoring"
                        stamp = now_iso()
                        try:
                            self.db.update_session_fields(
                                self.session_id, reading_ended_at=stamp, status="awaiting_monitoring"
                            )
                        except Exception:
                            logger.exception("Could not record the end of reading time")
                        self._publish(
                            phase="awaiting_monitoring",
                            reading_active=False,
                            awaiting_confirmation=True,
                            reading_remaining_seconds=0.0,
                            reading_ended_at=stamp,
                            status_message=self._phase_message("awaiting_monitoring"),
                            recording=_state("neutral", "Monitoring not started", "Recording starts when monitoring starts."),
                        )

                # ---- Examination countdown check --------------------------
                if current == "monitoring" and exam_deadline is not None and now_loop >= exam_deadline:
                    auto_ended = True
                    break

                # ---- Capture one frame ------------------------------------
                try:
                    ok, frame = cap.read() if cap is not None else (False, None)
                except Exception:
                    ok, frame = False, None

                if not ok or frame is None or getattr(frame, "size", 0) == 0:
                    camera_connected = False
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                    self._publish(
                        camera_connected=False,
                        status_message="Camera disconnected. Trying to reconnect...",
                        students=_state(
                            "warn", "Camera disconnected",
                            "The camera is needed for all examination phases.",
                        ),
                        recording=_state(
                            "warn", "Recording paused",
                            "Camera disconnected; no frames are being buffered.",
                        ),
                    )
                    reconnected = False
                    while not self._stop_event.is_set():
                        with self._lock:
                            desired = self._control_phase
                        if desired != current:
                            break
                        if self._stop_event.wait(1.5):
                            break
                        try:
                            cap = open_camera(
                                self.settings.camera_index, camera_width, camera_height
                            )
                            reconnected = True
                            break
                        except CameraError:
                            continue
                    if self._stop_event.is_set():
                        break
                    with self._lock:
                        desired = self._control_phase
                    if desired != current:
                        continue
                    if reconnected:
                        camera_connected = True
                        last_frame_mono = None
                        self._publish(
                            camera_connected=True,
                            status_message=f"Camera reconnected ({current.replace('_', ' ')} phase continues).",
                        )
                    continue

                now = time.monotonic()
                if not camera_connected:
                    camera_connected = True
                if frame.shape[1] != camera_width or frame.shape[0] != camera_height:
                    frame = cv2.resize(
                        frame, (camera_width, camera_height), interpolation=cv2.INTER_AREA
                    )
                if last_frame_mono is not None:
                    delta = max(1e-3, now - last_frame_mono)
                    instant = min(60.0, 1.0 / delta)
                    fps = instant if fps <= 0 else (0.9 * fps + 0.1 * instant)
                last_frame_mono = now

                try:
                    if current in ("attendance", "reading", "awaiting_monitoring"):
                        face_pass = frame_index % max(1, config.FACE_INTERVAL_FRAMES) == 0
                        faces = []
                        if face_pass and engine.face_available:
                            faces = engine.detect_faces(frame)
                        if face_pass:
                            with self._lock:
                                snap = tracker.observe_faces(now, faces)
                                self._apply_attendance_snapshot_locked(snap)
                        with self._lock:
                            statuses = {
                                str(item.get("student_id", "")).strip().lower(): item
                                for item in tracker.entries()
                            }
                            att_fields = self._attendance_fields_locked(tracker)
                            counts = att_fields.get("attendance_counts") or {}
                            occupancy = att_fields.get("seat_occupancy") or {}
                        annotated = engine.annotate_attendance(frame, faces, statuses, fps)
                        reading_left = (
                            self._reading_total
                            if reading_deadline is None
                            else max(0.0, reading_deadline - now)
                        )
                        output: dict[str, Any] = {
                            "frame": annotated,
                            "fps": round(float(fps), 1),
                            "phase": current,
                            "camera_connected": True,
                            "status_message": self._phase_message(current),
                            "remaining_seconds": round(planned_seconds, 2),
                            "exam_remaining_seconds": round(planned_seconds, 2),
                            "exam_total_seconds": round(planned_seconds, 2),
                            "elapsed_seconds": 0.0,
                            "reading_total_seconds": round(self._reading_total, 2),
                            "reading_remaining_seconds": round(reading_left, 2),
                            "monitoring_active": False,
                            "reading_active": current == "reading",
                            "awaiting_confirmation": current == "awaiting_monitoring",
                            "recording": _state("neutral", "Monitoring not started", "Recording starts when monitoring starts."),
                            "posture": _state("neutral", "Starts with monitoring", "Posture analysis runs only during the examination phase."),
                            "hands": _state("neutral", "Starts with monitoring", "Hand analysis runs only during the examination phase."),
                            "phone": _state("neutral", "Starts with monitoring", "Phone detection runs only during the examination phase."),
                            "students": self._attendance_students_state(counts),
                            "seating": self._attendance_seating_state(occupancy),
                            "events": events,
                            "total_events": len(events),
                            "reviewable_events": len(events),
                            "recording_jobs": [],
                            "people_count": 0,
                            "recognized_count": 0,
                            "unidentified_count": 0,
                            "conflict_count": 0,
                            "insufficient_coverage_count": 0,
                        }
                        output.update(att_fields)
                        self._publish(**output)
                        el_fields = att_fields
                        sig = (
                            tuple(
                                (e.get("student_id"), e.get("status"), e.get("source"))
                                for e in el_fields.get("attendance_roster", [])
                            ),
                            el_fields.get("attendance_summary", ""),
                        )
                        if sig != last_roster_sig and now - last_roster_save >= 2.0:
                            last_roster_sig = sig
                            last_roster_save = now
                            try:
                                self.db.update_session_roster(
                                    self.session_id,
                                    el_fields.get("attendance_roster", []),
                                    el_fields.get("attendance_summary", ""),
                                )
                            except Exception:
                                logger.exception("Could not save the attendance roster")
                        frame_index += 1
                    elif current == "paused":
                        reading_left = (
                            max(0.0, reading_deadline - now) if reading_deadline is not None else 0.0
                        )
                        if exam_deadline is not None and exam_start_mono is not None and paused_at is not None:
                            elapsed = max(0.0, min(planned_seconds, (paused_at - exam_start_mono) - total_paused))
                            remaining = max(0.0, planned_seconds - elapsed)
                        else:
                            elapsed, remaining = 0.0, planned_seconds
                        with self._lock:
                            att_fields = self._attendance_fields_locked(tracker)
                        self._publish(
                            frame=frame,
                            fps=round(float(fps), 1),
                            phase="paused",
                            camera_connected=True,
                            status_message=self._phase_message("paused"),
                            elapsed_seconds=round(elapsed, 2),
                            remaining_seconds=round(remaining, 2),
                            exam_remaining_seconds=round(remaining, 2),
                            exam_total_seconds=round(planned_seconds, 2),
                            reading_remaining_seconds=round(reading_left, 2),
                            monitoring_active=False,
                            recording=_state("neutral", "Recording paused", "No new footage is buffered while monitoring is paused."),
                            **att_fields,
                        )
                        frame_index += 1
                    else:
                        output = engine.process_frame(now, frame, frame_index, fps=fps)
                        elapsed = max(0.0, min(planned_seconds, (now - exam_start_mono) - total_paused))
                        remaining = max(0.0, planned_seconds - elapsed)
                        elapsed_final, remaining_final = elapsed, remaining
                        visual = output.pop("seat_occupancy", {}) if "seat_occupancy" in output else {}
                        output.update(
                            {
                                "phase": "monitoring",
                                "elapsed_seconds": round(elapsed, 2),
                                "remaining_seconds": round(remaining, 2),
                                "exam_remaining_seconds": round(remaining, 2),
                                "exam_total_seconds": round(planned_seconds, 2),
                                "reading_remaining_seconds": 0.0,
                                "camera_connected": True,
                                "monitoring_active": True,
                                "reading_active": False,
                                "awaiting_confirmation": False,
                                "status_message": self._phase_message("monitoring"),
                                "seat_visual_occupancy": visual,
                            }
                        )
                        with self._lock:
                            output.update(self._attendance_fields_locked(tracker))
                        events = output.get("events", events)
                        output["reviewable_events"] = len(events)
                        self._publish(**output)
                        frame_index += 1

                    last_now = now
                    if current == "monitoring" and exam_deadline is not None and time.monotonic() >= exam_deadline:
                        auto_ended = True
                        break
                except Exception as exc:  # keep monitoring after a single bad frame
                    logger.exception("Frame processing error")
                    self._publish(status_message=f"Frame processing warning: {exc}")
                    last_now = now
                    continue

        except Exception as exc:
            if not self._fatal_error:
                self._fatal_error = (
                    str(exc) if isinstance(exc, CameraError)
                    else f"Examination stopped because of an error: {exc}"
                )
            logger.exception("Examination stopped: %s", exc)
        finally:
            # Finish events and recordings, release the camera, and close the session.
            if engine is not None:
                try:
                    finalized_now = last_now if last_now is not None else time.monotonic()
                    engine.shutdown(finalized_now)
                    events = engine.event_manager.get_events()
                except Exception:
                    logger.exception("Could not shut down the monitoring engine")
            with self._lock:
                self._engine = None
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    logger.exception("Could not release the camera cleanly")
                cap = None
            if camera_lock_held:
                camera_lock_held = False
                try:
                    _CAMERA_LOCK.release()
                except RuntimeError:
                    pass

            if started:
                if exam_deadline is not None and exam_start_mono is not None:
                    end_ref = last_now if last_now is not None else time.monotonic()
                    if paused_at is not None:
                        end_ref = paused_at
                    elapsed_final = min(
                        planned_seconds, max(0.0, (end_ref - exam_start_mono) - total_paused)
                    )
                    remaining_final = max(0.0, planned_seconds - elapsed_final)
                if reading_deadline is not None:
                    reading_remaining_final = 0.0
                if self._fatal_error and not auto_ended:
                    final_status = "error"
                elif auto_ended:
                    final_status = "time_expired"
                    elapsed_final, remaining_final = planned_seconds, 0.0
                elif self._stop_event.is_set():
                    final_status = "completed"
                else:
                    final_status = "error"
                    if not self._fatal_error:
                        self._fatal_error = "Examination stopped unexpectedly."
                try:
                    att_fields = self._attendance_fields_locked(tracker)
                    self.db.update_session_roster(
                        self.session_id,
                        att_fields.get("attendance_roster", []),
                        att_fields.get("attendance_summary", ""),
                    )
                except Exception:
                    logger.exception("Could not save the final attendance roster")
            else:
                if isinstance(self._fatal_error, str) and "Camera" in self._fatal_error and "models" not in self._fatal_error:
                    final_status = "camera_error"
                elif self._fatal_error:
                    final_status = "error"
                else:
                    final_status = "cancelled"

            if not session_closed:
                try:
                    self.db.end_session(self.session_id, ended_at=None, status=final_status)
                    session_closed = True
                except Exception:
                    logger.exception("Could not close the examination session")

            if final_status == "completed":
                message = "Examination ended. Events and clips were saved locally."
            elif final_status == "time_expired":
                message = "Examination time is over. Monitoring ended automatically."
            elif final_status == "camera_error":
                message = self._fatal_error or "Camera could not be started."
            elif final_status == "cancelled":
                message = "Examination was cancelled before attendance started."
            else:
                message = self._fatal_error or "Examination stopped unexpectedly."

            with self._lock:
                att_fields = self._attendance_fields_locked(tracker)
            self._publish(
                phase="ended",
                camera_connected=False,
                fatal_error=self._fatal_error,
                auto_ended=auto_ended,
                status_message=message,
                fps=0.0,
                elapsed_seconds=round(elapsed_final, 2),
                remaining_seconds=round(remaining_final, 2),
                exam_remaining_seconds=round(remaining_final, 2),
                reading_remaining_seconds=round(reading_remaining_final, 2),
                monitoring_active=False,
                reading_active=False,
                awaiting_confirmation=False,
                recording=_state("neutral", "Recording stopped", "No new footage is being captured."),
                events=events,
                total_events=len(events),
                reviewable_events=len(events),
                **att_fields,
            )
