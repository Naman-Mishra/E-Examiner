"""Main dashboard for eExaminer: current examination overview, quick actions, and system status."""
from __future__ import annotations

import queue
import threading

import customtkinter as ctk

import config
from config import COLORS
from integration.attendance import load_attendance_snapshot
from integration.face_identity import load_face_gallery
from monitoring.monitoring_controller import probe_camera
from reports.excel_exporter import status_label
from ui.theme import format_clock, make_button, make_card, page_header, ui_font

PHASE_TEXT = {
    "idle": "Ready",
    "initializing": "Starting camera",
    "attendance": "Attendance phase",
    "reading": "Reading time",
    "awaiting_monitoring": "Waiting for teacher confirmation",
    "monitoring": "Monitoring active",
    "paused": "Paused by teacher",
    "ended": "Ended",
}


class DashboardScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self._probe_generation = 0
        self._probe_lock = threading.Lock()
        self._probe_thread: threading.Thread | None = None
        self._probe_pending = False
        self._probe_pending_index = 0
        self._probe_results: queue.Queue = queue.Queue()
        self._probe_polling = False
        self._status_values: dict[str, ctk.CTkLabel] = {}
        self._status_details: dict[str, ctk.CTkLabel] = {}
        self._status_dots: dict[str, ctk.CTkLabel] = {}
        self._exam_values: dict[str, ctk.CTkLabel] = {}
        self._exam_poll_id: str | None = None
        self.system_badge: ctk.CTkLabel | None = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = page_header(
            self,
            "Dashboard",
            "Classroom examination attendance, reading time, and teacher-confirmed monitoring with Attendify.",
        )
        self.system_badge = ctk.CTkLabel(
            header,
            text="●  SYSTEM READY",
            font=ui_font(11, "bold"),
            text_color=COLORS["green"],
            fg_color=COLORS["green_soft"],
            corner_radius=14,
            padx=14,
            pady=7,
        )
        self.system_badge.pack(side="right", anchor="n")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(4, 16))
        body.grid_columnconfigure(0, weight=3, uniform="dash")
        body.grid_columnconfigure(1, weight=2, uniform="dash")
        body.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(body, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self._build_current_exam(left)
        self._build_actions(left)
        self._build_indicators(left)
        self._build_status_card(body)

    def _build_current_exam(self, parent) -> None:
        card = make_card(parent, fg_color=COLORS["card"], border_color=COLORS["accent_soft"])
        card.pack(fill="x", pady=(0, 12))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=20, pady=14)

        top = ctk.CTkFrame(inner, fg_color="transparent")
        top.pack(fill="x")
        top.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            top, text="CURRENT EXAMINATION", font=ui_font(10, "bold"), text_color=COLORS["accent"], anchor="w"
        ).grid(row=0, column=0, sticky="w")
        self._exam_values["monitoring"] = ctk.CTkLabel(
            top,
            text="Ready",
            font=ui_font(10, "bold"),
            text_color=COLORS["muted"],
            fg_color=COLORS["card_alt"],
            corner_radius=10,
            padx=10,
            pady=4,
        )
        self._exam_values["monitoring"].grid(row=0, column=1, sticky="e")
        self._exam_values["exam"] = ctk.CTkLabel(
            inner, text="No examination yet", font=ui_font(20, "bold"), text_color=COLORS["text"], anchor="w"
        )
        self._exam_values["exam"].pack(anchor="w", pady=(4, 0))
        self._exam_values["subject"] = ctk.CTkLabel(
            inner, text="Start a new session from Examination Setup.", font=ui_font(11), text_color=COLORS["muted"], anchor="w"
        )
        self._exam_values["subject"].pack(anchor="w", pady=(2, 8))

        tiles = ctk.CTkFrame(inner, fg_color="transparent")
        tiles.pack(fill="x")
        definitions = [
            ("registered", "REGISTERED"),
            ("present", "PRESENT"),
            ("seats", "CLASS"),
            ("camera", "CAMERA"),
            ("time", "EXAM TIME LEFT"),
            ("events", "REVIEW EVENTS"),
        ]
        for column, (key, title) in enumerate(definitions):
            tiles.grid_columnconfigure(column, weight=1, uniform="tiles")
            tile = ctk.CTkFrame(tiles, fg_color=COLORS["card_alt"], corner_radius=10)
            tile.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 3, 0 if column == len(definitions) - 1 else 3),
            )
            ctk.CTkLabel(
                tile, text=title, font=ui_font(8, "bold"), text_color=COLORS["dim"], anchor="w"
            ).pack(fill="x", padx=9, pady=(8, 0))
            value = ctk.CTkLabel(
                tile, text="—", font=ui_font(15, "bold"), text_color=COLORS["text"], anchor="w"
            )
            value.pack(fill="x", padx=9, pady=(1, 8))
            self._exam_values[key] = value

        row = ctk.CTkFrame(inner, fg_color="transparent")
        row.pack(fill="x", pady=(10, 0))
        make_button(row, "Start Examination  →", lambda: self.app.navigate("registration"), height=40, width=195).pack(side="left")
        make_button(row, "Camera & Class", lambda: self.app.navigate("calibration"), kind="secondary", height=40, width=155).pack(side="left", padx=(8, 0))
        self._exam_values["detail"] = ctk.CTkLabel(
            row, text="", font=ui_font(9), text_color=COLORS["dim"], anchor="w", justify="right"
        )
        self._exam_values["detail"].pack(side="right", fill="x", expand=True, padx=(10, 0))

    def _build_actions(self, parent) -> None:
        ctk.CTkLabel(
            parent,
            text="QUICK ACTIONS",
            font=ui_font(10, "bold"),
            text_color=COLORS["dim"],
            anchor="w",
        ).pack(anchor="w", padx=2, pady=(2, 6))
        grid = ctk.CTkFrame(parent, fg_color="transparent")
        grid.pack(fill="x")
        for index in range(4):
            grid.grid_columnconfigure(index, weight=1, uniform="actions")

        actions = [
            ("Examination Setup", "Load students from Attendify, set exam details, and assign seats.", "Open Setup", "registration"),
            ("Camera & Class", "Preview the classroom camera, choose resolution, and enter the class name.", "Calibrate", "calibration"),
            ("Examination History", "Review sessions, events, recordings, and export Excel reports.", "View History", "reports"),
            ("Settings", "Tune pose, face matching, recording, Attendify source, and camera.", "Open Settings", "settings"),
        ]
        for column, (title, description, button_text, route) in enumerate(actions):
            card = make_card(grid)
            card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 4, 0 if column == 3 else 4))
            card.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                card, text=title, font=ui_font(11, "bold"), text_color=COLORS["text"], anchor="w"
            ).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 3))
            ctk.CTkLabel(
                card,
                text=description,
                font=ui_font(9),
                text_color=COLORS["muted"],
                justify="left",
                anchor="nw",
                wraplength=135,
                height=52,
            ).grid(row=1, column=0, sticky="nsew", padx=10)
            make_button(
                card, button_text, lambda r=route: self.app.navigate(r), kind="secondary", height=30, font=ui_font(10, "bold")
            ).grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 10))

    def _build_indicators(self, parent) -> None:
        card = make_card(parent)
        card.pack(fill="both", expand=True, pady=(12, 0))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=16, pady=10)
        ctk.CTkLabel(
            inner,
            text="Workflow and review indicators",
            font=ui_font(12, "bold"),
            text_color=COLORS["text"],
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            inner,
            text="Attendance (face match) → Reading time → Teacher-confirmed monitoring.\n"
            "Review signals: sustained/repeated head movement · unusual posture · visible hand movement · "
            "visible phone · multiple people in a seat · empty assigned seat · low visibility · uncertain identity.",
            font=ui_font(9),
            text_color=COLORS["muted"],
            justify="left",
            anchor="w",
            wraplength=620,
        ).pack(anchor="w", pady=(3, 5))
        ctk.CTkLabel(
            inner,
            text="Indicators only — every event needs human review. The system never decides that a student cheated. "
            "A webcam cannot see objects hidden under a desk.",
            font=ui_font(9, "bold"),
            text_color=COLORS["amber"],
            justify="left",
            anchor="w",
            wraplength=620,
        ).pack(anchor="w")

    def _build_status_card(self, body) -> None:
        card = make_card(body)
        card.grid(row=0, column=1, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 4))
        ctk.CTkLabel(
            top, text="Application Status", font=ui_font(16, "bold"), text_color=COLORS["text"], anchor="w"
        ).pack(anchor="w")
        ctk.CTkLabel(
            top,
            text="Local checks on this computer",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        rows = ctk.CTkFrame(card, fg_color="transparent")
        rows.grid(row=1, column=0, sticky="new", padx=18, pady=(4, 2))
        rows.grid_columnconfigure(1, weight=1)

        definitions = [
            ("attendance", "Attendify source"),
            ("database", "Local database"),
            ("models", "Pose & object models"),
            ("face", "Face recognition (Attendify)"),
            ("camera", "Camera"),
        ]
        for row_index, (key, title) in enumerate(definitions):
            base_row = row_index * 3
            dot = ctk.CTkLabel(rows, text="●", font=ui_font(13), text_color=COLORS["muted"], width=18)
            dot.grid(row=base_row, column=0, sticky="nw", pady=(7, 0))
            ctk.CTkLabel(
                rows, text=title, font=ui_font(10), text_color=COLORS["muted"], anchor="w"
            ).grid(row=base_row, column=1, sticky="w", pady=(6, 0))
            value = ctk.CTkLabel(
                rows, text="Checking...", font=ui_font(12, "bold"), text_color=COLORS["text"], anchor="w"
            )
            value.grid(row=base_row + 1, column=1, sticky="w")
            detail = ctk.CTkLabel(
                rows,
                text="",
                font=ui_font(9),
                text_color=COLORS["dim"],
                anchor="w",
                justify="left",
                wraplength=300,
            )
            detail.grid(row=base_row + 2, column=1, sticky="w", pady=(0, 3))
            self._status_dots[key] = dot
            self._status_values[key] = value
            self._status_details[key] = detail

        bottom = ctk.CTkFrame(card, fg_color="transparent")
        bottom.grid(row=2, column=0, sticky="ew", padx=18, pady=(4, 14))
        privacy = ctk.CTkFrame(bottom, fg_color=COLORS["green_soft"], corner_radius=10)
        privacy.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            privacy,
            text="PRIVACY  ·  Face templates stay in Attendify. Frames stay in memory; "
            "short clips save locally only for flagged events.",
            font=ui_font(10),
            text_color=COLORS["green"],
            justify="left",
            anchor="w",
            wraplength=300,
        ).pack(fill="x", padx=12, pady=8)
        make_button(bottom, "Refresh Status", self._refresh_status, kind="secondary", height=32, font=ui_font(11, "bold")).pack(fill="x")

    # ------------------------------------------------------------------ helpers
    def _set_status(self, key: str, level: str, value: str, detail: str = "") -> None:
        palette = {
            "ok": COLORS["green"],
            "warn": COLORS["amber"],
            "alert": COLORS["red"],
            "neutral": COLORS["muted"],
        }
        color = palette.get(level, COLORS["muted"])
        if key in self._status_dots:
            self._status_dots[key].configure(text_color=color)
            self._status_values[key].configure(text=value)
            self._status_details[key].configure(text=detail)
        if key == "database" and self.system_badge is not None:
            try:
                ready = level == "ok"
                self.system_badge.configure(
                    text="●  SYSTEM READY" if ready else "●  CHECK SETUP",
                    text_color=COLORS["green"] if ready else COLORS["amber"],
                    fg_color=COLORS["green_soft"] if ready else COLORS["amber_soft"],
                )
            except Exception:
                pass

    def _refresh_static_status(self) -> None:
        # Attendify source (read-only)
        try:
            snapshot = load_attendance_snapshot(self.app.settings.attendance_source_path)
            if snapshot.available:
                detail = f"{snapshot.total_count} student(s) · {snapshot.present_count} present · {snapshot.kind.upper()}"
                if len(detail) > 110:
                    detail = detail[:107] + "..."
                self._set_status("attendance", "ok", "Ready", detail)
            else:
                self._set_status("attendance", "warn", "Attendify not ready", snapshot.error[:150])
        except Exception as exc:
            self._set_status("attendance", "alert", "Attendify error", str(exc)[:150])

        db = self.app.db
        if db.check_connection():
            try:
                count = db.count_sessions()
                self._set_status(
                    "database", "ok", "Connected", f"Local SQLite file · {count} session(s) stored"
                )
            except Exception:
                self._set_status("database", "ok", "Connected", "Local SQLite database")
        else:
            self._set_status("database", "alert", "Unavailable", "The local database could not be opened.")

        pose_ok = config.POSE_MODEL_PATH.is_file() and config.POSE_MODEL_PATH.stat().st_size > 0
        object_ok = config.YOLO_MODEL_PATH.is_file() and config.YOLO_MODEL_PATH.stat().st_size > 0
        if pose_ok and object_ok:
            self._set_status("models", "ok", "Ready", f"{config.POSE_MODEL_NAME} · {config.YOLO_MODEL_NAME}")
        elif not pose_ok:
            self._set_status(
                "models", "alert", "Pose model missing",
                "Run: python scripts/download_models.py",
            )
        else:
            self._set_status(
                "models", "warn", "Phone model missing",
                "Pose works; phone detection off. Run: python scripts/download_models.py",
            )

        if not self.app.settings.face_recognition_enabled:
            self._set_status("face", "neutral", "Turned off", "Enable face recognition in Settings.")
        elif not config.ATTENDANCE_RECOGNIZER_PATH.is_file():
            self._set_status(
                "face", "warn", "Recognizer not found",
                f"Missing {config.ATTENDANCE_RECOGNIZER_PATH.name} in the Attendify folder.",
            )
        else:
            gallery = load_face_gallery(self.app.settings.attendance_source_path)
            if gallery.available:
                self._set_status(
                    "face", "ok", "Ready",
                    f"{gallery.count} enrolled sample(s) from the Attendify database",
                )
            else:
                self._set_status(
                    "face", "warn", "Not ready",
                    (gallery.error or "No enrolled faces")[:150],
                )

        self._set_status("engine", "ok", "Ready", "Examination engine · local processing")

    # -------------------------------------------------------------- current exam
    def _set_exam(self, key: str, text: str, color: str | None = None) -> None:
        label = self._exam_values.get(key)
        if label is None:
            return
        try:
            if color is not None:
                label.configure(text=text, text_color=color)
            else:
                label.configure(text=text)
        except Exception:
            pass

    def _refresh_exam_panel(self) -> None:
        """Show the active examination or the latest stored session."""
        controller = getattr(self.app, "controller", None)
        if controller is not None and controller.is_active():
            try:
                snap = controller.get_snapshot()
            except Exception:
                snap = {}
            phase = str(snap.get("phase", ""))
            counts = snap.get("attendance_counts") or {}
            occupancy = snap.get("seat_occupancy") or {}
            exam_name = str(snap.get("exam_name") or "Examination")
            subject = str(snap.get("subject") or "").strip()
            self._set_exam("exam", exam_name)
            self._set_exam("subject", subject or "Subject not specified", COLORS["muted"])
            phase_color = COLORS["green"] if phase == "monitoring" else (
                COLORS["amber"] if phase in ("awaiting_monitoring", "paused") else COLORS["accent"]
            )
            self._set_exam("monitoring", PHASE_TEXT.get(phase, phase.replace("_", " ").title()), phase_color)
            self._set_exam("registered", str(counts.get("registered", "—")))
            self._set_exam(
                "present",
                str(counts.get("present", "—")),
                COLORS["green"] if counts.get("present") else COLORS["text"],
            )
            self._set_exam("seats", str(snap.get("class_name") or "Whole room"))
            camera_ok = bool(snap.get("camera_connected"))
            self._set_exam("camera", "Connected" if camera_ok else "Off", COLORS["green"] if camera_ok else COLORS["red"])
            remaining = snap.get("exam_remaining_seconds", snap.get("remaining_seconds", snap.get("planned_seconds", 0)))
            self._set_exam("time", format_clock(remaining))
            events = int(snap.get("reviewable_events", snap.get("total_events", 0)) or 0)
            self._set_exam("events", str(events), COLORS["amber"] if events else COLORS["green"])
            self._set_exam("detail", str(snap.get("attendance_summary") or ""), COLORS["dim"])
            return

        sessions = []
        try:
            sessions = self.app.db.list_sessions(limit=1)
        except Exception:
            sessions = []
        if not sessions:
            self._set_exam("exam", "No examination yet")
            self._set_exam("subject", "Start a new session from Examination Setup.", COLORS["muted"])
            self._set_exam("monitoring", "Ready", COLORS["muted"])
            for key in ("registered", "present", "seats", "camera", "time", "events"):
                self._set_exam(key, "—", COLORS["text"])
            self._set_exam("detail", "", COLORS["dim"])
            return
        session = sessions[0]
        roster = session.get("roster") or []
        present = sum(
            1 for item in roster
            if isinstance(item, dict)
            and (
                str(item.get("status") or "").lower().startswith("present")
                or str(item.get("attendance_status") or "").lower().startswith("present")
            )
        )
        assigned = sum(1 for item in roster if isinstance(item, dict) and item.get("seat_id"))
        exam_name = str(session.get("exam_name") or "Examination")
        subject = str(session.get("subject") or "").strip()
        self._set_exam("exam", exam_name)
        self._set_exam(
            "subject",
            f"{subject + ' · ' if subject else ''}{session.get('exam_date') or ''} · last session",
            COLORS["muted"],
        )
        status = str(session.get("status") or "")
        color = COLORS["green"] if status in ("completed", "time_expired") else (
            COLORS["amber"] if status in ("cancelled", "error", "camera_error") else COLORS["accent"]
        )
        self._set_exam("monitoring", status_label(status), color)
        self._set_exam("registered", str(len(roster)))
        self._set_exam("present", str(present), COLORS["green"] if present else COLORS["text"])
        self._set_exam("seats", str((session.get("settings") or {}).get("class_name") or "Whole room"))
        self._set_exam("camera", "Not active", COLORS["muted"])
        self._set_exam("time", format_clock(int(session.get("planned_duration_minutes") or 0) * 60))
        events = int(session.get("event_count") or 0)
        self._set_exam("events", str(events), COLORS["amber"] if events else COLORS["green"])
        self._set_exam("detail", str(session.get("attendance_status") or ""), COLORS["dim"])

    def _schedule_exam_poll(self) -> None:
        self._cancel_exam_poll()
        try:
            self._exam_poll_id = self.after(1000, self._exam_poll_tick)
        except Exception:
            self._exam_poll_id = None

    def _cancel_exam_poll(self) -> None:
        if self._exam_poll_id is not None:
            try:
                self.after_cancel(self._exam_poll_id)
            except Exception:
                pass
            self._exam_poll_id = None

    def _exam_poll_tick(self) -> None:
        self._exam_poll_id = None
        try:
            if not self.winfo_exists() or self.app.current_screen_name != "dashboard":
                return
        except Exception:
            return
        self._refresh_exam_panel()
        self._schedule_exam_poll()

    def _refresh_status(self) -> None:
        self._refresh_static_status()
        self._refresh_exam_panel()
        self._probe_camera_async()

    def _probe_camera_async(self) -> None:
        camera_index = int(self.app.settings.camera_index)
        self._probe_generation += 1
        self._set_status("camera", "neutral", f"Checking Camera {camera_index}...", "Opening the webcam briefly")
        with self._probe_lock:
            self._probe_pending_index = camera_index
            self._probe_pending = True
            thread = self._probe_thread
            if thread is not None and thread.is_alive():
                return
            thread = threading.Thread(target=self._probe_worker, name="camera-probe", daemon=True)
            self._probe_thread = thread
            thread.start()
        self._ensure_probe_poll()

    def _ensure_probe_poll(self) -> None:
        if self._probe_polling:
            return
        self._probe_polling = True
        self.after(60, self._poll_probe_results)

    def _poll_probe_results(self) -> None:
        """Read probe results on the Tk main thread and apply the newest one."""
        try:
            if not self.winfo_exists():
                self._probe_polling = False
                return
        except Exception:
            self._probe_polling = False
            return
        while True:
            try:
                generation, camera_index, available = self._probe_results.get_nowait()
            except queue.Empty:
                break
            self._apply_probe(generation, camera_index, available)
        with self._probe_lock:
            busy = self._probe_pending or (self._probe_thread is not None and self._probe_thread.is_alive())
        if busy:
            self.after(60, self._poll_probe_results)
        else:
            self._probe_polling = False

    def _probe_worker(self) -> None:
        """Run camera probes one at a time; newer requests replace older pending ones."""
        while True:
            with self._probe_lock:
                if not self._probe_pending:
                    self._probe_thread = None
                    return
                self._probe_pending = False
                camera_index = self._probe_pending_index
                generation = self._probe_generation
            available = probe_camera(camera_index)
            self._probe_results.put((generation, camera_index, available))

    def wait_for_probe(self, timeout: float = 5.0) -> bool:
        """Wait for an in-flight camera probe to finish before a live session starts."""
        self._probe_generation += 1
        with self._probe_lock:
            self._probe_pending = False
            thread = self._probe_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return True

    def _apply_probe(self, generation: int, camera_index: int, available: bool) -> None:
        if generation != self._probe_generation:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        if available:
            self._set_status("camera", "ok", f"Camera {camera_index} available", "Webcam opened and returned a frame")
        else:
            self._set_status(
                "camera",
                "warn",
                f"Camera {camera_index} not detected",
                "Check the connection or pick another camera in Settings.",
            )

    # ------------------------------------------------------------------- hooks
    def on_show(self, **_: object) -> None:
        self._refresh_static_status()
        self._refresh_exam_panel()
        self._probe_camera_async()
        self._schedule_exam_poll()

    def on_hide(self) -> None:
        self._cancel_exam_poll()
        self._probe_generation += 1
        with self._probe_lock:
            self._probe_pending = False
