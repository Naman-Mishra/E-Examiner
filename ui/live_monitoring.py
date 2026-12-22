"""Live Monitoring screen for eExaminer.

Camera-first layout for the three-phase workflow:

1. Attendance - face recognition marks students present from Attendify. The
   teacher sees the live roster and can confirm or correct any student.
2. Reading time - started with "Start Examination". A separate reading timer
   runs and monitoring stays off.
3. Examination - started only with the teacher's "Start Monitoring" button.
   Monitoring, event notifications, and the examination timer run here. The
   teacher can pause, resume, and end the session at any time.

Camera overlays are clean by default (no permanent seat grid) and can be
changed live with the overlay checkboxes below the feed.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from typing import Any, Optional

import customtkinter as ctk
from PIL import Image

from config import (
    COLORS,
    EVENT_LABELS,
    EVENT_MOBILE_PHONE,
    EVENT_MULTIPLE_PEOPLE,
    EVENT_UNCERTAIN_ASSOCIATION,
    REVIEW_TEACHER,
    UNDER_DESK_LIMITATION,
)
from monitoring.video_recorder import resolve_recording_path
from ui.theme import (
    fit_image,
    format_clock,
    format_confidence,
    format_short_duration,
    level_palette,
    make_button,
    make_card,
    open_local_path,
    ui_font,
)

FEED_WIDTH = 640
FEED_HEIGHT = 360
MAX_EVENT_ROWS = 40
POLL_INTERVAL_MS = 55
NOTIFICATION_MS = 7000

PHASE_TITLES = {
    "idle": ("READY", COLORS["muted"]),
    "initializing": ("STARTING CAMERA & MODELS", COLORS["accent"]),
    "attendance": ("PHASE 1 · ATTENDANCE", COLORS["accent"]),
    "reading": ("PHASE 2 · READING TIME", COLORS["accent_2"]),
    "awaiting_monitoring": ("PHASE 3 READY · TEACHER CONFIRMATION NEEDED", COLORS["amber"]),
    "monitoring": ("PHASE 3 · MONITORING ACTIVE", COLORS["green"]),
    "paused": ("MONITORING PAUSED", COLORS["amber"]),
    "ended": ("SESSION ENDED", COLORS["muted"]),
}

OVERLAY_OPTIONS = (
    ("show_skeletons", "Skeletons"),
    ("show_boxes", "Person outlines"),
    ("show_identity_labels", "Name labels"),
    ("show_phone_boxes", "Phone boxes"),
    ("show_hud", "Status HUD"),
)


class LiveStatusCard(ctk.CTkFrame):
    """Compact coloured status card used in the live side panel."""

    def __init__(self, parent, title: str) -> None:
        super().__init__(parent, fg_color=COLORS["card_alt"], corner_radius=10, height=72)
        self.grid_propagate(False)
        self.pack_propagate(False)
        self.bar = ctk.CTkFrame(self, width=4, corner_radius=2, fg_color=COLORS["muted"])
        self.bar.pack(side="left", fill="y", padx=(8, 6), pady=7)
        self.text_column = ctk.CTkFrame(self, fg_color="transparent")
        self.text_column.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=(5, 4))
        self.title_label = ctk.CTkLabel(
            self.text_column,
            text=title.upper(),
            font=ui_font(8, "bold"),
            text_color=COLORS["muted"],
            anchor="w",
            height=13,
        )
        self.title_label.pack(fill="x")
        self.value_label = ctk.CTkLabel(
            self.text_column,
            text="Waiting...",
            font=ui_font(11, "bold"),
            text_color=COLORS["muted"],
            anchor="w",
            height=18,
        )
        self.value_label.pack(fill="x")
        self.detail_label = ctk.CTkLabel(
            self.text_column,
            text="",
            font=ui_font(8),
            text_color=COLORS["muted"],
            anchor="nw",
            justify="left",
            wraplength=190,
            height=28,
        )
        self.detail_label.pack(fill="x")

    def update_state(self, level: str, value: str, detail: str = "") -> None:
        fg, bg = level_palette(level)
        self.configure(fg_color=bg)
        self.bar.configure(fg_color=fg)
        self.value_label.configure(text=value, text_color=fg)
        self.detail_label.configure(text=detail or "")


class LiveMonitoringScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self.controller = None
        self.session: Optional[dict[str, Any]] = None

        self._after_id: Optional[str] = None
        self._events_signature: Optional[tuple] = None
        self._roster_signature: Optional[tuple] = None
        self._buttons_signature: Optional[tuple] = None
        self._last_seen_event_id = 0
        self._notify_generation = 0
        self._notified_fatal = False
        self._completed = False
        self._feed_image = None
        self._placeholder: Optional[ctk.CTkLabel] = None
        self._feed_label: Optional[ctk.CTkLabel] = None
        self._banner_packed = False
        self._phase_banner_text = ""
        self._phase_banner_level = "neutral"
        self._status_cards: dict[str, LiveStatusCard] = {}
        self._overlay_vars: dict[str, tk.BooleanVar] = {}
        self._lower_panel_mode: Optional[str] = None
        self._last_phase = "idle"

        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=(10, 4))
        header.grid_columnconfigure(0, weight=1)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.grid(row=0, column=0, sticky="w")
        self.phase_label = ctk.CTkLabel(
            title_box,
            text="READY",
            font=ui_font(10, "bold"),
            text_color=COLORS["accent"],
            anchor="w",
        )
        self.phase_label.pack(anchor="w")
        self.exam_label = ctk.CTkLabel(
            title_box, text="Examination", font=ui_font(20, "bold"), text_color=COLORS["text"], anchor="w"
        )
        self.exam_label.pack(anchor="w")
        self.student_label = ctk.CTkLabel(
            title_box, text="Examination details", font=ui_font(10), text_color=COLORS["muted"], anchor="w"
        )
        self.student_label.pack(anchor="w", pady=(1, 0))

        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=1, sticky="e")
        self.recording_pill = ctk.CTkLabel(
            controls,
            text="● REC —",
            font=ui_font(10, "bold"),
            text_color=COLORS["muted"],
            fg_color=COLORS["card_alt"],
            corner_radius=9,
            padx=9,
            pady=7,
        )
        self.recording_pill.pack(side="left", padx=(0, 6))

        reading_box = ctk.CTkFrame(
            controls, fg_color=COLORS["card_alt"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        reading_box.pack(side="left", padx=(0, 6))
        ctk.CTkLabel(
            reading_box, text="READING TIME", font=ui_font(8, "bold"), text_color=COLORS["muted"]
        ).pack(anchor="w", padx=10, pady=(4, 0))
        self.reading_timer_label = ctk.CTkLabel(
            reading_box, text="--:--", font=ui_font(17, "bold"), text_color=COLORS["text"]
        )
        self.reading_timer_label.pack(anchor="w", padx=10, pady=(0, 3))

        exam_box = ctk.CTkFrame(
            controls, fg_color=COLORS["card_alt"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        exam_box.pack(side="left", padx=(0, 6))
        ctk.CTkLabel(
            exam_box, text="EXAM TIME", font=ui_font(8, "bold"), text_color=COLORS["muted"]
        ).pack(anchor="w", padx=10, pady=(4, 0))
        self.timer_label = ctk.CTkLabel(
            exam_box, text="--:--", font=ui_font(17, "bold"), text_color=COLORS["text"]
        )
        self.timer_label.pack(anchor="w", padx=10, pady=(0, 3))

        self.action_frame = ctk.CTkFrame(controls, fg_color="transparent")
        self.action_frame.pack(side="left", padx=(0, 6))
        self.start_exam_button = make_button(
            self.action_frame,
            "Start Examination  →",
            self._start_reading_clicked,
            height=40,
            width=175,
            font=ui_font(11, "bold"),
        )
        self.start_monitor_button = make_button(
            self.action_frame,
            "Start Monitoring  ▶",
            self._start_monitoring_clicked,
            kind="primary",
            height=40,
            width=170,
            font=ui_font(11, "bold"),
        )
        self.pause_button = make_button(
            self.action_frame,
            "Pause Monitoring",
            self._pause_resume_clicked,
            kind="secondary",
            height=40,
            width=140,
            font=ui_font(11, "bold"),
        )
        self.end_button = make_button(
            controls, "End Examination", self._end_clicked, kind="danger", height=40, width=135, font=ui_font(11, "bold")
        )
        self.end_button.pack(side="left")

        self.notification_bar = ctk.CTkLabel(
            self,
            text="",
            font=ui_font(11, "bold"),
            text_color=COLORS["amber"],
            fg_color=COLORS["amber_soft"],
            corner_radius=8,
            height=32,
            anchor="w",
            padx=14,
        )

        self.main_area = ctk.CTkFrame(self, fg_color="transparent")
        self.main_area.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        self.main_area.grid_columnconfigure(1, weight=1)
        self.main_area.grid_rowconfigure(0, weight=0)
        self.main_area.grid_rowconfigure(1, weight=1)

        self._build_feed()
        self._build_overlay_card()
        self._build_side_panel()

    def _build_feed(self) -> None:
        feed_card = make_card(self.main_area, fg_color="#050B14", border_color=COLORS["border"])
        feed_card.grid(row=0, column=0, sticky="new", padx=(0, 10))
        feed_card.grid_propagate(False)
        feed_card.configure(width=FEED_WIDTH + 20, height=FEED_HEIGHT + 20)

        self.feed_holder = ctk.CTkFrame(
            feed_card, fg_color="#050B14", width=FEED_WIDTH, height=FEED_HEIGHT, corner_radius=0
        )
        self.feed_holder.place(x=10, y=10)
        self.feed_holder.pack_propagate(False)
        self.feed_holder.grid_propagate(False)

        self._feed_label = ctk.CTkLabel(
            self.feed_holder, text="", width=FEED_WIDTH, height=FEED_HEIGHT, fg_color="#050B14"
        )
        self._feed_label.place(x=0, y=0)

        self._placeholder = ctk.CTkLabel(
            self.feed_holder,
            text="Starting camera and AI models...",
            font=ui_font(13, "bold"),
            text_color=COLORS["muted"],
            fg_color="#050B14",
            justify="center",
            wraplength=480,
        )
        self._placeholder.place(x=0, y=0)
        self._placeholder.lift()

    def _build_overlay_card(self) -> None:
        card = make_card(self.main_area)
        card.grid(row=1, column=0, sticky="nsew", padx=(0, 10), pady=(8, 0))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=12, pady=(8, 8))
        ctk.CTkLabel(
            inner, text="Camera overlays", font=ui_font(10, "bold"), text_color=COLORS["text"], anchor="w"
        ).pack(anchor="w")
        grid = ctk.CTkFrame(inner, fg_color="transparent")
        grid.pack(fill="x", pady=(4, 4))
        for index, (key, label) in enumerate(OVERLAY_OPTIONS):
            var = tk.BooleanVar(master=self, value=key not in ("show_seat_regions",))
            self._overlay_vars[key] = var
            box = ctk.CTkCheckBox(
                grid,
                text=label,
                variable=var,
                onvalue=True,
                offvalue=False,
                font=ui_font(10),
                text_color=COLORS["muted"],
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                checkmark_color=COLORS["button_text_dark"],
                border_color=COLORS["muted"],
                border_width=1,
                corner_radius=4,
                checkbox_width=17,
                checkbox_height=17,
                command=self._overlay_changed,
            )
            box.grid(row=index // 3, column=index % 3, sticky="w", padx=(0, 12), pady=2)
        ctk.CTkLabel(
            inner,
            text="No seat grid is drawn. Names appear only after a confident face match. "
            "Events are review indicators, never a verdict. " + UNDER_DESK_LIMITATION,
            font=ui_font(9),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=600,
        ).pack(anchor="w")

    def _build_side_panel(self) -> None:
        side = ctk.CTkFrame(self.main_area, fg_color="transparent")
        side.grid(row=0, column=1, rowspan=2, sticky="nsew")
        side.grid_columnconfigure(0, weight=1)
        side.grid_rowconfigure(1, weight=1)

        status_grid = ctk.CTkFrame(side, fg_color="transparent")
        status_grid.grid(row=0, column=0, sticky="ew")
        status_grid.grid_columnconfigure(0, weight=1, uniform="status")
        status_grid.grid_columnconfigure(1, weight=1, uniform="status")

        layout = [
            ("students", "Attendance & face IDs", 0, 0),
            ("seating", "Class view", 0, 1),
            ("posture", "Head & posture", 1, 0),
            ("hands", "Hand movement", 1, 1),
            ("phone", "Phone & objects", 2, 0),
            ("recording", "Recording", 2, 1),
        ]
        for key, title, row, column in layout:
            card = LiveStatusCard(status_grid, title)
            card.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 4, 4 if column == 0 else 0),
                pady=3,
            )
            self._status_cards[key] = card

        self.lower_panel = make_card(side)
        self.lower_panel.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.lower_panel.grid_columnconfigure(0, weight=1)
        self.lower_panel.grid_rowconfigure(1, weight=1)

        lower_header = ctk.CTkFrame(self.lower_panel, fg_color="transparent")
        lower_header.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 3))
        self.lower_title = ctk.CTkLabel(
            lower_header, text="ATTENDANCE ROSTER", font=ui_font(9, "bold"), text_color=COLORS["muted"], anchor="w"
        )
        self.lower_title.pack(side="left")
        self.lower_count_label = ctk.CTkLabel(
            lower_header, text="", font=ui_font(11, "bold"), text_color=COLORS["accent"], anchor="e"
        )
        self.lower_count_label.pack(side="right")

        self.roster_scroll = ctk.CTkScrollableFrame(
            self.lower_panel,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"],
            scrollbar_button_hover_color=COLORS["card_hover"],
        )
        self.roster_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        self.events_scroll = ctk.CTkScrollableFrame(
            self.lower_panel,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"],
            scrollbar_button_hover_color=COLORS["card_hover"],
        )
        self.events_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self.events_scroll.grid_remove()

    # ------------------------------------------------------------------ timers
    def _cancel_poll(self) -> None:
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _schedule_poll(self, delay: int = POLL_INTERVAL_MS) -> None:
        self._cancel_poll()
        try:
            self._after_id = self.after(delay, self._poll)
        except Exception:
            self._after_id = None

    def _is_current(self) -> bool:
        try:
            return self.winfo_exists() and self.app.current_screen_name == "live"
        except Exception:
            return False

    # -------------------------------------------------------------------- poll
    def _poll(self) -> None:
        self._after_id = None
        if not self._is_current():
            return
        controller = self.controller
        if controller is None:
            return
        try:
            snapshot = controller.get_snapshot()
        except Exception:
            self._schedule_poll(200)
            return
        self._apply_snapshot(snapshot)

        if snapshot.get("phase") == "ended":
            if snapshot.get("fatal_error"):
                if not self._notified_fatal:
                    self._notified_fatal = True
                    self.after(10, self._handle_fatal)
                return
            if not self._completed:
                self._completed = True
                self.after(250, self._finish_after_auto_end)
            return
        self._schedule_poll()

    def _handle_fatal(self) -> None:
        if not self._is_current():
            return
        controller = self.controller
        message = ""
        if controller is not None:
            message = str(controller.get_snapshot().get("fatal_error") or "")
        if message:
            messagebox.showerror("Examination could not continue", message, parent=self)
        if not self._completed:
            self._completed = True
            self.app.complete_exam()

    def _finish_after_auto_end(self) -> None:
        if self._completed and self._is_current():
            self.app.complete_exam()

    # ---------------------------------------------------------------- snapshot
    def _apply_snapshot(self, snapshot: dict[str, Any]) -> None:
        phase = str(snapshot.get("phase", "idle"))

        # ---- phase label ------------------------------------------------
        title, color = PHASE_TITLES.get(phase, (phase.replace("_", " ").upper(), COLORS["accent"]))
        self.phase_label.configure(text=title, text_color=color)

        # ---- timers -----------------------------------------------------
        reading_total = float(snapshot.get("reading_total_seconds") or 0.0)
        reading_remaining = float(
            snapshot.get("reading_remaining_seconds", reading_total) or 0.0
        )
        exam_remaining = float(
            snapshot.get("exam_remaining_seconds", snapshot.get("remaining_seconds", 0.0)) or 0.0
        )
        if phase in ("attendance", "initializing", "idle"):
            self.reading_timer_label.configure(text=format_clock(reading_total), text_color=COLORS["muted"])
        elif phase == "reading":
            self.reading_timer_label.configure(
                text=format_clock(reading_remaining),
                text_color=COLORS["red"] if reading_remaining <= 30 else COLORS["accent_2"],
            )
        else:
            self.reading_timer_label.configure(text=format_clock(0), text_color=COLORS["dim"])

        if phase == "monitoring":
            if exam_remaining <= 60:
                exam_color = COLORS["red"]
            elif exam_remaining <= 300:
                exam_color = COLORS["amber"]
            else:
                exam_color = COLORS["text"]
        elif phase == "paused":
            exam_color = COLORS["amber"]
        else:
            exam_color = COLORS["muted"] if phase in ("attendance", "reading", "awaiting_monitoring") else COLORS["text"]
        self.timer_label.configure(text=format_clock(exam_remaining), text_color=exam_color)

        # ---- phase buttons ----------------------------------------------
        self._update_phase_buttons(phase, snapshot)

        # ---- camera frame ------------------------------------------------
        frame = snapshot.get("frame")
        if frame is not None:
            try:
                rgb = frame[:, :, ::-1].copy()
                image = fit_image(Image.fromarray(rgb), FEED_WIDTH, FEED_HEIGHT)
                self._feed_image = ctk.CTkImage(
                    light_image=image, dark_image=image, size=(FEED_WIDTH, FEED_HEIGHT)
                )
                if self._feed_label is not None:
                    self._feed_label.configure(image=self._feed_image, text="")
                if self._placeholder is not None:
                    self._placeholder.place_forget()
            except Exception:
                pass

        # ---- status cards ------------------------------------------------
        for key, card in self._status_cards.items():
            state = snapshot.get(key) or {}
            card.update_state(
                str(state.get("level", "neutral")),
                str(state.get("value", "Waiting...")),
                str(state.get("detail", "")),
            )

        recording = snapshot.get("recording") or {}
        rec_level = str(recording.get("level", "neutral"))
        rec_value = str(recording.get("value", "● REC —"))
        fg, bg = level_palette(rec_level)
        if rec_level == "neutral":
            fg, bg = COLORS["muted"], COLORS["card_alt"]
        self.recording_pill.configure(text=rec_value, text_color=fg, fg_color=bg)

        # ---- overlay checkboxes -----------------------------------------
        overlay = snapshot.get("overlay") or {}
        for key, var in self._overlay_vars.items():
            if key in overlay and bool(var.get()) != bool(overlay[key]):
                var.set(bool(overlay[key]))

        # ---- lower panel: attendance roster or event list ---------------
        show_roster = phase in ("initializing", "attendance", "reading", "awaiting_monitoring")
        self._set_lower_panel("roster" if show_roster else "events")
        if show_roster:
            self._render_roster(list(snapshot.get("attendance_roster") or []), snapshot)
        else:
            events = list(snapshot.get("events") or [])
            self.lower_count_label.configure(text=f"{len(events)} event{'s' if len(events) != 1 else ''}")
            self._apply_events(events)

        # ---- placeholder and phase banners -------------------------------
        if frame is None and phase in ("initializing", "attendance", "reading", "awaiting_monitoring") and snapshot.get("camera_connected") is False:
            self._update_placeholder(
                "Opening the camera and loading models...\n\nThis can take a few seconds on first start."
            )
        if not snapshot.get("camera_connected", False) and phase not in ("idle", "ended", "initializing"):
            self._set_phase_banner(
                "Camera disconnected. Trying to reconnect. All phases are paused until the camera returns.",
                "warn",
            )
        elif phase == "initializing":
            self._set_phase_banner("Loading classroom models, Attendify face recognition, and camera. Please wait...", "neutral")
        elif phase == "reading":
            self._set_phase_banner(
                "Reading time is running. Face recognition stays active for attendance; monitoring is off.",
                "neutral",
            )
        elif phase == "awaiting_monitoring":
            self._set_phase_banner(
                "Reading time is over. Press Start Monitoring to begin the examination.",
                "warn",
            )
        elif phase == "paused":
            self._set_phase_banner(
                "Monitoring is paused by the teacher. No events are being generated. Press Resume Monitoring to continue.",
                "warn",
            )
        else:
            self._set_phase_banner("", "neutral")

        self._last_phase = phase

    def _update_placeholder(self, text: str) -> None:
        if self._placeholder is not None:
            try:
                self._placeholder.configure(text=text)
                self._placeholder.place(x=0, y=0)
                self._placeholder.lift()
            except Exception:
                pass

    def _update_phase_buttons(self, phase: str, snapshot: dict[str, Any]) -> None:
        signature = (
            phase,
            bool(snapshot.get("camera_connected", False)),
        )
        if signature == self._buttons_signature:
            return
        self._buttons_signature = signature
        for button in (self.start_exam_button, self.start_monitor_button, self.pause_button):
            try:
                button.pack_forget()
            except Exception:
                pass
        if phase == "attendance":
            self.start_exam_button.pack(side="left")
        elif phase == "awaiting_monitoring":
            self.start_monitor_button.pack(side="left")
        elif phase == "monitoring":
            try:
                self.pause_button.configure(text="Pause Monitoring")
            except Exception:
                pass
            self.pause_button.pack(side="left")
        elif phase == "paused":
            try:
                self.pause_button.configure(text="Resume Monitoring")
            except Exception:
                pass
            self.pause_button.pack(side="left")

    # ------------------------------------------------------------------ banners
    def _set_phase_banner(self, text: str, level: str) -> None:
        self._phase_banner_text = text
        self._phase_banner_level = level
        if self._notify_generation > 0 and self._banner_is_notification:
            return
        if text:
            self._show_banner(text, level)
        else:
            self._hide_banner()

    _banner_is_notification = False

    def _show_banner(self, text: str, level: str = "warn") -> None:
        fg, bg = level_palette(level)
        self.notification_bar.configure(text=text, text_color=fg, fg_color=bg)
        if not self._banner_packed:
            try:
                self.notification_bar.pack(fill="x", padx=20, pady=(0, 6), before=self.main_area)
                self._banner_packed = True
            except Exception:
                self._banner_packed = True
        else:
            try:
                self.notification_bar.pack_configure(before=self.main_area)
            except Exception:
                pass

    def _hide_banner(self) -> None:
        if self._banner_packed:
            try:
                self.notification_bar.pack_forget()
            except Exception:
                pass
            self._banner_packed = False

    # ------------------------------------------------------------------- roster
    def _set_lower_panel(self, mode: str) -> None:
        if mode == self._lower_panel_mode:
            return
        self._lower_panel_mode = mode
        if mode == "roster":
            self.lower_title.configure(text="ATTENDANCE ROSTER")
            self.events_scroll.grid_remove()
            self.roster_scroll.grid()
        else:
            self.lower_title.configure(text="LIVE EVENT NOTIFICATIONS")
            self.roster_scroll.grid_remove()
            self.events_scroll.grid()

    def _render_roster(self, roster: list[dict[str, Any]], snapshot: dict[str, Any]) -> None:
        counts = snapshot.get("attendance_counts") or {}
        self.lower_count_label.configure(
            text=f"{counts.get('present', 0)} present · {counts.get('unconfirmed', 0)} unconfirmed · {counts.get('absent', 0)} absent"
        )
        signature = tuple(
            (
                item.get("student_id"),
                item.get("status"),
                item.get("source"),
                item.get("seat_id"),
                item.get("name"),
            )
            for item in roster
        )
        if signature == self._roster_signature:
            return
        self._roster_signature = signature
        for child in self.roster_scroll.winfo_children():
            child.destroy()
        if not roster:
            ctk.CTkLabel(
                self.roster_scroll,
                text="No students in the Attendify roster for this examination.",
                font=ui_font(11),
                text_color=COLORS["dim"],
                justify="center",
                wraplength=320,
            ).pack(pady=24)
            return
        for item in roster:
            self._build_roster_row(item)

    def _build_roster_row(self, item: dict[str, Any]) -> None:
        status = str(item.get("status") or "Absent")
        if status == "Present":
            color, bg = COLORS["green"], COLORS["green_soft"]
        elif status == "Unconfirmed":
            color, bg = COLORS["amber"], COLORS["amber_soft"]
        else:
            color, bg = COLORS["red"], COLORS["red_soft"]
        row = ctk.CTkFrame(self.roster_scroll, fg_color=COLORS["card_alt"], corner_radius=9)
        row.pack(fill="x", padx=3, pady=3)
        row.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(row, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=9, pady=(6, 1))
        ctk.CTkLabel(
            top,
            text=f"{item.get('name', '')} ({item.get('student_id', '')})",
            font=ui_font(10, "bold"),
            text_color=COLORS["text"],
            anchor="w",
            justify="left",
            wraplength=200,
        ).pack(side="left")
        badge = ctk.CTkLabel(
            top,
            text=status,
            font=ui_font(8, "bold"),
            text_color=color,
            fg_color=bg,
            corner_radius=7,
            padx=6,
            pady=2,
        )
        badge.pack(side="right")

        seat = str(item.get("seat_id") or "").strip()
        source = str(item.get("source") or "")
        detail = " · ".join(part for part in (
            f"Seat {seat}" if seat else "No seat",
            source,
            f"{float(item.get('confidence') or 0.0):.0%} face match" if item.get("confidence") is not None else "",
        ) if part)
        ctk.CTkLabel(
            row,
            text=detail,
            font=ui_font(8),
            text_color=COLORS["muted"],
            anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=9)

        buttons = ctk.CTkFrame(row, fg_color="transparent")
        buttons.grid(row=2, column=0, sticky="ew", padx=9, pady=(3, 6))
        student_id = str(item.get("student_id") or "")
        if status != "Present":
            make_button(
                buttons,
                "Confirm Present",
                lambda sid=student_id: self._confirm_attendance(sid, True),
                kind="primary",
                height=24,
                width=112,
                font=ui_font(9, "bold"),
            ).pack(side="left")
        if status != "Absent":
            make_button(
                buttons,
                "Mark Absent",
                lambda sid=student_id: self._confirm_attendance(sid, False),
                kind="outline",
                height=24,
                width=90,
                font=ui_font(9, "bold"),
            ).pack(side="left", padx=(6, 0))

    def _confirm_attendance(self, student_id: str, present: bool) -> None:
        controller = self.controller
        if controller is None:
            return
        try:
            controller.confirm_attendance(student_id, present)
        except Exception as exc:
            messagebox.showwarning("Could not update attendance", str(exc), parent=self)

    # -------------------------------------------------------------------- events
    def _apply_events(self, events: list[dict[str, Any]]) -> None:
        signature = tuple(
            (
                event.get("id"),
                round(float(event.get("duration_seconds") or 0.0), 1),
                event.get("confidence"),
                event.get("review_status"),
                event.get("event_detail"),
                event.get("recording_path"),
                event.get("student_id"),
                event.get("student_name"),
                event.get("seat_number"),
                event.get("tracking_id"),
            )
            for event in events
        )
        if signature != self._events_signature:
            self._events_signature = signature
            self._rebuild_events(events)
        self._notify_new_events(events)

    @staticmethod
    def _who_text(event: dict[str, Any]) -> str:
        student_id = str(event.get("student_id") or "").strip()
        student_name = str(event.get("student_name") or "").strip() or "Unidentified student"
        seat = str(event.get("seat_number") or "").strip()
        track = str(event.get("tracking_id") or "").strip()
        if student_id:
            return f"{student_name} ({student_id})" + (f" · Seat {seat}" if seat else "")
        parts = [student_name]
        if seat:
            parts.append(f"Seat {seat}")
        if track:
            parts.append(f"Track {track}")
        return " · ".join(parts)

    def _notify_new_events(self, events: list[dict[str, Any]]) -> None:
        max_id = max((int(event.get("id") or 0) for event in events), default=0)
        if max_id <= self._last_seen_event_id:
            return
        new_events = [event for event in events if int(event.get("id") or 0) > self._last_seen_event_id]
        self._last_seen_event_id = max_id
        if not new_events:
            return
        latest = new_events[-1]
        label = EVENT_LABELS.get(latest.get("event_type", ""), latest.get("event_type", "Event"))
        time_text = str(latest.get("timestamp", ""))[11:19]
        status_text = latest.get("review_status", "Flagged for Review")
        level = "alert" if status_text == REVIEW_TEACHER else "warn"
        alert_types = (EVENT_MOBILE_PHONE, EVENT_MULTIPLE_PEOPLE, EVENT_UNCERTAIN_ASSOCIATION)
        prefix = "NEW ALERT" if latest.get("event_type") in alert_types else "NEW EVENT"
        who = self._who_text(latest)
        self._notify_generation += 1
        generation = self._notify_generation
        text = f"{prefix}  ·  {who}  ·  {label}  ·  {time_text}  ·  {status_text}"
        if len(text) > 155:
            text = text[:152] + "..."
        self._banner_is_notification = True
        self._show_banner(text, level)
        try:
            self.after(NOTIFICATION_MS, lambda: self._expire_notification(generation))
        except Exception:
            pass

    def _expire_notification(self, generation: int) -> None:
        if generation != self._notify_generation or not self._is_current():
            return
        self._banner_is_notification = False
        if self._phase_banner_text:
            self._show_banner(self._phase_banner_text, self._phase_banner_level)
        else:
            self._hide_banner()

    def _rebuild_events(self, events: list[dict[str, Any]]) -> None:
        for child in self.events_scroll.winfo_children():
            child.destroy()
        if not events:
            ctk.CTkLabel(
                self.events_scroll,
                text="No events flagged yet.\nAlerts appear here in real time with the student, seat, and track ID.",
                font=ui_font(11),
                text_color=COLORS["dim"],
                justify="center",
                wraplength=320,
            ).pack(pady=22)
            return
        shown = events[-MAX_EVENT_ROWS:]
        for event in reversed(shown):
            self._build_event_row(event)
        if len(events) > MAX_EVENT_ROWS:
            ctk.CTkLabel(
                self.events_scroll,
                text=f"Showing the latest {MAX_EVENT_ROWS} of {len(events)} events. The full list is in the examination history.",
                font=ui_font(9),
                text_color=COLORS["dim"],
                wraplength=330,
                justify="left",
            ).pack(anchor="w", padx=6, pady=(4, 8))

    def _build_event_row(self, event: dict[str, Any]) -> None:
        status = str(event.get("review_status", "Flagged for Review"))
        is_verification = status == REVIEW_TEACHER
        accent, accent_bg = (
            (COLORS["red"], COLORS["red_soft"]) if is_verification else (COLORS["amber"], COLORS["amber_soft"])
        )
        row = ctk.CTkFrame(self.events_scroll, fg_color=COLORS["card_alt"], corner_radius=9)
        row.pack(fill="x", padx=3, pady=3)
        row.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(row, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(7, 0))
        ctk.CTkLabel(
            top,
            text=f"{str(event.get('timestamp', ''))[11:19]}  ·  {EVENT_LABELS.get(event.get('event_type', ''), event.get('event_type', 'Event'))}",
            font=ui_font(10, "bold"),
            text_color=COLORS["text"],
            anchor="w",
            justify="left",
            wraplength=330,
        ).pack(anchor="w")
        ctk.CTkLabel(
            top,
            text=self._who_text(event),
            font=ui_font(9, "bold"),
            text_color=COLORS["accent"] if event.get("student_id") else COLORS["amber"],
            anchor="w",
            justify="left",
            wraplength=330,
        ).pack(anchor="w", pady=(1, 0))

        detail = str(event.get("event_detail") or "").strip()
        if detail:
            ctk.CTkLabel(
                row,
                text=detail,
                font=ui_font(9),
                text_color=COLORS["muted"],
                anchor="w",
                justify="left",
                wraplength=335,
            ).grid(row=1, column=0, sticky="ew", padx=10, pady=(1, 2))

        bottom = ctk.CTkFrame(row, fg_color="transparent")
        bottom.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 6))
        meta = f"{format_short_duration(event.get('duration_seconds'))}  ·  conf {format_confidence(event.get('confidence'))}"
        ctk.CTkLabel(
            bottom, text=meta, font=ui_font(9), text_color=COLORS["dim"], anchor="w"
        ).pack(side="left")
        recording = str(event.get("recording_path") or "").strip()
        if recording:
            make_button(
                bottom,
                "Open Clip",
                lambda p=recording: self._open_recording(p),
                kind="outline",
                height=24,
                width=72,
                font=ui_font(9, "bold"),
            ).pack(side="left", padx=(8, 0))
        badge = ctk.CTkLabel(
            bottom,
            text=status,
            font=ui_font(8, "bold"),
            text_color=accent,
            fg_color=accent_bg,
            corner_radius=7,
            padx=6,
            pady=2,
        )
        badge.pack(side="right")

    # ------------------------------------------------------------------ actions
    def _overlay_changed(self) -> None:
        controller = self.controller
        if controller is None:
            return
        try:
            controller.set_overlay({key: bool(var.get()) for key, var in self._overlay_vars.items()})
        except Exception:
            pass

    def _start_reading_clicked(self) -> None:
        controller = self.controller
        if controller is None:
            return
        if not controller.start_reading():
            messagebox.showinfo(
                "Cannot start reading time",
                "Start Examination is available only during the attendance phase.",
                parent=self,
            )

    def _start_monitoring_clicked(self) -> None:
        controller = self.controller
        if controller is None:
            return
        if not messagebox.askyesno(
            "Start monitoring",
            "Start examination monitoring now?\n\nPosture, hand movement, visible phone, and seat checks will begin. "
            "The examination countdown starts now.",
            parent=self,
        ):
            return
        if not controller.start_monitoring():
            messagebox.showinfo(
                "Cannot start monitoring",
                "Start Monitoring is available after the attendance phase.",
                parent=self,
            )

    def _pause_resume_clicked(self) -> None:
        controller = self.controller
        if controller is None:
            return
        snapshot = controller.get_snapshot()
        if snapshot.get("phase") == "paused":
            controller.resume()
        else:
            controller.pause()
        self._buttons_signature = None

    def _open_recording(self, stored_path: str) -> None:
        path = resolve_recording_path(stored_path)
        if path is None or not path.exists():
            messagebox.showwarning(
                "Recording not found",
                f"The clip file is missing or was removed by retention.\n\n{stored_path}",
                parent=self,
            )
            return
        if not open_local_path(path):
            messagebox.showwarning(
                "Could not open recording",
                f"The clip could not be opened automatically.\n\nPath: {path}",
                parent=self,
            )

    def _end_clicked(self) -> None:
        if self._completed:
            return
        if not messagebox.askyesno(
            "End examination",
            "End this examination now?\n\nThe webcam will be released and the examination summary will open.",
            parent=self,
        ):
            return
        self._completed = True
        self._cancel_poll()
        try:
            self.end_button.configure(state="disabled", text="Ending...")
            self.update_idletasks()
        except Exception:
            pass
        self.app.complete_exam()

    # -------------------------------------------------------------------- hooks
    def on_show(self, session_id: Optional[int] = None, controller=None, **_: object) -> None:
        self._cancel_poll()
        self._notify_generation += 1
        self._banner_is_notification = False
        self._events_signature = None
        self._roster_signature = None
        self._buttons_signature = None
        self._last_seen_event_id = 0
        self._notified_fatal = False
        self._completed = False
        self._feed_image = None
        self._banner_packed = False
        self._lower_panel_mode = None
        self._phase_banner_text = ""
        self._last_phase = "idle"
        try:
            self.notification_bar.pack_forget()
        except Exception:
            pass
        try:
            self.end_button.configure(state="normal", text="End Examination")
        except Exception:
            pass

        # Overlay toggles start from the saved settings.
        settings = self.app.settings
        overlay = {
            "show_skeletons": bool(settings.show_skeletons),
            "show_boxes": bool(settings.show_boxes),
            "show_identity_labels": bool(settings.show_identity_labels),
            "show_phone_boxes": bool(settings.show_phone_boxes),
            "show_hud": bool(settings.show_hud),
        }
        for key, var in self._overlay_vars.items():
            var.set(overlay.get(key, True))

        self.controller = controller if controller is not None else self.app.controller
        if self.controller is None:
            if session_id is not None:
                self.session = self.app.db.get_session(int(session_id))
            else:
                self.session = None
        else:
            self.session = self.app.db.get_session(self.controller.session_id)

        if self.session:
            exam_name = self.session.get("exam_name", "Examination")
            subject = str(self.session.get("subject") or "").strip()
            self.exam_label.configure(text=f"{exam_name} · {subject}" if subject else exam_name)
            minutes = int(self.session.get("planned_duration_minutes") or 0)
            reading = int(self.session.get("reading_time_minutes") or 0)
            roster = self.session.get("roster") or []
            exam_date = str(self.session.get("exam_date") or "")
            class_name = str((self.session.get("settings") or {}).get("class_name") or "").strip()
            self.student_label.configure(
                text=(
                    (f"Class: {class_name}  ·  " if class_name else "")
                    + f"Date: {exam_date or '—'}  ·  {len(roster)} registered student(s)  ·  "
                    f"Exam: {minutes} min  ·  Reading: {reading} min"
                )
            )
            planned = minutes * 60
            reading_seconds = reading * 60
        else:
            self.exam_label.configure(text="Examination")
            self.student_label.configure(text="Session details unavailable")
            planned = 0
            reading_seconds = 0

        self.reading_timer_label.configure(text=format_clock(reading_seconds), text_color=COLORS["muted"])
        self.timer_label.configure(text=format_clock(planned), text_color=COLORS["muted"])
        self.phase_label.configure(text="READY", text_color=COLORS["accent"])
        self.recording_pill.configure(text="● REC —", text_color=COLORS["muted"], fg_color=COLORS["card_alt"])
        for card in self._status_cards.values():
            card.update_state("neutral", "Starting...", "")
        self.lower_count_label.configure(text="")

        try:
            if self._feed_label is not None:
                self._feed_label.destroy()
        except Exception:
            pass
        self._feed_label = ctk.CTkLabel(
            self.feed_holder, text="", width=FEED_WIDTH, height=FEED_HEIGHT, fg_color="#050B14"
        )
        self._feed_label.place(x=0, y=0)
        self._update_placeholder(
            "Starting the examination session...\n\nLoading YOLO Pose, Attendify face recognition, "
            "and object detection.\nThis can take a few seconds on first start."
        )
        for child in self.events_scroll.winfo_children():
            child.destroy()
        for child in self.roster_scroll.winfo_children():
            child.destroy()
        if self.controller is None:
            self._set_lower_panel("events")
            self._show_banner("No examination session is active. Return to the dashboard.", "warn")
            return
        # Apply the saved overlay defaults to the controller right away.
        try:
            self.controller.set_overlay(overlay)
        except Exception:
            pass
        self._set_lower_panel("roster")
        self._schedule_poll(60)

    def on_hide(self) -> None:
        self._cancel_poll()
        self._notify_generation += 1
        self._hide_banner()
