"""Examination Summary screen with breakdown, review controls, recordings, and Excel export."""
from __future__ import annotations

from tkinter import messagebox
from typing import Any, Optional

import customtkinter as ctk

import config
from config import (
    COLORS,
    EVENT_LABELS,
    EVENT_MOBILE_PHONE,
    EVENT_MULTIPLE_PEOPLE,
    EVENT_OUTSIDE_REGION,
    EVENT_INSUFFICIENT_VISIBILITY,
    EVENT_UNCERTAIN_ASSOCIATION,
    EVENT_REPEATED_HAND_MOVEMENT,
    EVENT_REPEATED_SIDEWAYS_HEAD,
    EVENT_SUSTAINED_DOWNWARD_HEAD,
    EVENT_UNUSUAL_BODY_POSTURE,
    REVIEW_FLAGGED,
    REVIEW_NORMAL,
    REVIEW_STATUSES,
    REVIEW_TEACHER,
)
from monitoring.video_recorder import resolve_recording_path
from reports.excel_exporter import (
    compute_summary,
    display_timestamp,
    export_exam_report,
    parse_timestamp,
    status_label,
)
from ui.theme import (
    clear_children,
    format_confidence,
    format_short_duration,
    make_button,
    make_card,
    open_local_path,
    page_header,
    ui_font,
)

CATEGORY_COLORS = {
    "FACE_NOT_DETECTED": COLORS["amber"],
    "MULTIPLE_FACES": COLORS["red"],
    "REPEATED_HEAD_MOVEMENT": COLORS["purple"],
    "SUSTAINED_GAZE_DEVIATION": COLORS["blue"],
    EVENT_MOBILE_PHONE: COLORS["red"],
    EVENT_SUSTAINED_DOWNWARD_HEAD: COLORS["amber"],
    EVENT_REPEATED_SIDEWAYS_HEAD: COLORS["purple"],
    EVENT_UNUSUAL_BODY_POSTURE: COLORS["amber"],
    EVENT_REPEATED_HAND_MOVEMENT: COLORS["blue"],
    EVENT_MULTIPLE_PEOPLE: COLORS["red"],
    EVENT_OUTSIDE_REGION: COLORS["amber"],
    EVENT_INSUFFICIENT_VISIBILITY: COLORS["blue"],
    EVENT_UNCERTAIN_ASSOCIATION: COLORS["red"],
}

STATUS_COLORS = {
    REVIEW_TEACHER: COLORS["red"],
    REVIEW_FLAGGED: COLORS["amber"],
    REVIEW_NORMAL: COLORS["green"],
}


def _compact_timestamp(value: Any) -> str:
    parsed = parse_timestamp(value)
    if parsed is None:
        return "Not available"
    return parsed.strftime("%d %b %Y\n%H:%M:%S")


class ExaminationSummaryScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self.session: Optional[dict[str, Any]] = None
        self.events: list[dict[str, Any]] = []
        self.summary: Optional[dict[str, Any]] = None
        self._export_path = None
        self._info_values: dict[str, ctk.CTkLabel] = {}
        self._info_details: dict[str, ctk.CTkLabel] = {}
        self._roster_options: dict[str, dict[str, Any]] = {}
        self.export_button: Optional[ctk.CTkButton] = None
        self.export_status: Optional[ctk.CTkLabel] = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = page_header(
            self,
            "Examination Summary",
            "Review the grouped indicators from this session. Every event needs teacher judgement, not an automatic verdict.",
        )
        make_button(
            header, "Back to Dashboard", lambda: self.app.navigate("dashboard"), kind="secondary", height=36, width=155, font=ui_font(11, "bold")
        ).pack(side="right", anchor="n")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(2, 12))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(1, weight=1)

        self._build_info_strip(body)
        self._build_main(body)
        self._build_actions(body)

    def _build_info_strip(self, body) -> None:
        strip = ctk.CTkFrame(body, fg_color="transparent")
        strip.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        cards = [
            ("student", "CLASSROOM / STUDENT"),
            ("exam", "EXAMINATION"),
            ("session", "SESSION"),
            ("duration", "DURATION"),
            ("flagged", "FLAGGED EVENTS"),
        ]
        for column, (key, title) in enumerate(cards):
            strip.grid_columnconfigure(column, weight=1, uniform="info")
            card = make_card(strip, corner_radius=12)
            card.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 4, 0 if column == len(cards) - 1 else 4),
            )
            ctk.CTkLabel(
                card, text=title, font=ui_font(9, "bold"), text_color=COLORS["muted"], anchor="w"
            ).pack(fill="x", padx=12, pady=(10, 2))
            value = ctk.CTkLabel(
                card,
                text="—",
                font=ui_font(14, "bold"),
                text_color=COLORS["text"],
                anchor="w",
                justify="left",
                wraplength=180,
            )
            value.pack(fill="x", padx=12)
            detail = ctk.CTkLabel(
                card,
                text="",
                font=ui_font(9),
                text_color=COLORS["muted"],
                anchor="nw",
                justify="left",
                wraplength=180,
            )
            detail.pack(fill="x", padx=12, pady=(2, 10))
            self._info_values[key] = value
            self._info_details[key] = detail

    def _build_main(self, body) -> None:
        main = ctk.CTkFrame(body, fg_color="transparent")
        main.grid(row=1, column=0, sticky="nsew")
        main.grid_columnconfigure(0, weight=2, uniform="summary")
        main.grid_columnconfigure(1, weight=3, uniform="summary")
        main.grid_rowconfigure(0, weight=1)

        breakdown_card = make_card(main)
        breakdown_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        breakdown_card.grid_columnconfigure(0, weight=1)
        breakdown_card.grid_rowconfigure(1, weight=1)
        breakdown_header = ctk.CTkFrame(breakdown_card, fg_color="transparent")
        breakdown_header.grid(row=0, column=0, sticky="ew", padx=16, pady=(13, 6))
        ctk.CTkLabel(
            breakdown_header, text="Event Breakdown", font=ui_font(15, "bold"), text_color=COLORS["text"], anchor="w"
        ).pack(anchor="w")
        ctk.CTkLabel(
            breakdown_header,
            text="Grouped counts and total visible duration",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        self.breakdown_body = ctk.CTkScrollableFrame(
            breakdown_card, fg_color="transparent", corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"], scrollbar_button_hover_color=COLORS["card_hover"],
        )
        self.breakdown_body.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 6))
        self.breakdown_body.grid_columnconfigure(0, weight=1)

        self.breakdown_note = ctk.CTkLabel(
            breakdown_card,
            text="",
            font=ui_font(10),
            text_color=COLORS["green"],
            fg_color=COLORS["green_soft"],
            corner_radius=9,
            justify="left",
            anchor="w",
            wraplength=290,
        )
        self.breakdown_note.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 12))

        events_card = make_card(main)
        events_card.grid(row=0, column=1, sticky="nsew")
        events_card.grid_columnconfigure(0, weight=1)
        events_card.grid_rowconfigure(1, weight=1)

        events_header = ctk.CTkFrame(events_card, fg_color="transparent")
        events_header.grid(row=0, column=0, sticky="ew", padx=14, pady=(13, 4))
        ctk.CTkLabel(
            events_header, text="Monitoring Events", font=ui_font(15, "bold"), text_color=COLORS["text"], anchor="w"
        ).pack(side="left")
        self.events_count_pill = ctk.CTkLabel(
            events_header,
            text="0 events",
            font=ui_font(10, "bold"),
            text_color=COLORS["accent"],
            fg_color=COLORS["accent_soft"],
            corner_radius=9,
            padx=10,
            pady=3,
        )
        self.events_count_pill.pack(side="right")
        ctk.CTkLabel(
            events_header,
            text="Change review status, play saved clips, or confirm a student identity.",
            font=ui_font(9),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(side="left", padx=(10, 0))

        self.events_scroll = ctk.CTkScrollableFrame(
            events_card,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"],
            scrollbar_button_hover_color=COLORS["card_hover"],
        )
        self.events_scroll.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

    def _build_actions(self, body) -> None:
        actions = ctk.CTkFrame(body, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.export_button = make_button(
            actions, "Export to Excel", self._export_clicked, height=42, width=170, font=ui_font(12, "bold")
        )
        self.export_button.pack(side="left")
        make_button(
            actions, "Open Reports Folder", self._open_reports_folder, kind="secondary", height=42, width=165, font=ui_font(11, "bold")
        ).pack(side="left", padx=(8, 0))
        make_button(
            actions, "Open Recordings Folder", self._open_recordings_folder, kind="outline", height=42, width=175, font=ui_font(11, "bold")
        ).pack(side="left", padx=(8, 0))
        self.export_status = ctk.CTkLabel(
            actions,
            text="",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=460,
        )
        self.export_status.pack(side="left", padx=(12, 0), fill="x", expand=True)

    # ----------------------------------------------------------------- rendering
    def _render_missing(self) -> None:
        for key in self._info_values:
            self._info_values[key].configure(text="—", text_color=COLORS["muted"])
            self._info_details[key].configure(text="Session not found" if key == "flagged" else "")
        if self.export_button is not None:
            self.export_button.configure(state="disabled")
        self._set_export_status("No session selected. Open a session from Examination History.", "muted")
        self.events_count_pill.configure(text="0 events")
        clear_children(self.events_scroll)
        ctk.CTkLabel(
            self.events_scroll,
            text="This examination session could not be found in the local database.",
            font=ui_font(12),
            text_color=COLORS["muted"],
            justify="center",
        ).pack(pady=40)
        clear_children(self.breakdown_body)
        self.breakdown_note.configure(text="", fg_color=COLORS["card"])
        self.breakdown_note.grid_remove()

    def _render_session(self, session: dict[str, Any], events: list[dict[str, Any]]) -> None:
        summary = compute_summary(session, events)
        self.summary = summary
        if self.export_button is not None:
            self.export_button.configure(state="normal")
        self.breakdown_note.grid()

        planned_minutes = int(session.get("planned_duration_minutes") or 0)
        monitored = summary["monitored_duration_seconds"]
        duration_text = format_short_duration(monitored) if monitored is not None else "Not started"
        raw_status = str(session.get("status", ""))
        status_text = {
            "completed": "Completed",
            "time_expired": "Time expired",
            "camera_error": "Camera error",
            "cancelled": "Cancelled",
            "error": "Stopped by error",
            "active": "In progress",
            "initializing": "Not started",
            "attendance": "Attendance phase",
            "reading": "Reading time",
            "awaiting_monitoring": "Awaiting confirmation",
            "monitoring": "Monitoring",
            "paused": "Paused",
        }.get(raw_status, status_label(raw_status))

        self._info_values["student"].configure(text=session.get("student_name", "—"), text_color=COLORS["text"])
        self._info_values["student"].configure(wraplength=180)
        student_detail = f"ID: {session.get('student_id', '—')}"
        if session.get("attendance_status"):
            student_detail += f"\nAttendance: {session['attendance_status']}"
        if session.get("seat_number"):
            student_detail += f"\nSeats: {session['seat_number']}"
        self._info_details["student"].configure(text=student_detail)
        self._info_values["exam"].configure(text=session.get("exam_name", "—"), text_color=COLORS["text"])
        subject_text = str(session.get("subject") or "").strip()
        self._info_details["exam"].configure(
            text=((f"Subject: {subject_text}\n" if subject_text else "")
                  + display_timestamp(session.get("started_at") or session.get("created_at")))
        )
        self._info_values["session"].configure(text=status_text, text_color=COLORS["text"])
        self._info_details["session"].configure(
            text=f"Start: {_compact_timestamp(session.get('started_at'))}\nEnd: {_compact_timestamp(session.get('ended_at'))}"
        )
        self._info_values["duration"].configure(text=duration_text, text_color=COLORS["text"])
        self._info_details["duration"].configure(
            text=f"Planned: {planned_minutes} min · {len(session.get('roster') or [])} student(s)"
        )
        flagged = int(summary["total_events"])
        flagged_color = COLORS["red"] if flagged else COLORS["green"]
        self._info_values["flagged"].configure(text=str(flagged), text_color=flagged_color)
        self._info_details["flagged"].configure(
            text=f"{flagged - summary['events_reviewed_normal']} unresolved · "
            f"{summary['events_reviewed_normal']} reviewed · "
            f"{summary['events_with_recordings']} clip(s)"
        )

        clear_children(self.breakdown_body)
        row_index = 0
        for category in summary["by_category"]:
            if category["count"] == 0 and category["event_type"] not in (
                EVENT_SUSTAINED_DOWNWARD_HEAD, EVENT_MOBILE_PHONE, EVENT_UNCERTAIN_ASSOCIATION
            ):
                continue
            row = ctk.CTkFrame(self.breakdown_body, fg_color="transparent", height=34)
            row.grid(row=row_index, column=0, sticky="ew", pady=2)
            row.grid_columnconfigure(1, weight=1)
            row.grid_propagate(False)
            row_index += 1
            color = CATEGORY_COLORS.get(category["event_type"], COLORS["muted"])
            ctk.CTkLabel(row, text="●", font=ui_font(10), text_color=color, width=14, height=32).grid(
                row=0, column=0, rowspan=2, sticky="nw"
            )
            ctk.CTkLabel(
                row,
                text=category["label"],
                font=ui_font(10, "bold"),
                text_color=COLORS["text"] if category["count"] else COLORS["muted"],
                anchor="w",
                height=17,
            ).grid(row=0, column=1, sticky="w")
            ctk.CTkLabel(
                row,
                text=f"Duration {format_short_duration(category['duration_seconds'])}",
                font=ui_font(8),
                text_color=COLORS["dim"],
                anchor="w",
                height=14,
            ).grid(row=1, column=1, sticky="w")
            ctk.CTkLabel(
                row,
                text=str(category["count"]),
                font=ui_font(11, "bold"),
                text_color=color if category["count"] else COLORS["dim"],
                anchor="e",
                height=32,
            ).grid(row=0, column=2, rowspan=2, sticky="e", padx=(6, 0))

        if flagged == 0:
            self.breakdown_note.configure(
                text="No monitoring events were flagged in this session. This is not a judgement or a cheating verdict.",
                text_color=COLORS["green"],
                fg_color=COLORS["green_soft"],
            )
        else:
            self.breakdown_note.configure(
                text="Indicators only: review the events, clips, and student identities with the examination rules before drawing any conclusion.",
                text_color=COLORS["amber"],
                fg_color=COLORS["amber_soft"],
            )

        self.events_count_pill.configure(text=f"{len(events)} event{'s' if len(events) != 1 else ''}")
        clear_children(self.events_scroll)
        if not events:
            ctk.CTkLabel(
                self.events_scroll,
                text="No monitoring events were recorded during this session.\n\nA quiet session is not an automatic clearance; use your normal exam supervision judgement.",
                font=ui_font(11),
                text_color=COLORS["muted"],
                justify="center",
                wraplength=420,
            ).pack(pady=40)
            return
        for event in reversed(events):
            self._build_event_row(event)
        self._set_export_status("Choose Export to Excel to save this report in generated_reports.", "muted")

    def _build_event_row(self, event: dict[str, Any]) -> None:
        event_id = int(event.get("id") or 0)
        status = str(event.get("review_status", REVIEW_FLAGGED))
        if status not in STATUS_COLORS:
            status = REVIEW_FLAGGED
        accent = STATUS_COLORS[status]

        row = ctk.CTkFrame(self.events_scroll, fg_color=COLORS["card_alt"], corner_radius=9)
        row.pack(fill="x", padx=4, pady=3)
        row.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(row, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(7, 1))
        ctk.CTkLabel(
            top,
            text=f"{event.get('timestamp', '')}  ·  {EVENT_LABELS.get(event.get('event_type', ''), event.get('event_type', 'Event'))}",
            font=ui_font(10, "bold"),
            text_color=COLORS["text"],
            anchor="w",
            justify="left",
            wraplength=390,
        ).pack(anchor="w")
        ctk.CTkLabel(
            top,
            text=self._who_text(event),
            font=ui_font(9, "bold"),
            text_color=COLORS["accent"] if event.get("student_id") else COLORS["amber"],
            anchor="w",
            justify="left",
            wraplength=390,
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
                wraplength=410,
            ).grid(row=1, column=0, sticky="ew", padx=10, pady=(1, 2))

        meta_line = (
            f"Duration {format_short_duration(event.get('duration_seconds'))}  ·  "
            f"confidence {format_confidence(event.get('confidence'))}"
        )
        recording = str(event.get("recording_path") or "").strip()
        if recording:
            meta_line += f"  ·  clip {recording.split('/')[-1].split(chr(92))[-1]}"
        ctk.CTkLabel(
            row, text=meta_line, font=ui_font(9), text_color=COLORS["dim"], anchor="w",
            justify="left", wraplength=410,
        ).grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 2))

        controls = ctk.CTkFrame(row, fg_color="transparent")
        controls.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 7))
        ctk.CTkLabel(
            controls, text="Review status", font=ui_font(8, "bold"), text_color=COLORS["muted"]
        ).pack(side="left")
        status_menu = ctk.CTkOptionMenu(
            controls,
            values=list(REVIEW_STATUSES),
            width=196,
            height=26,
            corner_radius=7,
            fg_color=COLORS["card"],
            button_color=COLORS["card_hover"],
            button_hover_color=COLORS["accent_soft"],
            text_color=accent,
            dropdown_fg_color=COLORS["card"],
            dropdown_hover_color=COLORS["card_hover"],
            dropdown_text_color=COLORS["text"],
            font=ui_font(9, "bold"),
            command=lambda new_status, eid=event_id: self._change_review_status(eid, new_status),
        )
        status_menu.set(status)
        status_menu.pack(side="left", padx=(5, 8))

        if recording:
            make_button(
                controls,
                "Play Recording",
                lambda p=recording: self._play_recording(p),
                kind="outline",
                height=26,
                width=112,
                font=ui_font(9, "bold"),
            ).pack(side="left")

        association = str(event.get("association_status") or "")
        needs_confirmation = association not in ("face_recognition", "confirmed_by_teacher", "seat_assignment") or not str(event.get("student_id") or "").strip()
        if needs_confirmation:
            if self._roster_options:
                ctk.CTkLabel(
                    controls, text="Confirm student", font=ui_font(8, "bold"), text_color=COLORS["amber"]
                ).pack(side="left", padx=(8, 0))
                assign_menu = ctk.CTkOptionMenu(
                    controls,
                    values=["Assign student..."] + list(self._roster_options.keys()),
                    width=170,
                    height=26,
                    corner_radius=7,
                    fg_color=COLORS["card"],
                    button_color=COLORS["card_hover"],
                    button_hover_color=COLORS["accent_soft"],
                    text_color=COLORS["amber"],
                    dropdown_fg_color=COLORS["card"],
                    dropdown_hover_color=COLORS["card_hover"],
                    dropdown_text_color=COLORS["text"],
                    font=ui_font(9, "bold"),
                    command=lambda label, eid=event_id: self._confirm_student(eid, label),
                )
                assign_menu.set("Assign student...")
                assign_menu.pack(side="left", padx=(4, 0))
            else:
                ctk.CTkLabel(
                    controls, text="Identity needs confirmation", font=ui_font(8, "bold"), text_color=COLORS["amber"]
                ).pack(side="left", padx=(8, 0))

    def _who_text(self, event: dict[str, Any]) -> str:
        student_id = str(event.get("student_id") or "").strip()
        student_name = str(event.get("student_name") or "").strip() or "Unidentified student"
        seat = str(event.get("seat_number") or "").strip()
        track = str(event.get("tracking_id") or "").strip()
        if student_id:
            base = f"{student_name} ({student_id})"
        else:
            base = student_name
        extras = []
        if seat:
            extras.append(f"Seat {seat}")
        if track:
            extras.append(f"Track {track}")
        association = str(event.get("association_status") or "").strip()
        if association:
            extras.append(association.replace("_", " "))
        return base + ("  ·  " + " · ".join(extras) if extras else "")

    # ------------------------------------------------------------------ actions
    def _set_export_status(self, text: str, level: str = "muted") -> None:
        if self.export_status is None:
            return
        colors = {
            "ok": COLORS["green"],
            "error": COLORS["red"],
            "warn": COLORS["amber"],
            "muted": COLORS["muted"],
        }
        self.export_status.configure(text=text, text_color=colors.get(level, COLORS["muted"]))

    def _reload_session(self) -> None:
        if self.session is None:
            return
        try:
            self.session = self.app.db.get_session(int(self.session["id"])) or self.session
            self.events = self.app.db.get_events(int(self.session["id"]))
        except Exception as exc:
            self._set_export_status(f"Could not reload session: {exc}", "error")
            return
        self._render_session(self.session, self.events)

    def _change_review_status(self, event_id: int, status: str) -> None:
        try:
            self.app.db.update_event_review_status(int(event_id), status)
        except Exception as exc:
            messagebox.showerror("Could not update review status", str(exc), parent=self)
            return
        self._reload_session()
        self._set_export_status(
            f"Event review status changed to '{status}'. Export again to update the Excel report.", "ok"
        )

    def _confirm_student(self, event_id: int, label: str) -> None:
        record = self._roster_options.get(label)
        if record is None:
            return
        try:
            self.app.db.update_event_identity(
                int(event_id),
                str(record.get("student_id") or ""),
                str(record.get("name") or ""),
                str(record.get("seat_id") or ""),
                confirmed_by_teacher=True,
            )
        except Exception as exc:
            messagebox.showerror("Could not confirm student", str(exc), parent=self)
            return
        self._reload_session()
        self._set_export_status(
            f"Teacher confirmed this event belongs to {record.get('name')} ({record.get('student_id')}).", "ok"
        )

    def _play_recording(self, stored_path: str) -> None:
        path = resolve_recording_path(stored_path)
        if path is None or not path.exists():
            messagebox.showwarning(
                "Recording not found",
                f"The clip file is missing or was removed by the retention policy.\n\n{stored_path}",
                parent=self,
            )
            return
        if not open_local_path(path):
            messagebox.showwarning(
                "Could not open recording",
                f"The clip could not be opened automatically.\n\nPath: {path}",
                parent=self,
            )

    def _export_clicked(self) -> None:
        if self.session is None:
            return
        if self.export_button is not None:
            self.export_button.configure(state="disabled", text="Exporting...")
            self.update_idletasks()
        try:
            path = export_exam_report(int(self.session["id"]), self.app.db)
        except PermissionError:
            if self.export_button is not None:
                self.export_button.configure(state="normal", text="Export to Excel")
            self._set_export_status("Export failed: the file appears to be open in Excel. Close it and try again.", "error")
            messagebox.showerror(
                "Could not export report",
                "The Excel file could not be written. If a report with this name is open in Excel, close it and try again.",
                parent=self,
            )
            return
        except Exception as exc:
            if self.export_button is not None:
                self.export_button.configure(state="normal", text="Export to Excel")
            self._set_export_status(f"Export failed: {exc}", "error")
            messagebox.showerror("Could not export report", f"The Excel report could not be created.\n\n{exc}", parent=self)
            return

        self._export_path = path
        if self.export_button is not None:
            self.export_button.configure(state="normal", text="Export to Excel")
        try:
            shown_path = path.relative_to(config.BASE_DIR)
        except ValueError:
            shown_path = path
        self._set_export_status(f"Report saved: {shown_path}", "ok")
        if messagebox.askyesno(
            "Report exported",
            f"The Excel report was saved to:\n\n{path}\n\nOpen the report now?",
            parent=self,
        ):
            if not open_local_path(path):
                messagebox.showwarning(
                    "Could not open report",
                    f"The report was saved, but it could not be opened automatically.\n\nPath: {path}",
                    parent=self,
                )

    def _open_reports_folder(self) -> None:
        try:
            config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Could not open folder", str(exc), parent=self)
            return
        if not open_local_path(config.REPORTS_DIR):
            messagebox.showwarning(
                "Could not open folder",
                f"The reports folder could not be opened automatically.\n\nPath: {config.REPORTS_DIR}",
                parent=self,
            )

    def _open_recordings_folder(self) -> None:
        try:
            config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Could not open folder", str(exc), parent=self)
            return
        if not open_local_path(config.RECORDINGS_DIR):
            messagebox.showwarning(
                "Could not open folder",
                f"The recordings folder could not be opened automatically.\n\nPath: {config.RECORDINGS_DIR}",
                parent=self,
            )

    # -------------------------------------------------------------------- hooks
    def on_show(self, session_id: Optional[int] = None, **_: object) -> None:
        sid = session_id if session_id is not None else self.app.current_session_id
        self._export_path = None
        self._roster_options = {}
        if sid is None:
            self.session = None
            self.events = []
            self.summary = None
            self._render_missing()
            return
        try:
            self.session = self.app.db.get_session(int(sid))
            self.events = self.app.db.get_events(int(sid)) if self.session else []
        except Exception as exc:
            self.session = None
            self.events = []
            self._render_missing()
            self._set_export_status(f"Could not load the session: {exc}", "error")
            return
        if self.session is None:
            self._render_missing()
            return
        for item in self.session.get("roster") or []:
            if isinstance(item, dict) and item.get("student_id"):
                label = f"{item.get('name', '')} ({item.get('student_id')})"
                self._roster_options[label] = item
        self._set_export_status("Choose Export to Excel to save this report in generated_reports.", "muted")
        self._render_session(self.session, self.events)
