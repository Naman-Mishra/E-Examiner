"""Examination History screen: browse local sessions, open summaries, play recordings, export reports."""
from __future__ import annotations

from tkinter import messagebox
from typing import Any

import customtkinter as ctk

import config
from config import COLORS
from reports.excel_exporter import export_exam_report, parse_timestamp, status_label
from ui.theme import (
    make_button,
    make_card,
    open_local_path,
    page_header,
    ui_font,
)

COLUMN_WEIGHTS = (15, 20, 20, 8, 15, 22)
COLUMN_MINSIZES = (120, 145, 150, 70, 125, 170)


def _short_status(status: str) -> str:
    return {
        "initializing": "Not started",
        "active": "In progress",
        "completed": "Completed",
        "time_expired": "Time expired",
        "camera_error": "Camera error",
        "cancelled": "Cancelled",
        "error": "Stopped by error",
    }.get(status, status_label(status))


def _status_level(status: str) -> str:
    if status in ("completed", "time_expired"):
        return "ok"
    if status in ("camera_error", "error"):
        return "alert"
    if status in ("active", "initializing", "cancelled"):
        return "warn"
    return "neutral"


class PreviousReportsScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self._count_label: ctk.CTkLabel | None = None
        self._status_label: ctk.CTkLabel | None = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        header = page_header(
            self,
            "Examination History",
            "View saved classroom sessions, review flagged events, change review status, open recordings, and export reports.",
        )
        make_button(
            header, "Open Recordings Folder", self._open_recordings_folder, kind="outline", height=36, width=185, font=ui_font(11, "bold")
        ).pack(side="right", anchor="n", padx=(8, 0))
        make_button(
            header, "Open Reports Folder", self._open_reports_folder, kind="outline", height=36, width=165, font=ui_font(11, "bold")
        ).pack(side="right", anchor="n", padx=(8, 0))
        make_button(
            header, "Refresh", self._refresh, kind="secondary", height=36, width=92, font=ui_font(11, "bold")
        ).pack(side="right", anchor="n")

        self._count_label = ctk.CTkLabel(
            self, text="", font=ui_font(10), text_color=COLORS["muted"], anchor="w"
        )
        self._count_label.pack(fill="x", padx=28, pady=(0, 5))

        table_card = make_card(self)
        table_card.pack(fill="both", expand=True, padx=26, pady=(0, 8))
        table_card.grid_columnconfigure(0, weight=1)
        table_card.grid_rowconfigure(1, weight=1)

        header_row = ctk.CTkFrame(table_card, fg_color=COLORS["card_alt"], corner_radius=8)
        header_row.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        self._configure_columns(header_row)
        headers = ("DATE & TIME", "STUDENT / CLASS", "EXAMINATION", "EVENTS", "STATUS", "ACTIONS")
        for index, text in enumerate(headers):
            ctk.CTkLabel(
                header_row,
                text=text,
                font=ui_font(9, "bold"),
                text_color=COLORS["muted"],
                anchor="w",
            ).grid(row=0, column=index, sticky="w", padx=10, pady=8)

        self.rows_scroll = ctk.CTkScrollableFrame(
            table_card,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"],
            scrollbar_button_hover_color=COLORS["card_hover"],
        )
        self.rows_scroll.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 8))
        self.rows_scroll.grid_columnconfigure(0, weight=1)

        self._status_label = ctk.CTkLabel(
            self, text="", font=ui_font(10), text_color=COLORS["muted"], anchor="w", justify="left", wraplength=900
        )
        self._status_label.pack(fill="x", padx=28, pady=(0, 12))

    def _configure_columns(self, frame) -> None:
        for index, (weight, minsize) in enumerate(zip(COLUMN_WEIGHTS, COLUMN_MINSIZES)):
            frame.grid_columnconfigure(index, weight=weight, minsize=minsize)

    # ------------------------------------------------------------------ content
    def _refresh(self) -> None:
        try:
            sessions = self.app.db.list_sessions(limit=300)
        except Exception as exc:
            if self._status_label is not None:
                self._status_label.configure(text=f"Could not read saved sessions: {exc}", text_color=COLORS["red"])
            return

        if self._count_label is not None:
            self._count_label.configure(
                text=f"{len(sessions)} saved session{'s' if len(sessions) != 1 else ''}  ·  local SQLite database  ·  reports in generated_reports  ·  clips in recordings"
            )

        for child in self.rows_scroll.winfo_children():
            child.destroy()
        if not sessions:
            ctk.CTkLabel(
                self.rows_scroll,
                text="No examination sessions yet.\n\nStart an examination from the Dashboard. Finished sessions, events, and clips appear here.",
                font=ui_font(12),
                text_color=COLORS["muted"],
                justify="center",
            ).pack(pady=50)
            return

        for session in sessions:
            self._build_row(session)

    def _build_row(self, session: dict[str, Any]) -> None:
        row = ctk.CTkFrame(self.rows_scroll, fg_color=COLORS["card_alt"], corner_radius=9)
        row.pack(fill="x", padx=2, pady=3)
        self._configure_columns(row)

        parsed = parse_timestamp(session.get("started_at") or session.get("created_at"))
        if parsed is not None:
            date_text = parsed.strftime("%d %b %Y")
            time_text = parsed.strftime("%H:%M:%S")
        else:
            date_text, time_text = "Not available", ""
        self._cell(row, 0, [(date_text, 11, "bold", COLORS["text"]), (time_text, 9, "normal", COLORS["dim"])])

        roster = session.get("roster") or []
        if session.get("classroom"):
            student_lines = [
                (str(session.get("student_name", "Classroom session")), 11, "bold", COLORS["text"]),
                (f"ID: {session.get('student_id', '—')} · {len(roster)} student(s)", 9, "normal", COLORS["muted"]),
            ]
        else:
            student_lines = [
                (str(session.get("student_name", "—")), 11, "bold", COLORS["text"]),
                (f"ID: {session.get('student_id', '—')}", 9, "normal", COLORS["muted"]),
            ]
        self._cell(row, 1, student_lines)

        exam_text = str(session.get("exam_name", "—"))
        self._cell(
            row,
            2,
            [
                (exam_text, 11, "bold", COLORS["text"]),
                (f"{int(session.get('planned_duration_minutes') or 0)} min planned", 9, "normal", COLORS["muted"]),
            ],
        )

        count = int(session.get("event_count") or 0)
        self._cell(
            row,
            3,
            [
                (str(count), 15, "bold", COLORS["red"] if count else COLORS["green"]),
                ("flagged" if count else "none", 9, "normal", COLORS["muted"]),
            ],
        )

        status = str(session.get("status", ""))
        level = _status_level(status)
        fg = {
            "ok": COLORS["green"], "warn": COLORS["amber"],
            "alert": COLORS["red"], "neutral": COLORS["muted"],
        }[level]
        bg = {
            "ok": COLORS["green_soft"], "warn": COLORS["amber_soft"],
            "alert": COLORS["red_soft"], "neutral": COLORS["card_alt"],
        }[level]
        status_holder = ctk.CTkFrame(row, fg_color="transparent")
        status_holder.grid(row=0, column=4, sticky="w", padx=10, pady=10)
        ctk.CTkLabel(
            status_holder,
            text=_short_status(status),
            font=ui_font(9, "bold"),
            text_color=fg,
            fg_color=bg,
            corner_radius=8,
            padx=8,
            pady=4,
        ).pack(anchor="w")
        verification = int(session.get("verification_count") or 0)
        if verification:
            ctk.CTkLabel(
                status_holder,
                text=f"{verification} need verification",
                font=ui_font(8),
                text_color=COLORS["muted"],
            ).pack(anchor="w", pady=(3, 0))
        recordings = int(session.get("recording_count") or 0)
        if recordings:
            ctk.CTkLabel(
                status_holder,
                text=f"{recordings} clip(s) saved",
                font=ui_font(8),
                text_color=COLORS["accent"],
            ).pack(anchor="w", pady=(1, 0))

        actions = ctk.CTkFrame(row, fg_color="transparent")
        actions.grid(row=0, column=5, sticky="w", padx=10, pady=9)
        make_button(
            actions,
            "Summary",
            lambda sid=int(session["id"]): self.app.navigate("summary", session_id=sid),
            kind="secondary",
            height=30,
            width=80,
            font=ui_font(10, "bold"),
        ).pack(side="left")
        make_button(
            actions,
            "Export",
            lambda sid=int(session["id"]): self._export_session(sid),
            kind="outline",
            height=30,
            width=76,
            font=ui_font(10, "bold"),
        ).pack(side="left", padx=(6, 0))

    def _cell(self, row, column: int, lines: list[tuple[str, int, str, str]]) -> None:
        holder = ctk.CTkFrame(row, fg_color="transparent")
        holder.grid(row=0, column=column, sticky="nw", padx=10, pady=10)
        for text, size, weight, color in lines:
            ctk.CTkLabel(
                holder,
                text=text,
                font=ui_font(size, weight),
                text_color=color,
                anchor="w",
                justify="left",
                wraplength=170 if column == 2 else 155,
            ).pack(anchor="w")

    # ------------------------------------------------------------------ actions
    def _set_status(self, text: str, color: str) -> None:
        if self._status_label is not None:
            self._status_label.configure(text=text, text_color=color)

    def _export_session(self, session_id: int) -> None:
        session = self.app.db.get_session(session_id)
        if session is None:
            messagebox.showerror("Session not found", "This session no longer exists in the local database.", parent=self)
            return
        try:
            path = export_exam_report(session_id, self.app.db)
        except PermissionError:
            self._set_status("Export failed: a report file may be open in Excel. Close it and try again.", COLORS["red"])
            messagebox.showerror(
                "Could not export report",
                "The report could not be written. If an Excel file is open, close it and try again.",
                parent=self,
            )
            return
        except Exception as exc:
            self._set_status(f"Export failed: {exc}", COLORS["red"])
            messagebox.showerror("Could not export report", f"The Excel report could not be created.\n\n{exc}", parent=self)
            return
        try:
            shown = path.relative_to(config.BASE_DIR)
        except ValueError:
            shown = path
        self._set_status(f"Report saved: {shown}", COLORS["green"])
        if messagebox.askyesno(
            "Report exported",
            f"The Excel report for {session.get('exam_name', 'this session')} was saved to:\n\n{path}\n\nOpen the report now?",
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
    def on_show(self, **_: object) -> None:
        self._set_status("", COLORS["muted"])
        self._refresh()
