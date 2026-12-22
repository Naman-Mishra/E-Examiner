"""Examination Setup screen for eExaminer: enter examination details and assign seats.

Students are never registered again in this application. The roster, roll
numbers, and attendance status come read-only from Attendify. The teacher enters
the examination details (name, subject, date, duration, additional reading
time), assigns students to classroom seats, and confirms consent. The session
starts in the attendance phase.
"""
from __future__ import annotations

import re
import tkinter as tk
from datetime import date
from tkinter import messagebox
from typing import Optional

import customtkinter as ctk

from config import COLORS
from integration.attendance import AttendanceSnapshot, StudentRecord, load_attendance_snapshot
from monitoring.classroom_map import ClassroomMap, load_classroom_map
from ui.theme import make_button, make_card, page_header, ui_font


class RegistrationScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self.exam_var = tk.StringVar(master=self)
        self.subject_var = tk.StringVar(master=self)
        self.date_var = tk.StringVar(master=self, value=date.today().isoformat())
        self.duration_var = tk.StringVar(master=self, value="60")
        self.reading_var = tk.StringVar(master=self, value="15")
        self.consent_var = tk.BooleanVar(master=self, value=False)
        self._snapshot: Optional[AttendanceSnapshot] = None
        self._classroom: ClassroomMap = ClassroomMap()
        self._class_name: str = ""
        self._records: dict[str, StudentRecord] = {}
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        page_header(
            self,
            "Examination Setup",
            "Students come from Attendify. Enter the exam details and confirm consent. The session starts with attendance.",
        )
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=26, pady=(4, 16))
        body.grid_columnconfigure(0, weight=2, uniform="reg")
        body.grid_columnconfigure(1, weight=3, uniform="reg")
        body.grid_rowconfigure(0, weight=1)
        self._build_form(body)
        self._build_roster(body)

    def _build_form(self, body) -> None:
        form = make_card(body)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        form.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            form, text="Examination details", font=ui_font(16, "bold"), text_color=COLORS["text"], anchor="w"
        ).grid(row=0, column=0, sticky="w", padx=22, pady=(18, 2))
        ctk.CTkLabel(
            form,
            text="No student registration is needed here. Students are loaded from Attendify and appear in the roster on the right.",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=360,
        ).grid(row=1, column=0, sticky="w", padx=22, pady=(0, 8))

        fields = ctk.CTkFrame(form, fg_color="transparent")
        fields.grid(row=2, column=0, sticky="ew", padx=22)
        fields.grid_columnconfigure(0, weight=1)

        def add_field(label: str, variable: tk.StringVar, placeholder: str) -> ctk.CTkEntry:
            ctk.CTkLabel(
                fields, text=label, font=ui_font(11, "bold"), text_color=COLORS["text"], anchor="w"
            ).pack(anchor="w", pady=(2, 4))
            entry = ctk.CTkEntry(
                fields,
                textvariable=variable,
                placeholder_text=placeholder,
                height=38,
                corner_radius=9,
                fg_color=COLORS["card_alt"],
                border_color=COLORS["border"],
                border_width=1,
                text_color=COLORS["text"],
                placeholder_text_color=COLORS["dim"],
                font=ui_font(12),
            )
            entry.pack(fill="x", pady=(0, 8))
            return entry

        self.exam_entry = add_field("Examination name *", self.exam_var, "e.g. Mathematics Final")
        self.subject_entry = add_field("Subject *", self.subject_var, "e.g. Mathematics")
        self.date_entry = add_field("Examination date (YYYY-MM-DD) *", self.date_var, "YYYY-MM-DD")
        self.duration_entry = add_field("Examination duration (minutes) *", self.duration_var, "5 to 600")
        self.reading_entry = add_field(
            "Additional reading time (minutes)", self.reading_var, "0 to 180 (0 = no reading time)"
        )
        self.reading_entry.bind("<Return>", lambda _event: self._start_clicked()); self.duration_entry.bind("<Return>", lambda _event: self._start_clicked())

        self.attendance_label = ctk.CTkLabel(
            form,
            text="Loading attendance source...",
            font=ui_font(10, "bold"),
            text_color=COLORS["muted"],
            fg_color=COLORS["card_alt"],
            corner_radius=9,
            anchor="w",
            justify="left",
            wraplength=360,
            padx=10,
            pady=7,
        )
        self.attendance_label.grid(row=3, column=0, sticky="ew", padx=22, pady=(4, 6))

        consent_box = ctk.CTkFrame(form, fg_color="transparent")
        consent_box.grid(row=4, column=0, sticky="w", padx=22, pady=(2, 2))
        consent = ctk.CTkCheckBox(
            consent_box,
            text="Consent confirmed (required)",
            variable=self.consent_var,
            onvalue=True,
            offvalue=False,
            font=ui_font(12, "bold"),
            text_color=COLORS["text"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            checkmark_color=COLORS["button_text_dark"],
            border_color=COLORS["muted"],
            border_width=2,
            corner_radius=5,
            command=self._consent_changed,
        )
        consent.pack(anchor="w")
        ctk.CTkLabel(
            consent_box,
            text="Informed consent for classroom camera monitoring and event clip recording has been "
            "obtained from the students (or guardians), as approved by the school.",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=370,
        ).pack(anchor="w", padx=(28, 0), pady=(3, 0))

        self.error_label = ctk.CTkLabel(
            form,
            text="",
            font=ui_font(11, "bold"),
            text_color=COLORS["red"],
            anchor="w",
            justify="left",
            wraplength=370,
        )
        self.error_label.grid(row=5, column=0, sticky="w", padx=22, pady=(4, 2))

        privacy = ctk.CTkFrame(form, fg_color=COLORS["green_soft"], corner_radius=10)
        privacy.grid(row=6, column=0, sticky="ew", padx=22, pady=(4, 6))
        ctk.CTkLabel(
            privacy,
            text="PRIVACY: Face templates stay in the attendance database and are only used for matching. "
            "Short clips are saved locally only for flagged events and are removed after the retention period. "
            "Events are review indicators, never an automatic cheating verdict.",
            font=ui_font(10),
            text_color=COLORS["green"],
            justify="left",
            anchor="w",
            wraplength=350,
        ).pack(fill="x", padx=10, pady=8)

        buttons = ctk.CTkFrame(form, fg_color="transparent")
        buttons.grid(row=7, column=0, sticky="ew", padx=22, pady=(4, 16))
        self.start_button = make_button(
            buttons, "Start Attendance  →", self._start_clicked, height=42, width=200, font=ui_font(12, "bold")
        )
        self.start_button.pack(side="left")
        make_button(
            buttons, "Back to Dashboard", lambda: self.app.navigate("dashboard"), kind="secondary", height=42, width=150, font=ui_font(11, "bold")
        ).pack(side="left", padx=(8, 0))

    def _build_roster(self, body) -> None:
        card = make_card(body)
        card.grid(row=0, column=1, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(card, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text="Registered students", font=ui_font(16, "bold"), text_color=COLORS["text"], anchor="w"
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header,
            text="Loaded read-only from Attendify. The whole camera view is the classroom; no seat assignment is needed.",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=480,
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.class_label = ctk.CTkLabel(
            card,
            text="",
            font=ui_font(10, "bold"),
            text_color=COLORS["muted"],
            fg_color=COLORS["card_alt"],
            corner_radius=9,
            anchor="w",
            justify="left",
            wraplength=480,
            padx=10,
            pady=6,
        )
        self.class_label.grid(row=1, column=0, sticky="ew", padx=18, pady=(6, 4))
        card.grid_rowconfigure(2, weight=1)

        self.roster_scroll = ctk.CTkScrollableFrame(
            card,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"],
            scrollbar_button_hover_color=COLORS["card_hover"],
        )
        self.roster_scroll.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 10))
        self.roster_scroll.grid_columnconfigure(0, weight=1)

    # ----------------------------------------------------------------- helpers
    def _set_error(self, message: str) -> None:
        self.error_label.configure(text=message)

    def _consent_changed(self) -> None:
        if self.consent_var.get() and "Consent" in str(self.error_label.cget("text")):
            self._set_error("")

    def _load_data(self) -> None:
        self._snapshot = load_attendance_snapshot(self.app.settings.attendance_source_path)
        self._classroom = load_classroom_map()
        self._class_name = str(self._classroom.class_name or "").strip()
        snapshot = self._snapshot
        if snapshot.available:
            self.attendance_label.configure(
                text=(
                    f"Attendify loaded: {snapshot.summary_text()}\nSource: {snapshot.source_path}"
                ),
                text_color=COLORS["green"],
            )
        else:
            self.attendance_label.configure(
                text=(
                    f"{snapshot.error}\nOpen Settings to choose attendance.db, an Excel sheet, or a CSV file."
                ),
                text_color=COLORS["red"],
            )
        self.class_label.configure(
            text=(
                f"Class: {self._class_name}"
                if self._class_name else
                "Class: not set. Set the class name in Camera & Class."
            ),
            text_color=COLORS["green"] if self._class_name else COLORS["amber"],
        )
        self._rebuild_roster()

    def _rebuild_roster(self) -> None:
        for child in self.roster_scroll.winfo_children():
            child.destroy()
        self._records.clear()
        snapshot = self._snapshot
        if snapshot is None or not snapshot.available:
            ctk.CTkLabel(
                self.roster_scroll,
                text="No students loaded from the attendance source.\n\nCheck the attendance path in Settings.",
                font=ui_font(12),
                text_color=COLORS["muted"],
                justify="center",
            ).pack(pady=40)
            return
        for student in sorted(snapshot.students, key=lambda item: (item.student_id.lower(), item.name.lower())):
            self._records[student.student_id] = student
            row = ctk.CTkFrame(self.roster_scroll, fg_color=COLORS["card_alt"], corner_radius=9)
            row.pack(fill="x", padx=4, pady=3)
            row.grid_columnconfigure(0, weight=1)
            present = student.present
            ctk.CTkLabel(
                row,
                text=student.name,
                font=ui_font(12, "bold"),
                text_color=COLORS["text"],
                anchor="w",
            ).grid(row=0, column=0, sticky="w", padx=11, pady=(7, 0))
            ctk.CTkLabel(
                row,
                text=f"Roll / ID: {student.student_id}  ·  {student.attendance_status}",
                font=ui_font(10),
                text_color=COLORS["green"] if present else COLORS["amber"],
                anchor="w",
            ).grid(row=1, column=0, sticky="w", padx=11, pady=(0, 7))

    # ----------------------------------------------------------------- actions
    def _start_clicked(self) -> None:
        snapshot = self._snapshot
        if snapshot is None or not snapshot.available:
            self._set_error("Attendify students are not available. Check the attendance source in Settings.")
            return
        exam_name = self.exam_var.get().strip()
        subject = self.subject_var.get().strip()
        exam_date = self.date_var.get().strip()
        duration_text = self.duration_var.get().strip()
        reading_text = self.reading_var.get().strip() or "0"
        if not exam_name:
            self._set_error("Enter the examination name.")
            self.exam_entry.focus_set()
            return
        if len(exam_name) > 100:
            self._set_error("Examination name must be 100 characters or fewer.")
            return
        if not subject:
            self._set_error("Enter the subject.")
            self.subject_entry.focus_set()
            return
        if len(subject) > 80:
            self._set_error("Subject must be 80 characters or fewer.")
            return
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", exam_date):
            self._set_error("Examination date must use the format YYYY-MM-DD.")
            self.date_entry.focus_set()
            return
        try:
            date.fromisoformat(exam_date)
        except ValueError:
            self._set_error("Examination date is not a valid calendar date.")
            self.date_entry.focus_set()
            return
        if not re.fullmatch(r"\d{1,3}", duration_text):
            self._set_error("Examination duration must be a whole number of minutes (5 to 600).")
            self.duration_entry.focus_set()
            return
        minutes = int(duration_text)
        if minutes < 5 or minutes > 600:
            self._set_error("Examination duration must be between 5 and 600 minutes.")
            self.duration_entry.focus_set()
            return
        if not re.fullmatch(r"\d{1,3}", reading_text):
            self._set_error("Additional reading time must be a whole number of minutes (0 to 180).")
            self.reading_entry.focus_set()
            return
        reading_minutes = int(reading_text)
        if reading_minutes < 0 or reading_minutes > 180:
            self._set_error("Additional reading time must be between 0 and 180 minutes.")
            self.reading_entry.focus_set()
            return
        if not self.consent_var.get():
            self._set_error("Consent must be confirmed before monitoring can start.")
            return
        self._set_error("")

        roster = []
        for student in sorted(snapshot.students, key=lambda item: (item.student_id.lower(), item.name.lower())):
            roster.append(
                {
                    "student_id": student.student_id,
                    "name": student.name,
                    "attendance_status": student.attendance_status,
                    "seat_id": "",
                    "seat_label": "",
                }
            )
        seat_summary = ""
        attendance_summary = f"{snapshot.present_count} present of {snapshot.total_count} students ({snapshot.attendance_date})"
        source_text = f"{snapshot.kind.upper()}: {snapshot.source_path}"
        settings_dict = self.app.settings.to_dict()
        if self._class_name:
            settings_dict["class_name"] = self._class_name

        try:
            session_id = self.app.db.create_session(
                student_id="CLASSROOM",
                student_name=f"Classroom session ({len(roster)} students)",
                exam_name=exam_name,
                planned_duration_minutes=minutes,
                settings=settings_dict,
                status="initializing",
                seat_number=seat_summary,
                attendance_status=attendance_summary,
                attendance_source=source_text,
                roster=roster,
                classroom=True,
                subject=subject,
                reading_time_minutes=reading_minutes,
                exam_date=exam_date,
            )
            for record in snapshot.students:
                try:
                    self.app.db.upsert_student(record.student_id, record.name)
                except Exception:
                    pass
        except Exception as exc:
            messagebox.showerror("Could not start examination", f"The session could not be created.\n\n{exc}", parent=self)
            return

        self.app.start_monitoring(session_id)
        if self.app.current_screen_name == "live":
            self._reset_form()

    def _reset_form(self) -> None:
        self.exam_var.set("")
        self.subject_var.set("")
        self.date_var.set(date.today().isoformat())
        self.duration_var.set("60")
        self.reading_var.set("15")
        self.consent_var.set(False)
        self._set_error("")

    # ------------------------------------------------------------------- hooks
    def on_show(self, **_: object) -> None:
        self._set_error("")
        self._load_data()
        try:
            self.after(120, self.exam_entry.focus_set)
        except Exception:
            pass
