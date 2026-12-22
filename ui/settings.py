"""Settings screen for classroom monitoring, identity matching, recording, attendance, and camera."""
from __future__ import annotations

import queue
import re
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk

from config import (
    COLORS,
    CAMERA_RESOLUTIONS,
    DEFAULT_CAMERA_RESOLUTION,
    AppSettings,
    posture_thresholds_for,
)
from monitoring.monitoring_controller import enumerate_cameras
from ui.theme import make_button, make_card, page_header, ui_font


class SettingsScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self._values: dict[str, float] = {}
        self._value_labels: dict[str, ctk.CTkLabel] = {}
        self._hint_labels: dict[str, ctk.CTkLabel] = {}
        self._sliders: dict[str, ctk.CTkSlider] = {}
        self._camera_index = 0
        self._camera_values: list[str] = []
        self._scanning = False
        self._scan_generation = 0
        self._scan_results: queue.Queue = queue.Queue()
        self._scan_polling = False
        self.face_enabled_var = None
        self.recording_enabled_var = None
        self.attendance_path_var = None
        self.resolution_var = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        page_header(
            self,
            "Settings",
            "Tune classroom detection, identity matching, recording, attendance source, and camera. Changes apply to your next examination.",
        )
        body = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["card_alt"],
            scrollbar_button_hover_color=COLORS["card_hover"],
        )
        body.pack(fill="both", expand=True, padx=20, pady=(0, 12))

        # ---- Detection and posture ------------------------------------------
        detection = self._make_section(body, "Classroom detection & posture",
            "Higher sensitivity catches smaller movements and can produce more review events. Start with the defaults.")
        definitions = [
            ("pose_confidence", "Person pose detection confidence", 0.10, 0.90, 0.01,
             "Minimum confidence for YOLO Pose to count a person. Higher = fewer weak detections."),
            ("phone", "Phone detection confidence threshold", 0.20, 0.90, 0.01,
             "Only visible phone detections at or above this confidence are used."),
            ("posture", "Posture sensitivity", 0.10, 1.00, 0.01,
             "Higher = smaller or shorter head, shoulder, lean, and hand changes count toward an event."),
            ("cooldown", "Event cooldown duration", 5, 120, 1,
             "Seconds to wait before the same event category can be logged again for the same student or seat."),
            ("head", "Legacy single-face head sensitivity", 0.10, 1.00, 0.01,
             "Used only by the older face/gaze detectors. Classroom monitoring uses posture sensitivity."),
            ("gaze", "Legacy single-face gaze sensitivity", 0.10, 1.00, 0.01,
             "Used only by the older gaze detector."),
        ]
        for key, title, low, high, step, description in definitions:
            self._build_slider(detection, key, title, low, high, step, description)

        # ---- Face recognition -----------------------------------------------
        face = self._make_section(body, "Face recognition (Attendify)",
            "Uses the existing Attendify InsightFace engine and enrolled embeddings read-only. Face templates never leave the Attendify database.")
        import tkinter as tk
        self.face_enabled_var = tk.BooleanVar(master=self, value=True)
        ctk.CTkCheckBox(
            face, text="Use face recognition to identify students", variable=self.face_enabled_var,
            onvalue=True, offvalue=False, font=ui_font(11, "bold"), text_color=COLORS["text"],
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            checkmark_color=COLORS["button_text_dark"], border_color=COLORS["muted"], border_width=2,
        ).pack(anchor="w", padx=4, pady=(4, 6))
        self._build_slider(face, "face_threshold", "Face match distance threshold", 0.20, 0.60, 0.01,
            "Cosine distance limit from the attendance recognizer (default 0.40). Lower = stricter, fewer wrong matches.")

        # ---- Recording ------------------------------------------------------
        recording = self._make_section(body, "Event clip recording",
            "The rolling buffer keeps recent frames in memory only. A short clip is saved locally when an event is flagged.")
        self.recording_enabled_var = tk.BooleanVar(master=self, value=True)
        ctk.CTkCheckBox(
            recording, text="Save a short clip for each flagged event", variable=self.recording_enabled_var,
            onvalue=True, offvalue=False, font=ui_font(11, "bold"), text_color=COLORS["text"],
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            checkmark_color=COLORS["button_text_dark"], border_color=COLORS["muted"], border_width=2,
        ).pack(anchor="w", padx=4, pady=(4, 6))
        self._build_slider(recording, "rec_pre", "Footage before the event (seconds)", 1, 10, 1,
            "Frames kept from the rolling buffer before the event starts.")
        self._build_slider(recording, "rec_post", "Footage after the event (seconds)", 1, 10, 1,
            "Frames captured after the event opens, then the clip is saved in the recordings folder.")
        self._build_slider(recording, "rec_retention", "Clip retention period (days)", 1, 365, 1,
            "Clips older than this are deleted from the recordings folder when the app starts or settings change.")

        # ---- Attendance source ----------------------------------------------
        attendance = self._make_section(body, "Attendify attendance source",
            "Read-only. Choose the Attendify SQLite database, or an Excel/CSV attendance sheet with name, roll number, and status columns.")
        row = ctk.CTkFrame(attendance, fg_color="transparent")
        row.pack(fill="x", padx=4, pady=(4, 4))
        self.attendance_path_var = tk.StringVar(master=self, value="")
        entry = ctk.CTkEntry(
            row, textvariable=self.attendance_path_var, height=36, corner_radius=8,
            fg_color=COLORS["card_alt"], border_color=COLORS["border"], border_width=1,
            text_color=COLORS["text"], placeholder_text_color=COLORS["dim"],
            placeholder_text="Leave empty to use the Attendify database (attendance.db)",
            font=ui_font(11),
        )
        entry.pack(side="left", fill="x", expand=True)
        make_button(row, "Browse", self._browse_attendance, kind="secondary", height=36, width=90, font=ui_font(11, "bold")).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(
            attendance,
            text="Accepted: attendance.db / .sqlite / .xlsx / .xls / .csv. The original file is never changed.",
            font=ui_font(9), text_color=COLORS["dim"], anchor="w",
        ).pack(anchor="w", padx=4, pady=(0, 6))

        # ---- Camera ---------------------------------------------------------
        camera = self._make_section(body, "Camera", "Select the classroom webcam and capture resolution. Use Camera & Class to preview and enter the class name.")
        camera_row = ctk.CTkFrame(camera, fg_color="transparent")
        camera_row.pack(fill="x", padx=4, pady=(4, 6))
        self.camera_menu = ctk.CTkOptionMenu(
            camera_row,
            values=[f"Camera {i}" for i in range(4)],
            width=140, height=36, corner_radius=9,
            fg_color=COLORS["card_alt"], button_color=COLORS["card_hover"],
            button_hover_color=COLORS["accent_soft"], text_color=COLORS["text"],
            dropdown_fg_color=COLORS["card_alt"], dropdown_hover_color=COLORS["card_hover"],
            dropdown_text_color=COLORS["text"], font=ui_font(12, "bold"),
            command=self._on_camera_selected,
        )
        self.camera_menu.pack(side="left")
        import tkinter as tk
        self.resolution_var = tk.StringVar(master=self, value=DEFAULT_CAMERA_RESOLUTION)
        self.resolution_menu = ctk.CTkOptionMenu(
            camera_row,
            values=list(CAMERA_RESOLUTIONS.keys()),
            variable=self.resolution_var,
            width=120, height=36, corner_radius=9,
            fg_color=COLORS["card_alt"], button_color=COLORS["card_hover"],
            button_hover_color=COLORS["accent_soft"], text_color=COLORS["text"],
            dropdown_fg_color=COLORS["card_alt"], dropdown_hover_color=COLORS["card_hover"],
            dropdown_text_color=COLORS["text"], font=ui_font(12, "bold"),
        )
        self.resolution_menu.pack(side="left", padx=(8, 0))
        self.scan_button = make_button(
            camera_row, "Check cameras", self._refresh_cameras, kind="secondary", height=36, width=130, font=ui_font(11, "bold")
        )
        self.scan_button.pack(side="left", padx=(8, 0))
        self.camera_status_label = ctk.CTkLabel(
            camera, text="Press 'Check cameras' to scan for connected webcams.",
            font=ui_font(10), text_color=COLORS["dim"], anchor="w", justify="left", wraplength=760,
        )
        self.camera_status_label.pack(anchor="w", padx=4, pady=(2, 6))

        actions = ctk.CTkFrame(body, fg_color="transparent")
        actions.pack(fill="x", padx=6, pady=(8, 12))
        make_button(actions, "Save Settings", self._save, height=42, width=170).pack(side="left")
        make_button(actions, "Restore Defaults", self._restore_defaults, kind="secondary", height=42, width=170).pack(side="left", padx=(10, 0))
        self.status_label = ctk.CTkLabel(
            actions, text="Changes apply to your next examination.", font=ui_font(11, "bold"),
            text_color=COLORS["muted"], anchor="w", justify="left", wraplength=560,
        )
        self.status_label.pack(side="left", padx=(16, 0), fill="x", expand=True)

    def _make_section(self, parent, title: str, subtitle: str):
        card = make_card(parent)
        card.pack(fill="x", padx=6, pady=5)
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=22, pady=14)
        ctk.CTkLabel(inner, text=title, font=ui_font(15, "bold"), text_color=COLORS["text"], anchor="w").pack(anchor="w")
        ctk.CTkLabel(
            inner, text=subtitle, font=ui_font(10), text_color=COLORS["muted"],
            justify="left", anchor="w", wraplength=740,
        ).pack(anchor="w", pady=(2, 8))
        return inner

    def _build_slider(self, parent, key: str, title: str, low: float, high: float, step: float, description: str) -> None:
        block = ctk.CTkFrame(parent, fg_color="transparent")
        block.pack(fill="x", pady=(4, 3))
        top = ctk.CTkFrame(block, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=title, font=ui_font(12, "bold"), text_color=COLORS["text"], anchor="w").pack(side="left")
        value_label = ctk.CTkLabel(top, text="", font=ui_font(12, "bold"), text_color=COLORS["accent"], anchor="e")
        value_label.pack(side="right")
        ctk.CTkLabel(
            block, text=description, font=ui_font(9), text_color=COLORS["muted"],
            anchor="w", justify="left", wraplength=740,
        ).pack(anchor="w", pady=(1, 0))
        hint = ctk.CTkLabel(block, text="", font=ui_font(9), text_color=COLORS["dim"], anchor="w", justify="left")
        hint.pack(anchor="w", pady=(2, 0))
        slider = ctk.CTkSlider(
            block, from_=low, to=high, number_of_steps=int(round((high - low) / step)), height=16,
            fg_color=COLORS["card_alt"], progress_color=COLORS["accent"],
            button_color=COLORS["accent"], button_hover_color=COLORS["accent_hover"],
            command=lambda value, k=key: self._on_slider(k, value),
        )
        slider.pack(fill="x", pady=(4, 0))
        self._sliders[key] = slider
        self._value_labels[key] = value_label
        self._hint_labels[key] = hint
        self._values[key] = float(low)

    # ----------------------------------------------------------------- controls
    def _on_slider(self, key: str, value: float) -> None:
        self._values[key] = float(value)
        self._refresh_value_text(key)

    def _refresh_value_text(self, key: str) -> None:
        value = self._values.get(key, 0.0)
        if key == "phone":
            self._value_labels[key].configure(text=f"{value:.2f}  ({value:.0%})")
        elif key == "cooldown":
            self._value_labels[key].configure(text=f"{value:.0f} seconds")
        elif key == "posture":
            cfg = posture_thresholds_for(value)
            self._value_labels[key].configure(text=f"{value:.2f}")
            self._hint_labels[key].configure(
                text=f"Now: sustained alert after {cfg.sustained_seconds:.1f} s · {cfg.repeat_count} repeats in "
                f"{cfg.repeat_window_seconds:.0f} s · hand watch after {cfg.hand_raise_episodes} raises or "
                f"{cfg.hand_sustained_seconds:.1f} s · seat absence {cfg.seat_absence_seconds:.1f} s"
            )
        elif key == "face_threshold":
            self._value_labels[key].configure(text=f"{value:.2f}")
            self._hint_labels[key].configure(text="Attendance default is 0.40. Lower = stricter, higher = more matches.")
        elif key in ("rec_pre", "rec_post"):
            self._value_labels[key].configure(text=f"{value:.0f} s")
        elif key == "rec_retention":
            self._value_labels[key].configure(text=f"{value:.0f} days")
        elif key == "pose_confidence":
            self._value_labels[key].configure(text=f"{value:.2f}")
        else:
            self._value_labels[key].configure(text=f"{value:.2f}")

    def _load_from_settings(self) -> None:
        settings = self.app.settings.clamped()
        self._values = {
            "phone": settings.phone_confidence_threshold,
            "pose_confidence": settings.pose_confidence,
            "posture": settings.posture_sensitivity,
            "cooldown": settings.event_cooldown_seconds,
            "head": settings.head_sensitivity,
            "gaze": settings.gaze_sensitivity,
            "face_threshold": settings.face_match_threshold,
            "rec_pre": settings.recording_pre_seconds,
            "rec_post": settings.recording_post_seconds,
            "rec_retention": float(settings.recording_retention_days),
        }
        for key, value in self._values.items():
            self._sliders[key].set(value)
            self._refresh_value_text(key)
        if self.face_enabled_var is not None:
            self.face_enabled_var.set(bool(settings.face_recognition_enabled))
        if self.recording_enabled_var is not None:
            self.recording_enabled_var.set(bool(settings.recording_enabled))
        if self.attendance_path_var is not None:
            self.attendance_path_var.set(settings.attendance_source_path)
        if self.resolution_var is not None:
            self.resolution_var.set(settings.camera_resolution)
        self._camera_index = int(settings.camera_index)
        self._set_camera_values([0, 1, 2, 3, self._camera_index])
        self.camera_menu.set(f"Camera {self._camera_index}")

    def _set_camera_values(self, indexes: list[int]) -> None:
        unique = sorted(set(int(i) for i in indexes if int(i) >= 0))
        self._camera_values = [f"Camera {i}" for i in unique]
        self.camera_menu.configure(values=self._camera_values)

    def _on_camera_selected(self, choice: str) -> None:
        match = re.search(r"(\d+)", str(choice))
        if match:
            self._camera_index = int(match.group(1))

    def _browse_attendance(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Choose attendance file (read-only)",
            filetypes=[
                ("Attendance files", "*.db *.sqlite *.sqlite3 *.xlsx *.xls *.xlsm *.csv"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.attendance_path_var.set(path)

    # ------------------------------------------------------------- camera scan
    def _refresh_cameras(self) -> None:
        if self._scanning:
            return
        self._scanning = True
        self._scan_generation += 1
        generation = self._scan_generation
        self.scan_button.configure(state="disabled", text="Checking...")
        self.camera_status_label.configure(
            text="Checking camera indexes 0 to 3. This can take a few seconds...", text_color=COLORS["muted"]
        )

        def worker() -> None:
            try:
                found = enumerate_cameras()
            except Exception:
                found = []
            self._scan_results.put((generation, found))

        threading.Thread(target=worker, name="camera-enumeration", daemon=True).start()
        self._ensure_scan_poll()

    def _ensure_scan_poll(self) -> None:
        if self._scan_polling:
            return
        self._scan_polling = True
        self.after(60, self._poll_camera_scan)

    def _poll_camera_scan(self) -> None:
        """Read scan results on the Tk main thread and apply the newest one."""
        try:
            if not self.winfo_exists():
                self._scan_polling = False
                return
        except Exception:
            self._scan_polling = False
            return
        while True:
            try:
                generation, found = self._scan_results.get_nowait()
            except queue.Empty:
                break
            self._finish_camera_scan(generation, found)
        if self._scanning:
            self.after(60, self._poll_camera_scan)
        else:
            self._scan_polling = False

    def _finish_camera_scan(self, generation: int, found: list[int]) -> None:
        if generation != self._scan_generation:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        self._scanning = False
        self.scan_button.configure(state="normal", text="Check cameras")
        if found:
            current_missing = self._camera_index not in found
            values = list(found)
            if current_missing:
                values.append(self._camera_index)
                self._camera_index = found[0]
            self._set_camera_values(values)
            self.camera_menu.set(f"Camera {self._camera_index}")
            names = ", ".join(f"Camera {i}" for i in found)
            message = f"Working camera(s) found: {names}. Selected: Camera {self._camera_index}."
            if current_missing:
                message += " The previous selection was not detected."
            self.camera_status_label.configure(text=message, text_color=COLORS["green"])
        else:
            self.camera_status_label.configure(
                text="No working camera was found. Check the connection, close other apps that use the webcam, then try again.",
                text_color=COLORS["amber"],
            )

    # -------------------------------------------------------------- persistence
    def _save(self) -> None:
        path_text = self.attendance_path_var.get().strip() if self.attendance_path_var is not None else ""
        if path_text:
            from pathlib import Path

            if not Path(path_text).is_file():
                self.status_label.configure(
                    text="Attendance file not found. Fix the path or clear it to use the Attendify database.",
                    text_color=COLORS["red"],
                )
                return
        new_settings = AppSettings(
            phone_confidence_threshold=self._values["phone"],
            head_sensitivity=self._values["head"],
            gaze_sensitivity=self._values["gaze"],
            event_cooldown_seconds=self._values["cooldown"],
            camera_index=self._camera_index,
            pose_confidence=self._values["pose_confidence"],
            posture_sensitivity=self._values["posture"],
            face_recognition_enabled=bool(self.face_enabled_var.get()) if self.face_enabled_var is not None else True,
            face_match_threshold=self._values["face_threshold"],
            camera_resolution=str(self.resolution_var.get()) if self.resolution_var is not None else DEFAULT_CAMERA_RESOLUTION,
            recording_enabled=bool(self.recording_enabled_var.get()) if self.recording_enabled_var is not None else True,
            recording_pre_seconds=self._values["rec_pre"],
            recording_post_seconds=self._values["rec_post"],
            recording_retention_days=int(round(self._values["rec_retention"])),
            attendance_source_path=path_text,
        )
        try:
            self.app.apply_settings(new_settings)
        except Exception as exc:
            messagebox.showerror("Could not save settings", f"The settings file could not be written.\n\n{exc}", parent=self)
            return
        self._load_from_settings()
        self.status_label.configure(
            text="Settings saved. They will apply to your next examination.", text_color=COLORS["green"]
        )

    def _restore_defaults(self) -> None:
        try:
            self.app.apply_settings(AppSettings())
        except Exception as exc:
            messagebox.showerror("Could not restore defaults", f"The settings file could not be written.\n\n{exc}", parent=self)
            return
        self._load_from_settings()
        self.camera_status_label.configure(
            text="Press 'Check cameras' to scan for connected webcams.", text_color=COLORS["dim"]
        )
        self.status_label.configure(
            text="Default settings restored and saved. They will apply to your next examination.",
            text_color=COLORS["green"],
        )

    # ------------------------------------------------------------------- hooks
    def on_show(self, **_: object) -> None:
        self._scan_generation += 1
        self._scanning = False
        self.scan_button.configure(state="normal", text="Check cameras")
        self._load_from_settings()
        self.camera_status_label.configure(
            text="Press 'Check cameras' to scan for connected webcams.", text_color=COLORS["dim"]
        )
        self.status_label.configure(
            text="Changes apply to your next examination.", text_color=COLORS["muted"]
        )

    def on_hide(self) -> None:
        self._scan_generation += 1
        self._scanning = False
