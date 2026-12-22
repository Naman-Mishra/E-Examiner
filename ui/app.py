"""Main application window, sidebar navigation, and screen routing."""
from __future__ import annotations

import logging
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk

import config
from config import COLORS, AppSettings, load_settings, save_settings
from database.database import Database
from monitoring.monitoring_controller import MonitoringController
from monitoring.video_recorder import cleanup_expired_recordings
from ui.theme import load_logo, ui_font

logger = logging.getLogger(__name__)


class ExamMonitorApp(ctk.CTk):
    """Top-level desktop window. Screens are created lazily and reused."""

    SIDEBAR_WIDTH = 218

    def __init__(
        self,
        db: Database | None = None,
        settings: AppSettings | None = None,
        settings_path: Path | str | None = None,
    ) -> None:
        config.ensure_directories()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()

        self.db = db or Database()
        self.settings_path = Path(settings_path) if settings_path is not None else config.SETTINGS_PATH
        self.settings = (settings if settings is not None else load_settings(self.settings_path)).clamped()
        self.controller: MonitoringController | None = None
        self.current_session_id: int | None = None
        self.current_screen_name: str = ""
        self._screens: dict[str, ctk.CTkFrame] = {}
        self._nav_buttons: dict[str, ctk.CTkButton] = {}
        self._logo_image = None

        try:
            cleanup_expired_recordings(
                config.RECORDINGS_DIR, self.settings.recording_retention_days
            )
        except Exception:
            logger.exception("Could not clean expired recordings")

        self.title(f"{config.APP_NAME} | {config.APP_TAGLINE}")
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        win_w = min(1440, max(1200, screen_w - 60))
        win_h = min(900, max(680, screen_h - 100))
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2 - 36)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(min(1190, win_w), min(680, win_h))
        self.configure(fg_color=COLORS["bg"])

        try:
            icon = tk.PhotoImage(file=str(config.LOGO_PATH))
            self.iconphoto(True, icon)
            self._icon_ref = icon
        except Exception:
            pass

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()

        self.content = ctk.CTkFrame(self, fg_color=COLORS["bg"], corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.navigate("dashboard", force=True)

    # ------------------------------------------------------------------ sidebar
    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(
            self, width=self.SIDEBAR_WIDTH, corner_radius=0, fg_color=COLORS["sidebar"]
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(1, weight=1)
        sidebar.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=16, pady=(20, 10))
        brand.grid_columnconfigure(1, weight=1)
        self._logo_image = load_logo(46, 46)
        if self._logo_image is not None:
            logo_label = ctk.CTkLabel(brand, text="", image=self._logo_image, width=46, height=46)
        else:
            logo_label = ctk.CTkLabel(
                brand,
                text="eX",
                width=46,
                height=46,
                corner_radius=12,
                fg_color=COLORS["accent_soft"],
                text_color=COLORS["accent"],
                font=ui_font(13, "bold"),
            )
        logo_label.grid(row=0, column=0, rowspan=2, sticky="w")
        ctk.CTkLabel(
            brand,
            text=config.APP_NAME,
            font=ui_font(19, "bold"),
            text_color=COLORS["text"],
            anchor="w",
        ).grid(row=0, column=1, sticky="sw", padx=(10, 0))
        ctk.CTkLabel(
            brand,
            text="EXAMINATION SUITE",
            font=ui_font(9, "bold"),
            text_color=COLORS["accent"],
            anchor="w",
        ).grid(row=1, column=1, sticky="nw", padx=(10, 0))

        nav = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav.grid(row=1, column=0, sticky="new", padx=12, pady=(14, 0))
        ctk.CTkLabel(
            nav, text="WORKSPACE", font=ui_font(10, "bold"), text_color=COLORS["dim"], anchor="w"
        ).pack(fill="x", padx=10, pady=(0, 8))

        entries = [
            ("dashboard", "Dashboard"),
            ("registration", "Examination Setup"),
            ("calibration", "Camera & Class"),
            ("reports", "Examination History"),
            ("settings", "Settings"),
        ]
        for route, label in entries:
            btn = ctk.CTkButton(
                nav,
                text=label,
                height=40,
                corner_radius=10,
                anchor="w",
                font=ui_font(12, "bold"),
                fg_color="transparent",
                hover_color=COLORS["card_hover"],
                text_color=COLORS["muted"],
                command=lambda r=route: self._handle_nav(r),
            )
            btn.pack(fill="x", pady=3)
            self._nav_buttons[route] = btn

        footer = ctk.CTkFrame(sidebar, fg_color=COLORS["card"], corner_radius=12)
        footer.grid(row=2, column=0, sticky="ew", padx=14, pady=(10, 16))
        ctk.CTkLabel(
            footer,
            text="LOCAL PROCESSING",
            font=ui_font(10, "bold"),
            text_color=COLORS["accent"],
            anchor="w",
        ).pack(fill="x", padx=12, pady=(10, 2))
        ctk.CTkLabel(
            footer,
            text="Video stays on this computer.\nClips save only for flagged\nevents. Events need teacher\nreview, never an automatic verdict.",
            font=ui_font(10),
            text_color=COLORS["muted"],
            justify="left",
            anchor="w",
            wraplength=170,
        ).pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(
            footer,
            text=f"Version {config.APP_VERSION}",
            font=ui_font(10),
            text_color=COLORS["dim"],
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))

    # ---------------------------------------------------------------- navigation
    def _handle_nav(self, route: str) -> None:
        if route == self.current_screen_name:
            return
        if self.controller is not None and self.controller.is_active() and route != "live":
            messagebox.showinfo(
                "Examination in progress",
                "End the examination from the Live Monitoring screen before leaving it.",
                parent=self,
            )
            return
        self.navigate(route)

    def navigate(self, name: str, force: bool = False, **kwargs) -> None:
        """Show a screen and call its ``on_show`` hook."""
        if (
            not force
            and self.controller is not None
            and self.controller.is_active()
            and name != "live"
        ):
            messagebox.showinfo(
                "Examination in progress",
                "End the examination from the Live Monitoring screen before leaving it.",
                parent=self,
            )
            return

        previous = self._screens.get(self.current_screen_name)
        if previous is not None and hasattr(previous, "on_hide"):
            try:
                previous.on_hide()
            except Exception:
                logger.exception("Error in on_hide for %s", self.current_screen_name)

        self.current_screen_name = name
        screen = self._screens.get(name)
        if screen is None:
            screen = self._create_screen(name)
            if screen is None:
                return
            self._screens[name] = screen
        for key, widget in self._screens.items():
            if key != name:
                widget.grid_remove()
        screen.grid(row=0, column=0, sticky="nsew")
        screen.tkraise()
        self._update_nav(name)
        if hasattr(screen, "on_show"):
            try:
                screen.on_show(**kwargs)
            except Exception:
                logger.exception("Error in on_show for %s", name)

    def _create_screen(self, name: str) -> ctk.CTkFrame | None:
        from ui.calibration import CalibrationScreen
        from ui.dashboard import DashboardScreen
        from ui.examination_summary import ExaminationSummaryScreen
        from ui.live_monitoring import LiveMonitoringScreen
        from ui.registration import RegistrationScreen
        from ui.reports import PreviousReportsScreen
        from ui.settings import SettingsScreen

        factories = {
            "dashboard": DashboardScreen,
            "registration": RegistrationScreen,
            "calibration": CalibrationScreen,
            "live": LiveMonitoringScreen,
            "summary": ExaminationSummaryScreen,
            "reports": PreviousReportsScreen,
            "settings": SettingsScreen,
        }
        factory = factories.get(name)
        if factory is None:
            return None
        return factory(self.content, self)

    def _update_nav(self, current: str) -> None:
        active = "reports" if current == "summary" else current
        for route, button in self._nav_buttons.items():
            if route == active:
                button.configure(fg_color=COLORS["accent_soft"], text_color=COLORS["accent"])
            else:
                button.configure(fg_color="transparent", text_color=COLORS["muted"])

    # ------------------------------------------------------------ exam lifecycle
    def start_monitoring(self, session_id: int) -> None:
        """Create the controller, show the live screen, and start the worker thread."""
        if self.controller is not None and self.controller.is_active():
            messagebox.showwarning(
                "Monitoring already active", "End the current examination first.", parent=self
            )
            return
        self.current_session_id = int(session_id)
        try:
            calibration = self._screens.get("calibration")
            if calibration is not None:
                calibration.stop_preview(join=True)
        except Exception:
            logger.exception("Could not stop the camera preview")
        try:
            dashboard = self._screens.get("dashboard")
            if dashboard is not None:
                dashboard.wait_for_probe()
        except Exception:
            logger.exception("Could not wait for the dashboard camera probe")
        try:
            controller = MonitoringController(
                self.db, session_id, AppSettings(**self.settings.to_dict())
            )
        except Exception as exc:
            logger.exception("Could not create monitoring controller")
            try:
                self.db.end_session(session_id, status="cancelled")
            except Exception:
                pass
            messagebox.showerror("Could not start monitoring", str(exc), parent=self)
            return
        self.controller = controller
        self.navigate("live", session_id=session_id, controller=controller)
        controller.start()

    def complete_exam(self) -> None:
        """Stop monitoring, release the camera, and show the summary screen."""
        controller = self.controller
        session_id = controller.session_id if controller is not None else self.current_session_id
        if controller is not None:
            stopped = controller.stop()
            if not stopped:
                logger.warning("Monitoring worker did not stop within the timeout")
        self.controller = None
        if session_id is None:
            self.navigate("dashboard", force=True)
            return
        self.current_session_id = int(session_id)
        self.navigate("summary", session_id=int(session_id), force=True)

    def apply_settings(self, new_settings: AppSettings) -> AppSettings:
        """Validate and persist settings. They take effect at the next examination."""
        self.settings = save_settings(new_settings.clamped(), self.settings_path)
        try:
            cleanup_expired_recordings(
                config.RECORDINGS_DIR, self.settings.recording_retention_days
            )
        except Exception:
            logger.exception("Could not clean expired recordings after settings change")
        return self.settings

    def _on_close(self) -> None:
        try:
            calibration = self._screens.get("calibration")
            if calibration is not None:
                calibration.stop_preview(join=True)
        except Exception:
            logger.exception("Could not stop the camera preview while closing")
        controller = self.controller
        if controller is not None and controller.is_active():
            if not messagebox.askyesno(
                f"Exit {config.APP_NAME}",
                "An examination is still in progress.\n\nEnd the examination and close the application?",
                parent=self,
            ):
                return
            controller.stop()
            self.controller = None
        elif controller is not None:
            controller.stop(timeout=1.0)
            self.controller = None
        for screen_name in ("dashboard", "settings", "calibration", "live"):
            screen = self._screens.get(screen_name)
            if screen is not None and hasattr(screen, "on_hide"):
                try:
                    screen.on_hide()
                except Exception:
                    pass
        self.destroy()
