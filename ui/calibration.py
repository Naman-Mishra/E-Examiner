"""Camera and class screen.

The teacher selects the webcam and resolution, previews the classroom without
any dividing grid, enters the class room name, and checks how many people YOLO
Pose detects. Preview frames and detections are produced by a background worker
and passed to Tk through a thread-safe queue polled on the main thread. The
camera is always released when the preview stops.
"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Any, Optional

import customtkinter as ctk

import config
from config import COLORS, CAMERA_RESOLUTIONS, DEFAULT_CAMERA_RESOLUTION, AppSettings
from detection.pose_tracker import SKELETON_LINKS, PersonPose, YoloPoseTracker, PoseFrameResult
from monitoring.classroom_map import ClassroomMap, load_classroom_map, save_classroom_map
from monitoring.monitoring_controller import CameraError, _CAMERA_LOCK, open_camera
from ui.theme import fit_image, make_button, make_card, page_header, ui_font
from PIL import Image

PREVIEW_WIDTH = 600
PREVIEW_HEIGHT = 338
DETECT_INTERVAL_SECONDS = 0.7
_PREVIEW_COLORS = (
    (34, 211, 238), (52, 211, 153), (251, 191, 36), (167, 139, 250),
    (250, 165, 96), (255, 153, 102),
)


class CalibrationScreen(ctk.CTkFrame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, fg_color=COLORS["bg"], corner_radius=0)
        self.app = app
        self._map: ClassroomMap = ClassroomMap()
        self._preview_map: ClassroomMap = ClassroomMap()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._queue: queue.Queue = queue.Queue()
        self._poll_id: Optional[str] = None
        self._previewing = False
        self._preview_image = None
        self._people_count = 0
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        page_header(
            self,
            "Camera & Class",
            "Preview the classroom from the teacher's table webcam, choose resolution, and enter the class name.",
        )
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(2, 14))
        body.grid_columnconfigure(0, weight=3, uniform="cal")
        body.grid_columnconfigure(1, weight=2, uniform="cal")
        body.grid_rowconfigure(0, weight=1)
        self._build_preview(body)
        self._build_class_panel(body)

    def _build_preview(self, body) -> None:
        card = make_card(body)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(card, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 6))
        ctk.CTkLabel(
            header, text="Classroom camera preview", font=ui_font(15, "bold"), text_color=COLORS["text"], anchor="w"
        ).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text="The whole camera view is one classroom. No grid or seat boxes are drawn.",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        self.feed_holder = ctk.CTkFrame(
            card, fg_color="#050B14", width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT, corner_radius=0
        )
        self.feed_holder.grid(row=1, column=0, sticky="n", padx=18)
        self.feed_holder.grid_propagate(False)
        self.feed_holder.pack_propagate(False)
        self.feed_label = ctk.CTkLabel(
            self.feed_holder,
            text="Preview is stopped.\n\nChoose a camera and press Start Preview.",
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            fg_color="#050B14",
            font=ui_font(12),
            text_color=COLORS["muted"],
            justify="center",
            wraplength=420,
        )
        self.feed_label.place(x=0, y=0)

        controls = ctk.CTkFrame(card, fg_color="transparent")
        controls.grid(row=2, column=0, sticky="ew", padx=18, pady=(8, 4))
        ctk.CTkLabel(controls, text="Camera", font=ui_font(10, "bold"), text_color=COLORS["muted"]).pack(side="left")
        self.camera_menu = ctk.CTkOptionMenu(
            controls,
            values=[f"Camera {i}" for i in range(4)],
            width=120,
            height=32,
            corner_radius=8,
            fg_color=COLORS["card_alt"],
            button_color=COLORS["card_hover"],
            button_hover_color=COLORS["accent_soft"],
            text_color=COLORS["text"],
            dropdown_fg_color=COLORS["card_alt"],
            dropdown_hover_color=COLORS["card_hover"],
            dropdown_text_color=COLORS["text"],
            font=ui_font(11, "bold"),
        )
        self.camera_menu.set(f"Camera {self.app.settings.camera_index}")
        self.camera_menu.pack(side="left", padx=(8, 12))
        ctk.CTkLabel(controls, text="Resolution", font=ui_font(10, "bold"), text_color=COLORS["muted"]).pack(side="left")
        self.resolution_menu = ctk.CTkOptionMenu(
            controls,
            values=list(CAMERA_RESOLUTIONS.keys()),
            width=110,
            height=32,
            corner_radius=8,
            fg_color=COLORS["card_alt"],
            button_color=COLORS["card_hover"],
            button_hover_color=COLORS["accent_soft"],
            text_color=COLORS["text"],
            dropdown_fg_color=COLORS["card_alt"],
            dropdown_hover_color=COLORS["card_hover"],
            dropdown_text_color=COLORS["text"],
            font=ui_font(11, "bold"),
        )
        self.resolution_menu.set(self.app.settings.camera_resolution)
        self.resolution_menu.pack(side="left", padx=(8, 12))
        self.start_button = make_button(
            controls, "Start Preview", self._start_preview, height=32, width=110, font=ui_font(11, "bold")
        )
        self.start_button.pack(side="left")
        self.stop_button = make_button(
            controls, "Stop Preview", self._stop_preview_clicked, kind="secondary", height=32, width=110, font=ui_font(11, "bold")
        )
        self.stop_button.pack(side="left", padx=(8, 0))
        self.stop_button.configure(state="disabled")

        info = ctk.CTkFrame(card, fg_color="transparent")
        info.grid(row=3, column=0, sticky="ew", padx=18, pady=(4, 14))
        self.people_label = ctk.CTkLabel(
            info,
            text="Detected people: —",
            font=ui_font(14, "bold"),
            text_color=COLORS["accent"],
            anchor="w",
        )
        self.people_label.pack(side="left")
        self.preview_status = ctk.CTkLabel(
            info,
            text="",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=520,
        )
        self.preview_status.pack(side="left", padx=(12, 0), fill="x", expand=True)

    def _build_class_panel(self, body) -> None:
        card = make_card(body)
        card.grid(row=0, column=1, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(
            card, text="Class", font=ui_font(15, "bold"), text_color=COLORS["text"], anchor="w"
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(
            card,
            text="Enter the class or room name only. The whole camera view is the classroom; no seat grid is drawn.",
            font=ui_font(10),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=350,
        ).grid(row=1, column=0, sticky="w", padx=16)

        form = ctk.CTkFrame(card, fg_color="transparent")
        form.grid(row=2, column=0, sticky="ew", padx=16, pady=(16, 4))
        form.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            form, text="Class name *", font=ui_font(11, "bold"), text_color=COLORS["text"], anchor="w"
        ).pack(anchor="w", pady=(0, 4))
        self.class_var = tk.StringVar(master=self, value="")
        self.class_entry = ctk.CTkEntry(
            form,
            textvariable=self.class_var,
            placeholder_text="e.g. Class 10-A / Room 204",
            height=38,
            corner_radius=9,
            fg_color=COLORS["card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            text_color=COLORS["text"],
            placeholder_text_color=COLORS["dim"],
            font=ui_font(12),
        )
        self.class_entry.pack(fill="x")
        self.class_entry.bind("<Return>", lambda _event: self._save_class())

        make_button(
            card, "Save Class", self._save_class, height=36, width=150, font=ui_font(11, "bold")
        ).grid(row=3, column=0, sticky="w", padx=16, pady=(12, 4))

        self.layout_status = ctk.CTkLabel(
            card, text="", font=ui_font(10), text_color=COLORS["muted"], anchor="w", justify="left", wraplength=350
        )
        self.layout_status.grid(row=4, column=0, sticky="nw", padx=16, pady=(8, 12))

    # ----------------------------------------------------------------- preview
    def _start_preview(self) -> None:
        if self._previewing:
            return
        try:
            index = int(str(self.camera_menu.get()).split()[-1])
        except (ValueError, IndexError):
            index = int(self.app.settings.camera_index)
        resolution = str(self.resolution_menu.get())
        if resolution not in CAMERA_RESOLUTIONS:
            resolution = DEFAULT_CAMERA_RESOLUTION
        try:
            values = self.app.settings.to_dict()
            values["camera_index"] = index
            values["camera_resolution"] = resolution
            self.app.apply_settings(AppSettings(**values))
        except Exception as exc:
            self.preview_status.configure(text=f"Could not save camera settings: {exc}", text_color=COLORS["red"])
            return
        width, height = CAMERA_RESOLUTIONS[resolution]
        self._preview_map = ClassroomMap.from_dict(self._map.to_dict())
        self._stop_event = threading.Event()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._previewing = True
        self._people_count = 0
        self.people_label.configure(text="Detected people: ...")
        self.preview_status.configure(
            text=f"Opening Camera {index} at {resolution}...", text_color=COLORS["muted"]
        )
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._thread = threading.Thread(
            target=self._preview_worker,
            args=(index, width, height, self._stop_event, self.app.settings.pose_confidence),
            name="calibration-preview",
            daemon=True,
        )
        self._thread.start()
        self._schedule_poll()

    def _preview_worker(self, index: int, width: int, height: int, stop_event: threading.Event, pose_conf: float) -> None:
        cap = None
        lock_held = False
        tracker: Optional[YoloPoseTracker] = None
        pose_error = ""
        people: list[PersonPose] = []
        try:
            _CAMERA_LOCK.acquire()
            lock_held = True
            try:
                cap = open_camera(index, width, height)
            except CameraError as exc:
                self._queue.put(("error", str(exc)))
                return
            try:
                tracker = YoloPoseTracker(confidence=pose_conf)
                tracker.load()
            except Exception as exc:
                tracker = None
                pose_error = str(exc)
            last_detect = 0.0
            while not stop_event.is_set():
                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None
                if not ok or frame is None or getattr(frame, "size", 0) == 0:
                    self._queue.put(("error", "Camera frame could not be read. Check the connection."))
                    return
                now = time.monotonic()
                if tracker is not None and tracker.available and (now - last_detect >= DETECT_INTERVAL_SECONDS or not people):
                    result: PoseFrameResult = tracker.detect(frame)
                    if not result.error:
                        people = result.people
                        pose_error = ""
                    else:
                        pose_error = result.error
                    last_detect = now
                annotated = self._draw_preview(frame, people)
                self._queue.put(("frame", annotated, len(people), pose_error))
                stop_event.wait(0.01)
        except Exception as exc:
            self._queue.put(("error", f"Preview error: {exc}"))
        finally:
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if lock_held:
                try:
                    _CAMERA_LOCK.release()
                except RuntimeError:
                    pass
            self._queue.put(("stopped",))

    def _draw_preview(self, frame, people: list[PersonPose]):
        try:
            import cv2
        except Exception:
            return frame
        canvas = frame.copy()
        height, width = canvas.shape[:2]
        for person in people:
            palette = _PREVIEW_COLORS[abs(person.track_id) % len(_PREVIEW_COLORS)]
            bgr = palette[::-1]
            for a, b in SKELETON_LINKS:
                ax, ay, ac = person.keypoint(a)
                bx, by, bc = person.keypoint(b)
                if ac >= 0.30 and bc >= 0.30:
                    cv2.line(canvas, (int(ax * width), int(ay * height)), (int(bx * width), int(by * height)), bgr, 2, cv2.LINE_AA)
            for point in range(17):
                px, py, pc = person.keypoint(point)
                if pc >= 0.30:
                    cv2.circle(canvas, (int(px * width), int(py * height)), 3, bgr, -1, cv2.LINE_AA)
            x1, y1, x2, y2 = (int(v) for v in person.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
            cv2.putText(
                canvas, f"Person {person.track_id} {person.confidence:.2f}", (x1, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, bgr, 1, cv2.LINE_AA,
            )
        cv2.putText(
            canvas, f"Preview | People detected: {len(people)}", (10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (248, 238, 232), 1, cv2.LINE_AA,
        )
        return canvas

    def _schedule_poll(self) -> None:
        self._cancel_poll()
        try:
            self._poll_id = self.after(50, self._poll_preview)
        except Exception:
            self._poll_id = None

    def _cancel_poll(self) -> None:
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except Exception:
                pass
            self._poll_id = None

    def _poll_preview(self) -> None:
        self._poll_id = None
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        stopped_signal = False
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            kind = item[0] if item else ""
            if kind == "frame" and len(item) >= 4:
                _, frame, count, pose_error = item[0], item[1], item[2], item[3]
                self._people_count = int(count)
                try:
                    rgb = frame[:, :, ::-1].copy()
                    image = fit_image(Image.fromarray(rgb), PREVIEW_WIDTH, PREVIEW_HEIGHT)
                    self._preview_image = ctk.CTkImage(
                        light_image=image, dark_image=image, size=(PREVIEW_WIDTH, PREVIEW_HEIGHT)
                    )
                    self.feed_label.configure(image=self._preview_image, text="")
                except Exception:
                    pass
                self.people_label.configure(text=f"Detected people: {count}")
                if pose_error:
                    self.preview_status.configure(text=f"Pose detection issue: {pose_error}", text_color=COLORS["amber"])
                else:
                    self.preview_status.configure(
                        text="Preview active. People appear with skeletons; the view is not divided.",
                        text_color=COLORS["green"],
                    )
            elif kind == "error":
                self.preview_status.configure(text=item[1], text_color=COLORS["red"])
            elif kind == "stopped":
                stopped_signal = True
        thread = self._thread
        if stopped_signal or (thread is not None and not thread.is_alive()):
            self._previewing = False
            self._thread = None
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.people_label.configure(text=f"Detected people: {self._people_count}" if self._people_count else "Detected people: —")
            if str(self.preview_status.cget("text")).startswith("Preview active") or not str(self.preview_status.cget("text")):
                self.preview_status.configure(text="Preview stopped. Camera released.", text_color=COLORS["muted"])
            if not stopped_signal:
                # Give the worker a moment to deliver the final sentinel.
                self._schedule_poll()
            return
        if self._previewing:
            self._schedule_poll()

    def stop_preview(self, join: bool = True, timeout: float = 3.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if join and thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._previewing = False
        self._thread = None
        self._cancel_poll()
        for _ in range(30):
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            if self.winfo_exists():
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.preview_status.configure(text="Preview stopped. Camera released.", text_color=COLORS["muted"])
        except Exception:
            pass

    def _stop_preview_clicked(self) -> None:
        self.stop_preview(join=False)

    # ------------------------------------------------------------- class name
    def _load_layout(self) -> None:
        self._map = load_classroom_map()
        self.class_var.set(self._map.class_name or "")
        self.layout_status.configure(
            text=(
                f"Saved class: {self._map.class_name}"
                if self._map.class_name else "No class name saved yet."
            ),
            text_color=COLORS["muted"],
        )

    def _save_class(self) -> None:
        name = self.class_var.get().strip()
        if not name:
            self.layout_status.configure(text="Enter the class or room name.", text_color=COLORS["red"])
            self.class_entry.focus_set()
            return
        if len(name) > 80:
            self.layout_status.configure(text="Class name must be 80 characters or fewer.", text_color=COLORS["red"])
            return
        # One whole-class view: clear any old seat grid and assignments.
        self._map = ClassroomMap()
        self._map.class_name = name
        self._preview_map = ClassroomMap()
        self._preview_map.class_name = name
        try:
            path = save_classroom_map(self._map)
        except Exception as exc:
            self.layout_status.configure(text=f"Could not save class name: {exc}", text_color=COLORS["red"])
            return
        self.class_var.set(name)
        self.layout_status.configure(
            text=f"Class saved: {name} ({path.name}).", text_color=COLORS["green"]
        )

    # ------------------------------------------------------------------- hooks
    def on_show(self, **_: object) -> None:
        self.camera_menu.set(f"Camera {self.app.settings.camera_index}")
        self.resolution_menu.set(self.app.settings.camera_resolution)
        self._load_layout()
        if not self._previewing:
            self.preview_status.configure(
                text="Preview stopped. Press Start Preview to check the camera and counted people.",
                text_color=COLORS["muted"],
            )

    def on_hide(self) -> None:
        self.stop_preview(join=True)
