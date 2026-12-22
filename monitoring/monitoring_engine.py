"""Central classroom monitoring engine.

One engine instance runs inside the camera worker thread for one examination
session. It connects the separate modules:

* ``YoloPoseTracker``       - multi-person pose detection + ByteTrack IDs
* ``PostureAnalyzer``       - per-student head, body, and hand analysis
* ``FaceIdentityEngine``    - existing attendance InsightFace recognition
* ``IdentityAssociator``    - face match <-> body track association
* ``ClassroomObjectDetector`` - visible phones and context objects
* ``EventManager``          - debounce, grouping, cooldown, database records
* ``EventClipRecorder``     - rolling buffer and event clip writer
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import cv2
import numpy as np

import config
from config import (
    EVENT_INSUFFICIENT_VISIBILITY,
    EVENT_MOBILE_PHONE,
    EVENT_MULTIPLE_PEOPLE,
    EVENT_OUTSIDE_REGION,
    EVENT_REPEATED_HAND_MOVEMENT,
    EVENT_REPEATED_SIDEWAYS_HEAD,
    EVENT_SUSTAINED_DOWNWARD_HEAD,
    EVENT_UNCERTAIN_ASSOCIATION,
    EVENT_UNUSUAL_BODY_POSTURE,
    REVIEW_TEACHER,
    AppSettings,
    posture_thresholds_for,
)
from database.database import Database
from detection.object_detection import (
    ClassroomObjectDetector,
    DetectedObject,
    ObjectFrameResult,
    associate_object_to_seat,
)
from detection.pose_tracker import (
    NOSE,
    SKELETON_LINKS,
    PersonPose,
    PoseFrameResult,
    YoloPoseTracker,
)
from detection.posture_analysis import PostureAnalyzer, TrackAnalysis
from integration.attendance import load_attendance_snapshot
from integration.face_identity import FaceIdentityEngine, FaceMatch
from monitoring.classroom_map import ClassroomMap, SeatRegion, load_classroom_map
from monitoring.event_manager import EventManager, EventSignal
from monitoring.identity_association import IdentityAssociator, IdentityInfo
from monitoring.video_recorder import EventClipRecorder

logger = logging.getLogger(__name__)

# BGR colours for OpenCV drawing
_BGR_OK = (153, 211, 52)        # green
_BGR_WARN = (36, 191, 251)      # amber
_BGR_ALERT = (113, 113, 248)    # red
_BGR_ACCENT = (238, 211, 34)    # cyan
_BGR_BLUE = (250, 165, 96)      # light blue
_BGR_DARK = (24, 16, 10)
_BGR_WHITE = (248, 238, 232)
_BGR_MUTED = (160, 150, 130)

# Distinct skeleton colours per temporary tracking ID.
_SKELETON_PALETTE = (
    (238, 211, 34), (153, 211, 52), (255, 153, 102), (167, 139, 250),
    (250, 165, 96), (255, 200, 87), (99, 226, 255), (188, 140, 255),
)

KEYPOINT_VISIBLE = 0.30

OVERLAY_KEYS = (
    "show_skeletons", "show_boxes", "show_identity_labels",
    "show_seat_regions", "show_phone_boxes", "show_hud",
)


def overlay_from_settings(settings: AppSettings) -> dict[str, bool]:
    """Return the live camera overlay options from the saved settings."""
    return {
        "show_skeletons": bool(settings.show_skeletons),
        "show_boxes": bool(settings.show_boxes),
        "show_identity_labels": bool(settings.show_identity_labels),
        "show_seat_regions": bool(settings.show_seat_regions),
        "show_phone_boxes": bool(settings.show_phone_boxes),
        "show_hud": bool(settings.show_hud),
    }


def _state(level: str, value: str, detail: str = "") -> dict[str, str]:
    return {"level": level, "value": value, "detail": detail}


def _draw_tag(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    fg_bgr: tuple[int, int, int],
    bg_bgr: tuple[int, int, int] = _BGR_DARK,
    scale: float = 0.45,
) -> None:
    if image is None or image.size == 0 or not text:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = image.shape[:2]
    x = int(max(0, min(x, w - tw - 8)))
    y = int(max(0, min(y, h - th - baseline - 8)))
    cv2.rectangle(image, (x, y), (x + tw + 8, y + th + baseline + 8), bg_bgr, -1)
    cv2.putText(image, text, (x + 4, y + th + 4), font, scale, fg_bgr, thickness, cv2.LINE_AA)


class MonitoringEngine:
    """Per-session classroom detection, association, event, and recording engine."""

    def __init__(
        self,
        db: Database,
        session_id: int,
        settings: Optional[AppSettings] = None,
        object_model_path: Optional[Any] = None,
        pose_model_path: Optional[Any] = None,
        classroom_map: Optional[ClassroomMap] = None,
        recordings_dir: Optional[Any] = None,
    ) -> None:
        session = db.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} does not exist.")
        self.db = db
        self.session_id = int(session_id)
        self.session = session
        self.settings = (settings or AppSettings()).clamped()
        self.overlay: dict[str, bool] = self._overlay_from_settings(self.settings)
        # The whole camera view is one classroom. Seat regions are not used.
        source_map = classroom_map if classroom_map is not None else load_classroom_map()
        self.classroom = ClassroomMap()
        self.classroom.class_name = str(getattr(source_map, "class_name", "") or "")
        self.class_name = self.classroom.class_name
        self.posture_cfg = posture_thresholds_for(self.settings.posture_sensitivity)

        # ---- Student names from the session roster (attendance data) --------
        self.student_names: dict[str, str] = {}
        for item in session.get("roster") or []:
            if isinstance(item, dict) and item.get("student_id"):
                self.student_names[str(item["student_id"]).strip()] = str(item.get("name") or "").strip()
        if not self.student_names:
            try:
                snapshot = load_attendance_snapshot(self.settings.attendance_source_path)
                for student in snapshot.students:
                    self.student_names[student.student_id] = student.name
            except Exception:
                pass

        # ---- Pose / tracking (required for classroom monitoring) ------------
        self.pose_tracker = YoloPoseTracker(
            model_path=pose_model_path or config.POSE_MODEL_PATH,
            confidence=self.settings.pose_confidence,
        )
        self.pose_tracker.load()

        # ---- Object detection (phones + context objects) --------------------
        self.object_detector = ClassroomObjectDetector(
            model_path=object_model_path or config.YOLO_MODEL_PATH,
            phone_confidence=self.settings.phone_confidence_threshold,
        )
        try:
            self.object_detector.load()
        except Exception as exc:
            logger.warning("Object detector unavailable: %s", exc)

        # ---- Existing attendance face recognition ---------------------------
        self.face_engine = FaceIdentityEngine(
            attendance_source=self.settings.attendance_source_path,
            threshold=self.settings.face_match_threshold,
            enabled=self.settings.face_recognition_enabled,
        )
        self.face_engine.load()

        # ---- Analysis modules ------------------------------------------------
        self.posture = PostureAnalyzer(self.posture_cfg)
        self.associator = IdentityAssociator(
            self.classroom,
            self.student_names,
            confirm_frames=config.FACE_CONFIRM_FRAMES,
            grace_seconds=config.IDENTITY_GRACE_SECONDS,
            threshold=self.settings.face_match_threshold,
            strong_confidence=config.IDENTITY_CONFIDENCE_STRONG,
        )
        self.event_manager = EventManager(
            db, session_id, cooldown_seconds=self.settings.event_cooldown_seconds
        )
        self.recorder = EventClipRecorder(
            recordings_dir=recordings_dir if recordings_dir is not None else config.RECORDINGS_DIR,
            db=db,
            enabled=self.settings.recording_enabled,
            pre_seconds=self.settings.recording_pre_seconds,
            post_seconds=self.settings.recording_post_seconds,
            on_saved=self.event_manager.set_recording_path,
            exam_dir=str(session.get("exam_name") or "Examination"),
        )

        # ---- Cached per-frame state -----------------------------------------
        self._last_people: list[PersonPose] = []
        self._last_faces: list[FaceMatch] = []
        self._last_analyses: dict[int, TrackAnalysis] = {}
        self._last_objects = ObjectFrameResult(
            available=self.object_detector.available, error=self.object_detector.error
        )
        self._pose_error = ""
        self._seat_last_occupied: dict[str, float] = {}
        self._seat_multi_since: dict[str, float] = {}
        self._conflict_since: dict[int, float] = {}

    # ------------------------------------------------------------- properties
    @staticmethod
    def _overlay_from_settings(settings: AppSettings) -> dict[str, bool]:
        return overlay_from_settings(settings)

    _OVERLAY_KEYS = OVERLAY_KEYS

    def set_overlay(self, options: Optional[dict[str, Any]]) -> None:
        """Update the live overlay options (only known boolean keys are used)."""
        merged = dict(getattr(self, "overlay", {}))
        for key, value in (options or {}).items():
            if key in OVERLAY_KEYS:
                merged[key] = bool(value)
        self.overlay = merged

    def detect_faces(self, frame_bgr: np.ndarray) -> list[FaceMatch]:
        """Run the attendance face recognizer on one frame for the attendance phases."""
        if not self.face_engine.available or self.face_engine is None:
            return []
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return []
        try:
            return list(self.face_engine.detect(frame_bgr) or [])
        except Exception:
            logger.exception("Attendance face detection failed")
            return []

    @property
    def face_available(self) -> bool:
        return self.face_engine.available

    @property
    def face_error(self) -> str:
        return self.face_engine.error

    @property
    def object_available(self) -> bool:
        return self.object_detector.available

    @property
    def object_error(self) -> str:
        return self.object_detector.error

    # ----------------------------------------------------------- frame process
    def process_frame(
        self, now: float, frame_bgr: np.ndarray, frame_index: int, fps: float = 0.0
    ) -> dict[str, Any]:
        """Process one captured frame and return the snapshot fields for the GUI."""
        frame_h, frame_w = frame_bgr.shape[:2]
        self.recorder.submit_frame(now, frame_bgr)

        pose_due = frame_index % max(1, config.POSE_INTERVAL_FRAMES) == 0 or not self._last_people
        if pose_due:
            pose_result: PoseFrameResult = self.pose_tracker.process(frame_bgr)
            if pose_result.error:
                self._pose_error = pose_result.error
            else:
                self._pose_error = ""
                self._last_people = pose_result.people
        people = self._last_people

        face_due = frame_index % max(1, config.FACE_INTERVAL_FRAMES) == 0
        if face_due and self.face_engine.available:
            self._last_faces = self.face_engine.detect(frame_bgr)

        identities = self.associator.update(
            now,
            people,
            self._last_faces,
            frame_shape=frame_bgr.shape,
            process_faces=bool(face_due and self.face_engine.available),
        )

        if frame_index % max(1, config.OBJECT_INTERVAL_FRAMES) == 0 and self.object_detector.available:
            self._last_objects = self.object_detector.detect(frame_bgr)
        objects = self._last_objects

        if pose_due:
            self._last_analyses = self.posture.update(now, people, frame_bgr.shape)
        analyses = self._last_analyses

        signals: dict[Any, EventSignal] = {}

        # ---- Per-track posture, hand, visibility, and conflict signals ------
        for person in people:
            analysis = analyses.get(person.track_id)
            if analysis is None:
                continue
            state = identities.get(person.track_id)
            meta = self._track_meta(state)
            subject = f"track:{person.track_id}"
            track_sig = analysis.signals

            if track_sig.down_active:
                signals[(EVENT_SUSTAINED_DOWNWARD_HEAD, subject)] = EventSignal(
                    active=True, confidence=track_sig.confidence,
                    detail=self._compose_detail(track_sig.down_detail, state),
                    **meta,
                )
            if track_sig.sideways_active:
                signals[(EVENT_REPEATED_SIDEWAYS_HEAD, subject)] = EventSignal(
                    active=True, confidence=track_sig.confidence,
                    detail=self._compose_detail(track_sig.sideways_detail, state),
                    **meta,
                )
            if track_sig.posture_active:
                signals[(EVENT_UNUSUAL_BODY_POSTURE, subject)] = EventSignal(
                    active=True, confidence=track_sig.confidence,
                    detail=self._compose_detail(track_sig.posture_detail, state),
                    **meta,
                )
            if track_sig.hand_active:
                signals[(EVENT_REPEATED_HAND_MOVEMENT, subject)] = EventSignal(
                    active=True, confidence=track_sig.confidence,
                    detail=self._compose_detail(track_sig.hand_detail, state),
                    **meta,
                )
            if track_sig.low_visibility:
                signals[(EVENT_INSUFFICIENT_VISIBILITY, subject)] = EventSignal(
                    active=True, confidence=None,
                    detail=self._compose_detail(track_sig.visibility_detail, state),
                    **meta,
                )

            if state is not None and state.status == "conflict":
                started = self._conflict_since.setdefault(person.track_id, now)
                if now - started >= self.posture_cfg.association_conflict_seconds:
                    signals[(EVENT_UNCERTAIN_ASSOCIATION, subject)] = EventSignal(
                        active=True,
                        confidence=round(float(state.confidence or 0.0), 3) or None,
                        detail=self._compose_detail(
                            f"Identity needs teacher confirmation for over "
                            f"{now - started:.1f} s. {state.note}",
                            state,
                        ),
                        **meta,
                    )
            else:
                self._conflict_since.pop(person.track_id, None)

        # ---- Seat occupancy: multiple people per seat + empty assigned seat --
        occupancy: dict[str, list[PersonPose]] = {}
        for person in people:
            nx, ny = person.center_norm(frame_w, frame_h)
            seat = self.classroom.seat_at(nx, ny)
            if seat is not None:
                occupancy.setdefault(seat.seat_id, []).append(person)

        multi_threshold = 0.8
        for seat in self.classroom.seats:
            seated = occupancy.get(seat.seat_id, [])
            assignment = self.classroom.assignment_for_seat(seat.seat_id)
            seat_meta = self._seat_meta(assignment)
            if len(seated) >= 2:
                since = self._seat_multi_since.setdefault(seat.seat_id, now)
                if now - since >= multi_threshold:
                    who = (
                        f" Seat is assigned to {assignment.get('name', '')} ({assignment.get('student_id', '')}); "
                        "teacher must confirm identities."
                        if assignment else ""
                    )
                    signals[(EVENT_MULTIPLE_PEOPLE, f"seat:{seat.seat_id}")] = EventSignal(
                        active=True,
                        confidence=min(0.95, 0.70 + 0.05 * len(seated)),
                        detail=(
                            f"{len(seated)} people detected in seat {seat.seat_id} ({seat.label}) for "
                            f"{now - since:.1f} s.{who}"
                        ),
                        **seat_meta,
                    )
            else:
                self._seat_multi_since.pop(seat.seat_id, None)

            if assignment is not None:
                if seated:
                    self._seat_last_occupied[seat.seat_id] = now
                else:
                    last = self._seat_last_occupied.setdefault(seat.seat_id, now)
                    absent_for = now - last
                    if absent_for >= self.posture_cfg.seat_absence_seconds:
                        signals[(EVENT_OUTSIDE_REGION, f"seat:{seat.seat_id}")] = EventSignal(
                            active=True,
                            confidence=None,
                            detail=(
                                f"No student detected in assigned seat {seat.seat_id} ({seat.label}) for "
                                f"{absent_for:.1f} s. The student may be outside the camera region, hidden "
                                "behind another person, or not detectable."
                            ),
                            **seat_meta,
                        )

        # ---- Visible mobile phones with seat / identity association ----------
        phone_signals: dict[str, EventSignal] = {}
        if objects.available and objects.phones:
            for phone in objects.phones:
                seat = associate_object_to_seat(phone, self.classroom)
                seated_tracks = occupancy.get(seat.seat_id, []) if seat else []
                chosen_state: Optional[IdentityInfo] = None
                for person in seated_tracks:
                    state = identities.get(person.track_id)
                    if state is not None and state.recognized:
                        chosen_state = state
                        break
                if chosen_state is None and seated_tracks:
                    chosen_state = identities.get(seated_tracks[0].track_id)
                if seat is not None:
                    subject = f"seat:{seat.seat_id}"
                elif chosen_state is not None:
                    subject = f"track:{chosen_state.track_id}"
                else:
                    subject = "unmapped"

                if chosen_state is not None and chosen_state.recognized:
                    meta = self._track_meta(chosen_state)
                    identity_note = ""
                else:
                    meta = self._track_meta(chosen_state)
                    identity_note = " Face identity is not confirmed; teacher must check who was at this seat."
                if seat is None and chosen_state is None:
                    meta = {
                        "student_id": "", "student_name": "Unidentified student",
                        "seat_number": "", "tracking_id": "",
                        "association_status": "unidentified", "review_status": REVIEW_TEACHER,
                    }
                location = (
                    f"seat {seat.seat_id} ({seat.label})" if seat is not None else "an unmapped area of the frame"
                )
                detail = (
                    f"Visible mobile phone detected (confidence {phone.confidence:.0%}) in {location}. "
                    f"Only visible objects are reported; objects hidden under a desk cannot be detected."
                    f"{identity_note}"
                )
                candidate = EventSignal(
                    active=True,
                    confidence=phone.confidence,
                    detail=detail,
                    **meta,
                )
                existing = phone_signals.get(subject)
                if existing is None or (candidate.confidence or 0) > (existing.confidence or 0):
                    phone_signals[subject] = candidate
            for subject, signal in phone_signals.items():
                signals[(EVENT_MOBILE_PHONE, subject)] = signal

        # ---- Event manager + recordings --------------------------------------
        update = self.event_manager.update(signals, now)
        for event in update.new_events:
            self.recorder.start_event_recording(event, now)
        events = self.event_manager.get_events()

        # ---- Annotated frame and status snapshots ----------------------------
        annotated = self._annotate(
            frame_bgr, people, identities, analyses, objects, occupancy, now, fps
        )
        status = self._build_status(people, identities, analyses, objects, occupancy, now)

        result: dict[str, Any] = {
            "frame": annotated,
            "class_name": self.class_name,
            "fps": round(float(fps), 1),
            "events": events,
            "total_events": len(events),
            "phone_model_available": self.object_detector.available,
            "phone_error": self.object_detector.error,
            "face_recognition_available": self.face_engine.available,
            "face_recognition_error": self.face_engine.error,
            "pose_model_available": True,
            "recording_jobs": self.recorder.job_summaries(),
        }
        result.update(status)
        return result

    # ------------------------------------------------------------ metadata
    def _track_meta(self, state: Optional[IdentityInfo]) -> dict[str, Any]:
        seat_id = state.seat_id if state else ""
        tracking_id = str(state.track_id) if state else ""
        if state is not None and state.recognized:
            return {
                "student_id": state.student_id,
                "student_name": state.student_name,
                "seat_number": seat_id,
                "tracking_id": tracking_id,
                "association_status": "face_recognition",
                "review_status": None,
            }
        status = state.status if state is not None else "unidentified"
        return {
            "student_id": "",
            "student_name": "Unidentified student",
            "seat_number": seat_id,
            "tracking_id": tracking_id,
            "association_status": status or "unidentified",
            "review_status": REVIEW_TEACHER,
        }

    @staticmethod
    def _seat_meta(assignment: Optional[dict[str, str]]) -> dict[str, Any]:
        if assignment:
            return {
                "student_id": str(assignment.get("student_id", "")),
                "student_name": str(assignment.get("name", "")),
                "seat_number": "",
                "tracking_id": "",
                "association_status": "seat_assignment",
                "review_status": None,
            }
        return {
            "student_id": "",
            "student_name": "Unidentified student",
            "seat_number": "",
            "tracking_id": "",
            "association_status": "unassigned_seat",
            "review_status": REVIEW_TEACHER,
        }

    def _compose_detail(self, base: str, state: Optional[IdentityInfo]) -> str:
        base = str(base or "").strip()
        if state is not None and state.recognized:
            where = f" Seat {state.seat_id}." if state.seat_id else ""
            return f"{base} | Track {state.track_id}, {state.student_name} ({state.student_id}).{where}".strip()
        parts = [base]
        if state is not None:
            note = state.note or "Identity not confirmed by face recognition."
            where = f" Track {state.track_id}" + (f" at seat {state.seat_id}" if state.seat_id else "")
            parts.append(f"{note}{where}.".replace("..", "."))
        return " | ".join(part for part in parts if part).strip()

    # ------------------------------------------------------------ status cards
    def _build_status(
        self,
        people: list[PersonPose],
        identities: dict[int, IdentityInfo],
        analyses: dict[int, TrackAnalysis],
        objects: ObjectFrameResult,
        occupancy: dict[str, list[PersonPose]],
        now: float,
    ) -> dict[str, Any]:
        total_people = len(people)
        recognized = sum(1 for state in identities.values() if state.recognized)
        conflicts = sum(1 for state in identities.values() if state.status == "conflict")
        unidentified = max(0, total_people - recognized)
        calibrating = sum(
            1 for analysis in analyses.values()
            if analysis.observation.coverage_ok and not analysis.signals.calibration_ready
        )
        low_coverage = sum(1 for analysis in analyses.values() if analysis.signals.low_visibility)
        posture_watch = sum(
            1 for analysis in analyses.values()
            if analysis.signals.down_active or analysis.signals.sideways_active or analysis.signals.posture_active
        )
        hand_watch = sum(1 for analysis in analyses.values() if analysis.signals.hand_active)

        assigned_total = self.classroom.assigned_count
        visible_assigned = sum(
            1 for seat_id in self.classroom.assignments
            if self.classroom.seat(seat_id) is not None and occupancy.get(seat_id)
        )

        if total_people > 0:
            students_state = _state(
                "ok" if recognized > 0 else "warn",
                f"{total_people} student(s) visible",
                f"{recognized} identified by face recognition · {unidentified} unidentified"
                + (f" · {conflicts} conflict(s)" if conflicts else ""),
            )
        else:
            students_state = _state(
                "warn", "No people detected",
                "Check the camera view in Camera & Class." if not self._pose_error else self._pose_error,
            )

        if assigned_total == 0:
            seating_state = _state(
                "neutral", "Whole class view",
                "No seat grid is used; the camera covers the whole classroom.",
            )
        else:
            seating_state = _state(
                "ok" if visible_assigned == assigned_total else "warn",
                f"{visible_assigned}/{assigned_total} assigned seats in view",
                f"{assigned_total - visible_assigned} assigned seat(s) without a detected person"
                + (f" · {low_coverage} low-coverage person(s)" if low_coverage else ""),
            )

        if posture_watch:
            posture_state = _state("alert", f"{posture_watch} student(s) need review", "Head or body posture rule is active.")
        elif calibrating and calibrating >= max(1, total_people):
            posture_state = _state("neutral", "Calibrating posture", f"Learning usual sitting posture for {calibrating} student(s).")
        elif total_people == 0:
            posture_state = _state("neutral", "Waiting for students", "Posture analysis starts when a person is visible.")
        else:
            posture_state = _state(
                "ok", "Posture normal",
                f"{calibrating} calibrating · {low_coverage} low-coverage person(s)" if calibrating or low_coverage else "No active head or body posture rule.",
            )

        if hand_watch:
            hands_state = _state(
                "alert", f"{hand_watch} student(s) hand watch",
                "Repeated or sustained visible hand raises. Visible wrists only; hidden hands cannot be detected.",
            )
        else:
            hands_state = _state(
                "ok", "Hand movement normal",
                "Visible wrists only. Hands hidden under a desk cannot be detected.",
            )

        if not objects.available:
            phone_state = _state("neutral", "Object model unavailable", objects.error or self.object_detector.error)
        elif objects.phones:
            best = objects.phones[0]
            seat = associate_object_to_seat(best, self.classroom)
            where = f" in seat {seat.seat_id}" if seat is not None else " (seat not mapped)"
            phone_state = _state(
                "alert", f"Phone visible ({len(objects.phones)})",
                f"Confidence {best.confidence:.0%}{where}. Visible objects only; hidden phones cannot be detected.",
            )
        else:
            phone_state = _state(
                "ok", "No phone visible",
                f"Confidence threshold {self.settings.phone_confidence_threshold:.0%}. "
                "Hidden or under-desk objects cannot be detected."
                + (f" · {len(objects.others)} context object(s) visible" if objects.others else ""),
            )

        recording_state = self.recorder.recording_state(now)

        return {
            "students": students_state,
            "seating": seating_state,
            "posture": posture_state,
            "hands": hands_state,
            "phone": phone_state,
            "recording": recording_state,
            "people_count": total_people,
            "recognized_count": recognized,
            "unidentified_count": unidentified,
            "conflict_count": conflicts,
            "insufficient_coverage_count": low_coverage,
            "seat_occupancy": {seat_id: len(items) for seat_id, items in occupancy.items()},
        }

    # -------------------------------------------------------------- annotation
    def annotate_attendance(
        self,
        frame_bgr: np.ndarray,
        faces: list[FaceMatch],
        statuses: dict[str, dict[str, Any]],
        fps: float = 0.0,
    ) -> np.ndarray:
        """Clean attendance view: subtle boxes, name only for a confident match."""
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]
        overlay = getattr(self, "overlay", {}) or {}
        show_boxes = bool(overlay.get("show_boxes", True))
        show_labels = bool(overlay.get("show_identity_labels", True))
        show_hud = bool(overlay.get("show_hud", True))

        matched_faces = 0
        for face in faces:
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width - 1, x2), min(height - 1, y2)
            entry = statuses.get(str(face.student_id or "").strip().lower()) if face.matched else None
            if entry is not None and entry.get("status") == "Present":
                color, thickness = _BGR_OK, 1
                label = f"{entry.get('name', '')} ({entry.get('student_id', '')})"
                matched_faces += 1
            elif entry is not None:
                color, thickness = _BGR_WARN, 1
                label = "Confirm identity"
            else:
                color, thickness = (120, 110, 95), 1
                label = ""
            if show_boxes:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            if show_labels and label:
                tag_y = y1 - 22 if y1 > 26 else y2 + 2
                _draw_tag(canvas, label, x1, tag_y, _BGR_WHITE if thickness == 1 and color == _BGR_OK else color, _BGR_DARK, scale=0.38)

        if show_hud:
            _draw_tag(canvas, "ATTENDANCE PHASE", 10, 10, _BGR_WHITE, _BGR_DARK, scale=0.42)
            hud = f"Faces: {len(faces)}  |  Matched: {matched_faces}  |  {fps:.0f} FPS"
            _draw_tag(canvas, hud, 190, 10, _BGR_WHITE, _BGR_DARK, scale=0.40)
        return canvas

    def _annotate(
        self,
        frame_bgr: np.ndarray,
        people: list[PersonPose],
        identities: dict[int, IdentityInfo],
        analyses: dict[int, TrackAnalysis],
        objects: ObjectFrameResult,
        occupancy: dict[str, list[PersonPose]],
        now: float,
        fps: float,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]
        overlay = getattr(self, "overlay", {}) or {}
        show_skeletons = bool(overlay.get("show_skeletons", True))
        show_boxes = bool(overlay.get("show_boxes", True))
        show_labels = bool(overlay.get("show_identity_labels", True))
        show_seat_regions = bool(overlay.get("show_seat_regions", False))
        show_phone_boxes = bool(overlay.get("show_phone_boxes", True))
        show_hud = bool(overlay.get("show_hud", True))

        # Seat regions are hidden by default; show them only when requested.
        if show_seat_regions:
            for seat in self.classroom.seats:
                x1 = int(seat.x1 * width)
                y1 = int(seat.y1 * height)
                x2 = int(seat.x2 * width)
                y2 = int(seat.y2 * height)
                assigned = self.classroom.assignment_for_seat(seat.seat_id) is not None
                occupied = bool(occupancy.get(seat.seat_id))
                if assigned and not occupied:
                    color = _BGR_WARN
                elif occupied:
                    color = _BGR_BLUE
                else:
                    color = (70, 62, 52)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
                assignment = self.classroom.assignment_for_seat(seat.seat_id)
                label = seat.seat_id + (f" {assignment['name'].split()[0]}" if assignment and assignment.get("name") else "")
                _draw_tag(canvas, label, x1 + 3, y1 + 3, color, _BGR_DARK, scale=0.34)

        # People: subtle thin outline, optional skeleton, name only for a confident face match.
        for person in people:
            state = identities.get(person.track_id)
            analysis = analyses.get(person.track_id)
            palette_color = _SKELETON_PALETTE[abs(person.track_id) % len(_SKELETON_PALETTE)]
            recognized = state is not None and state.recognized
            if recognized:
                box_color = _BGR_OK
            elif state is not None and state.status in ("conflict", "uncertain"):
                box_color = _BGR_ALERT
            else:
                box_color = (140, 190, 200)

            if show_skeletons:
                for a, b in SKELETON_LINKS:
                    ax, ay, ac = person.keypoint(a)
                    bx, by, bc = person.keypoint(b)
                    if ac >= KEYPOINT_VISIBLE and bc >= KEYPOINT_VISIBLE:
                        cv2.line(
                            canvas,
                            (int(ax * width), int(ay * height)),
                            (int(bx * width), int(by * height)),
                            palette_color, 1, cv2.LINE_AA,
                        )
                for point in range(17):
                    px, py, pc = person.keypoint(point)
                    if pc >= KEYPOINT_VISIBLE:
                        cv2.circle(
                            canvas, (int(px * width), int(py * height)), 2,
                            palette_color, -1, cv2.LINE_AA,
                        )

            if show_boxes:
                x1, y1, x2, y2 = (int(v) for v in person.bbox)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1)

            if show_labels:
                x1, y1, x2, y2 = (int(v) for v in person.bbox)
                tag_y = y1 - 22 if y1 > 26 else y2 + 2
                if recognized:
                    label = f"{state.student_name} ({state.student_id})"
                    _draw_tag(canvas, label, x1, tag_y, _BGR_WHITE, (20, 60, 30), scale=0.38)
                elif state is not None and state.status in ("conflict", "uncertain"):
                    _draw_tag(canvas, "Confirm identity", x1, tag_y, _BGR_ALERT, _BGR_DARK, scale=0.36)

            if analysis is not None and analysis.signals.hand_active:
                x1, y1, x2, y2 = (int(v) for v in person.bbox)
                _draw_tag(canvas, "Hand raised (visible)", x1, min(y2 + 2, height - 22), _BGR_ALERT, _BGR_DARK, scale=0.34)

        # Visible phones only. Context objects are not drawn to keep the view clean.
        if show_phone_boxes:
            for phone in objects.phones:
                x1, y1, x2, y2 = phone.bbox
                cv2.rectangle(canvas, (x1, y1), (x2, y2), _BGR_ALERT, 1)
                _draw_tag(canvas, f"Phone {phone.confidence:.2f}", x1, max(0, y1 - 22), _BGR_WHITE, _BGR_ALERT, scale=0.38)

        if show_hud:
            rec_state = self.recorder.recording_state(now)
            rec_text = str(rec_state.get("value", "REC"))
            _draw_tag(
                canvas, rec_text, 10, 10, _BGR_WHITE,
                (40, 20, 20) if rec_state.get("level") == "alert" else _BGR_DARK,
                scale=0.42,
            )
            recognized = sum(1 for state in identities.values() if state.recognized)
            hud = (
                f"LIVE  |  People: {len(people)}  |  Matched: {recognized}  |  {fps:.0f} FPS"
            )
            _draw_tag(canvas, hud, 170, 10, _BGR_WHITE, _BGR_DARK, scale=0.40)
            _draw_tag(
                canvas,
                "Review indicators only. Hidden objects under a desk cannot be detected.",
                10, height - 24, _BGR_MUTED, _BGR_DARK, scale=0.32,
            )
        return canvas

    # --------------------------------------------------------------- shutdown
    def shutdown(self, now: float) -> None:
        """Finalise events, finish active clips, and release model resources."""
        try:
            self.event_manager.finalize(now)
        except Exception:
            logger.exception("Could not finalise monitoring events")
        try:
            self.recorder.finish_all(timeout=4.0)
        except Exception:
            logger.exception("Could not finish active recordings")
        try:
            self.pose_tracker.close()
        except Exception:
            pass
