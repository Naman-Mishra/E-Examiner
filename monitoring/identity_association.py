"""Connect face-recognition matches to body tracking IDs.

Face recognition (Attendify's InsightFace engine) identifies a face.
YOLO Pose + ByteTrack gives each body a temporary tracking ID. This module links
the two:

* A face is linked to the body box that contains the face centre.
* A student identity is confirmed only after consistent face matches on separate
  detection frames (or one very strong match). A single weak match never assigns
  a name.
* An existing identity is kept only while tracking continuity is reliable. If the
  body box jumps or the track disappears beyond the grace time, the identity is
  cleared and the person becomes unidentified again.
* If the face match disagrees with the seat's assigned student, or two different
  students match the same track, the track is marked ``conflict``. Events for
  that track need teacher confirmation and never get an automatic name.
* Seats are recorded separately from identity. A seat assignment alone is not a
  face-recognition identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from config import IDENTITY_CONFIDENCE_STRONG, IDENTITY_GRACE_SECONDS, IDENTITY_TRACK_IOU_MIN
from detection.pose_tracker import PersonPose
from integration.face_identity import FaceMatch
from monitoring.classroom_map import ClassroomMap


@dataclass
class IdentityInfo:
    track_id: int
    student_id: str = ""
    student_name: str = ""
    status: str = "unidentified"    # recognized, uncertain, conflict, unidentified
    confidence: float = 0.0
    distance: Optional[float] = None
    seat_id: str = ""
    seat_label: str = ""
    seat_student_id: str = ""
    seat_student_name: str = ""
    confirmed_frames: int = 0
    pending_student_id: str = ""
    pending_count: int = 0
    conflict_count: int = 0
    note: str = ""
    last_seen: float = 0.0
    last_bbox: Optional[tuple[float, float, float, float]] = None
    source: str = "none"            # face, none

    @property
    def recognized(self) -> bool:
        return self.status == "recognized" and bool(self.student_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "student_id": self.student_id,
            "student_name": self.student_name,
            "status": self.status,
            "confidence": self.confidence,
            "distance": self.distance,
            "seat_id": self.seat_id,
            "seat_label": self.seat_label,
            "seat_student_id": self.seat_student_id,
            "seat_student_name": self.seat_student_name,
            "note": self.note,
        }


class IdentityAssociator:
    """Associates face matches and seat regions with temporary tracking IDs."""

    def __init__(
        self,
        classroom_map: ClassroomMap,
        student_names: Optional[dict[str, str]] = None,
        confirm_frames: int = 2,
        grace_seconds: float = IDENTITY_GRACE_SECONDS,
        threshold: float = 0.40,
        strong_confidence: float = IDENTITY_CONFIDENCE_STRONG,
        track_iou_min: float = IDENTITY_TRACK_IOU_MIN,
    ) -> None:
        self.classroom = classroom_map
        self.student_names = {str(k).strip(): str(v).strip() for k, v in (student_names or {}).items()}
        self.confirm_frames = max(1, int(confirm_frames))
        self.grace_seconds = max(0.2, float(grace_seconds))
        self.threshold = float(threshold)
        self.strong_confidence = float(strong_confidence)
        self.track_iou_min = float(track_iou_min)
        self._states: dict[int, IdentityInfo] = {}

    # --------------------------------------------------------------- helpers
    def _student_name(self, student_id: str) -> str:
        return self.student_names.get(student_id, student_id)

    def _seat_for_person(self, person: PersonPose, frame_shape: tuple[int, ...]) -> Optional[Any]:
        frame_h = int(frame_shape[0]) if len(frame_shape) >= 1 else 1
        frame_w = int(frame_shape[1]) if len(frame_shape) >= 2 else 1
        nx, ny = person.center_norm(frame_w, frame_h)
        seat = self.classroom.seat_at(nx, ny)
        if seat is None:
            seat = self.classroom.nearest_seat(nx, ny, max_distance=0.025)
        return seat

    @staticmethod
    def _link_face_to_person(
        face: FaceMatch, people: list[PersonPose]
    ) -> Optional[PersonPose]:
        """Return the body that contains the face centre, or the closest head area."""
        if not people:
            return None
        cx, cy = face.center
        containing: list[PersonPose] = []
        for person in people:
            x1, y1, x2, y2 = person.bbox
            margin_x = person.bbox_width * 0.05
            if x1 - margin_x <= cx <= x2 + margin_x and y1 <= cy <= y2:
                containing.append(person)
        if containing:
            containing.sort(key=lambda p: p.bbox_width * p.bbox_height)
            return containing[0]
        # Fallback: nearest head/box top area if the face is just outside a box.
        best: Optional[PersonPose] = None
        best_distance = float("inf")
        for person in people:
            x1, y1, x2, y2 = person.bbox
            head_x = (x1 + x2) / 2.0
            head_y = y1 + person.bbox_height * 0.20
            distance = ((cx - head_x) ** 2 + (cy - head_y) ** 2) ** 0.5
            if distance < max(30.0, person.bbox_width * 0.45) and distance < best_distance:
                best, best_distance = person, distance
        return best

    def _clear_identity(self, state: IdentityInfo, status: str, note: str) -> None:
        state.student_id = ""
        state.student_name = ""
        state.confirmed_frames = 0
        state.confidence = 0.0
        state.source = "none"
        state.status = status
        state.note = note

    def _check_seat_conflict(self, state: IdentityInfo) -> None:
        if state.status == "recognized" and state.seat_student_id:
            if state.seat_student_id.lower() != state.student_id.lower():
                conflicting = f"{state.student_id} ({self._student_name(state.student_id)})"
                seat_student = f"{state.seat_student_id} ({self._student_name(state.seat_student_id)})"
                self._clear_identity(
                    state,
                    "conflict",
                    f"Face match {conflicting} disagrees with seat {state.seat_id or '?'} "
                    f"assigned to {seat_student}. Teacher confirmation needed.",
                )

    # ---------------------------------------------------------------- update
    def update(
        self,
        now: float,
        people: list[PersonPose],
        face_matches: Optional[list[FaceMatch]] = None,
        frame_shape: tuple[int, ...] = (480, 640, 3),
        process_faces: bool = True,
    ) -> dict[int, IdentityInfo]:
        active_ids = {person.track_id for person in people}

        # 1. Remove tracks that left the frame beyond the grace time.
        stale = [
            tid for tid, state in self._states.items()
            if tid not in active_ids and now - state.last_seen > self.grace_seconds
        ]
        for tid in stale:
            self._states.pop(tid, None)

        # 2. Update seats, continuity, and clear stale identities.
        for person in people:
            state = self._states.get(person.track_id)
            if state is None:
                state = IdentityInfo(track_id=person.track_id)
                self._states[person.track_id] = state
            # Tracking continuity: a sudden box jump on the same ID breaks trust.
            if state.last_bbox is not None and person.bbox_iou(state.last_bbox) < self.track_iou_min:
                if state.status == "recognized":
                    self._clear_identity(
                        state,
                        "uncertain",
                        "Body tracking jumped; previous identity cleared until a new face confirmation.",
                    )
                state.confirmed_frames = 0
                state.pending_student_id = ""
                state.pending_count = 0
            state.last_seen = now
            state.last_bbox = person.bbox

            seat = self._seat_for_person(person, frame_shape)
            state.seat_id = seat.seat_id if seat else ""
            state.seat_label = seat.label if seat else ""
            assignment = self.classroom.assignment_for_seat(seat.seat_id) if seat else None
            state.seat_student_id = str(assignment.get("student_id", "")) if assignment else ""
            state.seat_student_name = str(assignment.get("name", "")) if assignment else ""
            self._check_seat_conflict(state)

        # 3. Link face matches to bodies and confirm identities.
        if process_faces and face_matches:
            best_face_for_track: dict[int, FaceMatch] = {}
            for face in face_matches:
                person = self._link_face_to_person(face, people)
                if person is None or not face.matched or not face.student_id:
                    continue
                existing = best_face_for_track.get(person.track_id)
                if existing is None or face.distance < existing.distance:
                    best_face_for_track[person.track_id] = face

            for person in people:
                state = self._states[person.track_id]
                face = best_face_for_track.get(person.track_id)
                if face is None and process_faces:
                    # A fresh face pass with no match: do not confirm anything new.
                    if state.status in ("unidentified", "uncertain", "conflict"):
                        state.pending_student_id = ""
                        state.pending_count = 0
                    continue
                if face is None or not face.student_id:
                    continue
                matched_id = face.student_id
                confirmed_now = False
                if state.pending_student_id == matched_id:
                    state.pending_count += 1
                else:
                    state.pending_student_id = matched_id
                    state.pending_count = 1
                required = self.confirm_frames
                if state.status == "conflict":
                    # After a conflict, demand a longer consistent streak before any change.
                    required = self.confirm_frames * 2 + 1
                strong = face.confidence >= self.strong_confidence and face.distance <= self.threshold * 0.6
                if state.pending_count >= required or (strong and state.pending_count >= 1 and state.status != "conflict"):
                    confirmed_now = True

                if not confirmed_now:
                    if state.status == "unidentified":
                        state.note = "Face seen but match is not yet consistent enough."
                    continue

                name = self._student_name(matched_id)
                if state.status == "recognized" and state.student_id:
                    if state.student_id.lower() == matched_id.lower():
                        # Same student: refresh confidence, no change.
                        state.confidence = round(max(state.confidence, face.confidence), 3)
                        state.distance = round(face.distance, 4)
                        state.note = ""
                    else:
                        previous = f"{state.student_id} ({state.student_name})"
                        self._clear_identity(
                            state,
                            "conflict",
                            f"Face match changed from {previous} to {matched_id} ({name}). "
                            "Teacher confirmation needed.",
                        )
                        state.pending_student_id = matched_id
                        state.pending_count = 0
                    continue

                if state.status == "conflict":
                    # Long consistent streak: accept the new face match but keep the
                    # conflict note out of the identity; seat conflict check still applies.
                    state.status = "recognized"
                    state.student_id = matched_id
                    state.student_name = name
                    state.confidence = round(face.confidence, 3)
                    state.distance = round(face.distance, 4)
                    state.confirmed_frames = state.pending_count
                    state.source = "face"
                    state.note = ""
                else:
                    state.status = "recognized"
                    state.student_id = matched_id
                    state.student_name = name
                    state.confidence = round(face.confidence, 3)
                    state.distance = round(face.distance, 4)
                    state.confirmed_frames = state.pending_count
                    state.source = "face"
                    state.note = ""
                state.confirmed_frames = max(state.confirmed_frames, state.pending_count)
                self._check_seat_conflict(state)
                if state.status == "conflict":
                    state.conflict_count += 1

        return self.state_for_active(now)

    def state_for_active(self, now: float) -> dict[int, IdentityInfo]:
        return {
            tid: state for tid, state in self._states.items()
            if now - state.last_seen <= 1.5
        }

    def get(self, track_id: int) -> Optional[IdentityInfo]:
        return self._states.get(track_id)

    def reset(self) -> None:
        self._states.clear()
