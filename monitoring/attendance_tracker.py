"""Attendance tracking for the eExaminer attendance and reading phases.

The tracker loads the registered students from the session roster (which comes
read-only from Attendify) and keeps one attendance record per student ID.
Duplicate rows in the roster are merged so a student is never listed twice.

Rules
-----
* A student is marked present automatically only after a confident face match
  (high match quality with a low distance) or after consistent matches on
  several face-detection passes.
* A single weak match marks the student as ``Unconfirmed`` so the teacher can
  check the identity. It never marks the student present.
* The teacher can always confirm or correct a status. Teacher changes are kept
  and are not overwritten by later weak matches.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Optional

from config import ATTENDANCE_CONFIRM_FRAMES, ATTENDANCE_STRONG_CONFIDENCE
from integration.face_identity import FaceMatch

STATUS_PRESENT = "Present"
STATUS_ABSENT = "Absent"
STATUS_UNCONFIRMED = "Unconfirmed"
ATTENDANCE_STATUSES = (STATUS_PRESENT, STATUS_ABSENT, STATUS_UNCONFIRMED)

ISO_FORMAT = "%Y-%m-%d %H:%M:%S"


def _stamp(now: Optional[float] = None) -> str:
    if now is None:
        return datetime.now().strftime(ISO_FORMAT)
    return datetime.now().strftime(ISO_FORMAT)


@dataclass
class AttendanceEntry:
    """One student's attendance record for the current examination."""

    student_id: str
    name: str
    seat_id: str = ""
    seat_label: str = ""
    status: str = STATUS_ABSENT
    source: str = "Roster"
    confidence: Optional[float] = None
    distance: Optional[float] = None
    confirmed_frames: int = 0
    last_seen: str = ""
    note: str = ""

    @property
    def key(self) -> str:
        return self.student_id.strip().lower()

    def to_dict(self) -> dict[str, Any]:
        return {
            "student_id": self.student_id,
            "name": self.name,
            "seat_id": self.seat_id,
            "seat_label": self.seat_label,
            "status": self.status,
            "source": self.source,
            "confidence": self.confidence,
            "distance": self.distance,
            "confirmed_frames": self.confirmed_frames,
            "last_seen": self.last_seen,
            "note": self.note,
        }


class AttendanceTracker:
    """Keeps a duplicate-safe attendance roster and update rules."""

    def __init__(
        self,
        roster: Iterable[dict[str, Any]] | None = None,
        threshold: float = 0.40,
        strong_confidence: float = ATTENDANCE_STRONG_CONFIDENCE,
        distance_ratio: float = 0.6,
        confirm_frames: int = ATTENDANCE_CONFIRM_FRAMES,
    ) -> None:
        self.threshold = max(0.01, float(threshold))
        self.strong_confidence = max(0.0, min(1.0, float(strong_confidence)))
        self.distance_ratio = max(0.05, min(1.0, float(distance_ratio)))
        self.confirm_frames = max(1, int(confirm_frames))
        self._entries: dict[str, AttendanceEntry] = {}
        self._order: list[str] = []
        self._pending: dict[str, int] = {}
        self.last_unknown_faces = 0
        self._load_roster(roster or [])

    # ------------------------------------------------------------------ roster
    def _load_roster(self, roster: Iterable[dict[str, Any]]) -> None:
        for item in roster:
            if not isinstance(item, dict):
                continue
            student_id = str(item.get("student_id") or "").strip()
            if not student_id:
                continue
            key = student_id.lower()
            seat_id = str(item.get("seat_id") or "").strip()
            seat_label = str(item.get("seat_label") or "").strip()
            existing = self._entries.get(key)
            if existing is not None:
                # Duplicate roster row: merge missing seat data only.
                if not existing.seat_id and seat_id:
                    existing.seat_id = seat_id
                    existing.seat_label = seat_label
                if not existing.name:
                    existing.name = str(item.get("name") or student_id).strip()
                continue
            name = str(item.get("name") or student_id).strip()
            initial = str(item.get("attendance_status") or "").strip()
            if initial.lower().startswith("present"):
                status = STATUS_PRESENT
                source = "Attendify record"
            else:
                status = STATUS_ABSENT
                source = "Roster"
            entry = AttendanceEntry(
                student_id=student_id,
                name=name,
                seat_id=seat_id,
                seat_label=seat_label,
                status=status,
                source=source,
            )
            self._entries[key] = entry
            self._order.append(key)
            self._pending[key] = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _get(self, student_id: str) -> Optional[AttendanceEntry]:
        return self._entries.get(str(student_id or "").strip().lower())

    # ------------------------------------------------------------------ faces
    def observe_faces(self, now: float, faces: Optional[Iterable[FaceMatch]] = None) -> dict[str, Any]:
        """Apply one face-detection pass and return the updated snapshot."""
        matched_keys: set[str] = set()
        unknown = 0
        for face in faces or []:
            if face is None or not getattr(face, "matched", False) or not getattr(face, "student_id", None):
                unknown += 1
                continue
            entry = self._get(str(face.student_id))
            if entry is None:
                unknown += 1
                continue
            key = entry.key
            matched_keys.add(key)
            confidence = round(float(face.confidence or 0.0), 3)
            distance = round(float(face.distance or 0.0), 4)
            if entry.status == STATUS_PRESENT and entry.source not in ("Teacher confirmation",):
                # Already present: keep the best visible match data fresh.
                entry.last_seen = _stamp(now)
                entry.confidence = max(float(entry.confidence or 0.0), confidence)
                continue
            if entry.source == "Teacher confirmation" and entry.status == STATUS_PRESENT:
                entry.last_seen = _stamp(now)
                continue
            self._pending[key] = self._pending.get(key, 0) + 1
            count = self._pending[key]
            strong = (
                confidence >= self.strong_confidence
                and distance <= self.threshold * self.distance_ratio
            )
            if strong or count >= self.confirm_frames:
                entry.status = STATUS_PRESENT
                entry.source = "Face recognition"
                entry.confidence = confidence
                entry.distance = distance
                entry.confirmed_frames = count
                entry.last_seen = _stamp(now)
                entry.note = (
                    "Auto-confirmed by a confident face match."
                    if strong
                    else f"Auto-confirmed after {count} consistent face matches."
                )
            else:
                entry.status = STATUS_UNCONFIRMED
                entry.source = "Face recognition (weak)"
                entry.confidence = confidence
                entry.distance = distance
                entry.confirmed_frames = count
                entry.last_seen = _stamp(now)
                entry.note = (
                    "Possible face match is not strong enough for automatic attendance. "
                    "Teacher confirmation needed."
                )
        for key, entry in self._entries.items():
            if key not in matched_keys:
                self._pending[key] = 0
        self.last_unknown_faces = unknown
        return self.snapshot()

    # ---------------------------------------------------------------- teacher
    def set_status(self, student_id: str, status: str, source: str, note: str = "") -> bool:
        """Set one student's status (teacher confirmation or correction)."""
        if status not in ATTENDANCE_STATUSES:
            raise ValueError(f"Unknown attendance status: {status}")
        entry = self._get(student_id)
        if entry is None:
            return False
        entry.status = status
        entry.source = source
        entry.note = note
        self._pending[entry.key] = 0
        if status != STATUS_PRESENT:
            entry.confirmed_frames = 0
        return True

    def mark_present(self, student_id: str, source: str = "Teacher confirmation") -> bool:
        return self.set_status(student_id, STATUS_PRESENT, source, "Marked present by the teacher.")

    def mark_absent(self, student_id: str, source: str = "Teacher correction") -> bool:
        return self.set_status(student_id, STATUS_ABSENT, source, "Marked absent by the teacher.")

    def confirm(self, student_id: str) -> bool:
        return self.mark_present(student_id)

    # --------------------------------------------------------------- snapshots
    def entries(self) -> list[dict[str, Any]]:
        return [self._entries[key].to_dict() for key in self._order if key in self._entries]

    def counts(self) -> dict[str, int]:
        present = absent = unconfirmed = 0
        for key in self._order:
            entry = self._entries[key]
            if entry.status == STATUS_PRESENT:
                present += 1
            elif entry.status == STATUS_UNCONFIRMED:
                unconfirmed += 1
            else:
                absent += 1
        return {
            "registered": len(self._order),
            "present": present,
            "absent": absent,
            "unconfirmed": unconfirmed,
        }

    def seat_occupancy(self) -> dict[str, int]:
        assigned = 0
        occupied = 0
        for key in self._order:
            entry = self._entries[key]
            if entry.seat_id:
                assigned += 1
                if entry.status == STATUS_PRESENT:
                    occupied += 1
        return {"assigned": assigned, "occupied": occupied}

    def summary_text(self) -> str:
        counts = self.counts()
        return (
            f"{counts['present']} present of {counts['registered']} registered"
            f" · {counts['unconfirmed']} unconfirmed · {counts['absent']} absent"
        )

    def snapshot(self) -> dict[str, Any]:
        entries = self.entries()
        counts = self.counts()
        occupancy = self.seat_occupancy()
        return {
            "entries": entries,
            "roster": entries,
            "counts": counts,
            "seat_occupancy": occupancy,
            "summary": self.summary_text(),
            "unknown_faces": self.last_unknown_faces,
        }
