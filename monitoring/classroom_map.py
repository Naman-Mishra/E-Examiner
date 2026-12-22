"""Configurable classroom seating chart: seat regions and student assignments.

Seat regions are normalised rectangles (0..1) in the camera frame. The chart is
stored in ``data/classroom_map.json``. Assignments are refreshed from the
attendance source, but the saved names are kept so a chart still loads if the
attendance file is temporarily unavailable.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import config


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return round(max(0.0, min(1.0, number)), 4)


@dataclass
class SeatRegion:
    seat_id: str
    label: str
    row: int
    col: int
    x1: float
    y1: float
    x2: float
    y2: float

    def contains(self, nx: float, ny: float) -> bool:
        return self.x1 <= nx <= self.x2 and self.y1 <= ny <= self.y2

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def distance_to(self, nx: float, ny: float) -> float:
        cx, cy = self.center
        return ((nx - cx) ** 2 + (ny - cy) ** 2) ** 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Optional["SeatRegion"]:
        try:
            seat = cls(
                seat_id=str(data.get("seat_id") or "").strip(),
                label=str(data.get("label") or "").strip(),
                row=int(data.get("row", 0)),
                col=int(data.get("col", 0)),
                x1=_clamp01(data.get("x1")),
                y1=_clamp01(data.get("y1")),
                x2=_clamp01(data.get("x2")),
                y2=_clamp01(data.get("y2")),
            )
        except (TypeError, ValueError):
            return None
        if not seat.seat_id or seat.x2 <= seat.x1 or seat.y2 <= seat.y1:
            return None
        if not seat.label:
            seat.label = seat.seat_id
        return seat


class ClassroomMap:
    """Class name and optional seat layout for one classroom camera."""

    def __init__(self) -> None:
        self.class_name: str = ""
        self.seats: list[SeatRegion] = []
        self.assignments: dict[str, dict[str, str]] = {}

    # ----------------------------------------------------------------- layout
    def generate_grid(
        self,
        rows: int,
        cols: int,
        margins: tuple[float, float, float, float] = (0.015, 0.04, 0.015, 0.03),
    ) -> None:
        """Replace the layout with a rows x cols grid of seat regions.

        ``margins`` are (left, top, right, bottom) as fractions of the frame.
        Existing assignments are kept only for seat IDs that still exist.
        """
        rows = max(1, min(12, int(rows)))
        cols = max(1, min(12, int(cols)))
        left, top, right, bottom = margins
        width = max(0.05, 1.0 - left - right)
        height = max(0.05, 1.0 - top - bottom)
        cell_w = width / cols
        cell_h = height / rows
        gap_x = min(cell_w * 0.05, 0.01)
        gap_y = min(cell_h * 0.05, 0.01)
        seats: list[SeatRegion] = []
        for row in range(1, rows + 1):
            for col in range(1, cols + 1):
                x1 = left + (col - 1) * cell_w + gap_x
                y1 = top + (row - 1) * cell_h + gap_y
                x2 = left + col * cell_w - gap_x
                y2 = top + row * cell_h - gap_y
                seats.append(
                    SeatRegion(
                        seat_id=f"R{row}C{col}",
                        label=f"Row {row}, Seat {col}",
                        row=row,
                        col=col,
                        x1=round(x1, 4),
                        y1=round(y1, 4),
                        x2=round(x2, 4),
                        y2=round(y2, 4),
                    )
                )
        self.seats = seats
        valid_ids = {seat.seat_id for seat in seats}
        self.assignments = {k: v for k, v in self.assignments.items() if k in valid_ids}

    # ------------------------------------------------------------------ seats
    @property
    def seat_ids(self) -> list[str]:
        return [seat.seat_id for seat in self.seats]

    def seat(self, seat_id: str) -> Optional[SeatRegion]:
        for seat in self.seats:
            if seat.seat_id == seat_id:
                return seat
        return None

    def seat_label(self, seat_id: str) -> str:
        seat = self.seat(seat_id)
        return seat.label if seat else str(seat_id or "")

    def seat_at(self, nx: float, ny: float) -> Optional[SeatRegion]:
        for seat in self.seats:
            if seat.contains(nx, ny):
                return seat
        return None

    def nearest_seat(
        self, nx: float, ny: float, max_distance: Optional[float] = None
    ) -> Optional[SeatRegion]:
        best: Optional[SeatRegion] = None
        best_distance = float("inf")
        for seat in self.seats:
            distance = seat.distance_to(nx, ny)
            if distance < best_distance:
                best, best_distance = seat, distance
        if best is None:
            return None
        limit = max_distance if max_distance is not None else max(best.width, best.height) * 0.75
        if best_distance <= limit:
            return best
        return None

    # ------------------------------------------------------------ assignments
    def assign(self, seat_id: str, student_id: str, name: str) -> None:
        if self.seat(seat_id) is None:
            raise ValueError(f"Seat {seat_id} does not exist.")
        self.assignments[seat_id] = {"student_id": str(student_id).strip(), "name": str(name).strip()}

    def clear_seat(self, seat_id: str) -> None:
        self.assignments.pop(seat_id, None)

    def clear_assignments(self) -> None:
        self.assignments = {}

    def assignment_for_seat(self, seat_id: str) -> Optional[dict[str, str]]:
        return self.assignments.get(seat_id)

    def student_for_seat(self, seat_id: str) -> Optional[dict[str, str]]:
        return self.assignments.get(seat_id)

    def seat_for_student(self, student_id: str) -> Optional[SeatRegion]:
        key = str(student_id or "").strip().lower()
        for seat_id, assignment in self.assignments.items():
            if str(assignment.get("student_id", "")).strip().lower() == key:
                return self.seat(seat_id)
        return None

    @property
    def assigned_count(self) -> int:
        return sum(1 for seat_id in self.assignments if self.seat(seat_id) is not None)

    # ------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 3,
            "class_name": self.class_name,
            "seats": [seat.to_dict() for seat in self.seats],
            "assignments": {k: dict(v) for k, v in self.assignments.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClassroomMap":
        result = cls()
        if isinstance(data, dict):
            result.class_name = str(data.get("class_name") or "").strip()[:80]
        raw_seats = data.get("seats") if isinstance(data, dict) else None
        if isinstance(raw_seats, list):
            for item in raw_seats:
                if isinstance(item, dict):
                    seat = SeatRegion.from_dict(item)
                    if seat is not None and all(existing.seat_id != seat.seat_id for existing in result.seats):
                        result.seats.append(seat)
        raw_assignments = data.get("assignments") if isinstance(data, dict) else None
        if isinstance(raw_assignments, dict):
            for seat_id, value in raw_assignments.items():
                if result.seat(str(seat_id)) is None or not isinstance(value, dict):
                    continue
                student_id = str(value.get("student_id") or "").strip()
                if not student_id:
                    continue
                result.assignments[str(seat_id)] = {
                    "student_id": student_id,
                    "name": str(value.get("name") or "").strip(),
                }
        return result


def load_classroom_map(path: Path | str | None = None) -> ClassroomMap:
    """Load the saved seating chart. Missing or damaged files return an empty map."""
    map_path = Path(path) if path is not None else Path(config.CLASSROOM_MAP_PATH)
    if not map_path.exists():
        return ClassroomMap()
    try:
        raw = json.loads(map_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return ClassroomMap()
        return ClassroomMap.from_dict(raw)
    except (OSError, ValueError, TypeError):
        return ClassroomMap()


def save_classroom_map(classroom: ClassroomMap, path: Path | str | None = None) -> Path:
    """Save the seating chart atomically and return its path."""
    map_path = Path(path) if path is not None else Path(config.CLASSROOM_MAP_PATH)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = map_path.with_suffix(map_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(classroom.to_dict(), indent=2), encoding="utf-8")
    tmp_path.replace(map_path)
    return map_path
