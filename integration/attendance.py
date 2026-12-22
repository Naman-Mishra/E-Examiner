"""Read-only access to Attendify's student records.

Two attendance sources are supported without changing the original files:

* The existing attendance application's SQLite file (``attendance.db``) with
  ``students`` and ``attendance`` tables (the format found on this computer).
* Excel/CSV attendance sheets with name, roll number and attendance columns.

The original attendance files are always opened read-only. This module never
writes to them.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date as date_cls
from pathlib import Path
from typing import Any, Optional

import config


@dataclass
class StudentRecord:
    """One student from the attendance source."""

    student_id: str
    name: str
    attendance_status: str = "Not available"
    seat_number: str = ""

    @property
    def present(self) -> bool:
        return self.attendance_status.strip().lower().startswith("present")

    def to_dict(self) -> dict[str, str]:
        return {
            "student_id": self.student_id,
            "name": self.name,
            "attendance_status": self.attendance_status,
            "seat_number": self.seat_number,
        }


@dataclass
class AttendanceSnapshot:
    """All student records and attendance status read from one source."""

    source_path: str = ""
    kind: str = "missing"          # sqlite, excel, csv, missing, unsupported
    error: str = ""
    attendance_date: str = ""
    students: list[StudentRecord] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return not self.error and bool(self.students)

    @property
    def total_count(self) -> int:
        return len(self.students)

    @property
    def present_count(self) -> int:
        return sum(1 for student in self.students if student.present)

    def get(self, student_id: str) -> Optional[StudentRecord]:
        key = str(student_id or "").strip().lower()
        for student in self.students:
            if student.student_id.strip().lower() == key:
                return student
        return None

    def summary_text(self) -> str:
        if self.error:
            return self.error
        return (
            f"{self.total_count} student(s) · {self.present_count} marked present"
            f" · source: {self.kind.upper() if self.kind != 'sqlite' else 'Attendify SQLite'}"
        )


# Column name candidates for Excel/CSV attendance sheets (normalised).
_ID_COLUMNS = (
    "studentid", "student id", "rollno", "roll no", "rollnumber", "roll number",
    "roll", "id", "rollno.", "student_id", "enrollmentno", "enrollment number",
)
_NAME_COLUMNS = ("name", "studentname", "student name", "fullname", "full name", "student")
_STATUS_COLUMNS = (
    "attendance", "attendancestatus", "attendance status", "status", "present",
    "present/absent", "attendence",
)
_SEAT_COLUMNS = ("seat", "seatno", "seat no", "seat number", "seatnumber", "seat_number")


def _norm_column(name: Any) -> str:
    return " ".join(str(name or "").strip().lower().replace("_", " ").split())


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    normalised = {_norm_column(column): column for column in columns}
    for candidate in candidates:
        key = _norm_column(candidate)
        if key in normalised:
            return normalised[key]
    for norm, original in normalised.items():
        for candidate in candidates:
            key = _norm_column(candidate)
            if key and (key in norm or norm in key):
                return original
    return None


def normalise_attendance_status(value: Any) -> str:
    """Convert common attendance cell values into Present / Absent / Not marked."""
    if value is None:
        return "Not marked"
    if isinstance(value, bool):
        return "Present" if value else "Absent"
    if isinstance(value, (int, float)):
        try:
            if value != value:  # NaN
                return "Not marked"
        except TypeError:
            pass
        return "Present" if float(value) >= 1 else "Absent"
    text = str(value).strip()
    if not text:
        return "Not marked"
    lowered = text.lower()
    if lowered in ("present", "p", "yes", "y", "1", "true", "attended", "in"):
        return "Present"
    if lowered in ("absent", "a", "no", "n", "0", "false", "not present", "out"):
        return "Absent"
    if "present" in lowered and "not" not in lowered and "absent" not in lowered:
        return "Present"
    if "absent" in lowered:
        return "Absent"
    return text[:40]


def resolve_attendance_path(configured: str = "") -> Path:
    """Return the attendance source path from settings, env var, or the default."""
    text = str(configured or "").strip()
    if not text:
        text = str(getattr(config, "ATTENDANCE_SOURCE_OVERRIDE", "") or "").strip()
    if not text:
        text = str(__import__("os").environ.get("SEM_ATTENDANCE_SOURCE", "") or "").strip()
    if text:
        return Path(text).expanduser()
    return Path(config.ATTENDANCE_DB_PATH)


def _read_sqlite(path: Path, date_text: str) -> AttendanceSnapshot:
    snapshot = AttendanceSnapshot(source_path=str(path), kind="sqlite", attendance_date=date_text)
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    except Exception as exc:
        snapshot.error = f"Could not open attendance database: {exc}"
        return snapshot
    try:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "students" not in tables:
            snapshot.error = "The selected database does not have an attendance 'students' table."
            return snapshot
        columns = {row[1] for row in conn.execute("PRAGMA table_info(students)")}
        id_col = "student_id" if "student_id" in columns else ("roll_number" if "roll_number" in columns else "id")
        name_col = "name" if "name" in columns else "student_name"
        try:
            rows = conn.execute(
                f"SELECT {id_col} AS student_id, {name_col} AS name FROM students ORDER BY {id_col}"
            ).fetchall()
        except sqlite3.Error as exc:
            snapshot.error = f"Could not read student records: {exc}"
            return snapshot

        present_ids: set[str] = set()
        if "attendance" in tables:
            att_columns = {row[1] for row in conn.execute("PRAGMA table_info(attendance)")}
            if {"student_fk", "date"} <= att_columns:
                try:
                    if "student_id" in att_columns:
                        present_rows = conn.execute(
                            "SELECT student_id FROM attendance WHERE date = ?", (date_text,)
                        ).fetchall()
                        present_ids = {str(r[0]).strip().lower() for r in present_rows if r[0] is not None}
                    else:
                        present_rows = conn.execute(
                            """
                            SELECT s.student_id AS sid
                            FROM attendance a JOIN students s ON s.id = a.student_fk
                            WHERE a.date = ?
                            """,
                            (date_text,),
                        ).fetchall()
                        present_ids = {str(r["sid"]).strip().lower() for r in present_rows}
                except sqlite3.Error:
                    present_ids = set()

        for row in rows:
            sid = str(row["student_id"] or "").strip()
            if not sid:
                continue
            status = (
                f"Present on {date_text}" if sid.lower() in present_ids else f"Not marked on {date_text}"
            )
            snapshot.students.append(
                StudentRecord(student_id=sid, name=str(row["name"] or "").strip(), attendance_status=status)
            )
        if not snapshot.students:
            snapshot.error = "Attendify has no student records yet."
        return snapshot
    except sqlite3.Error as exc:
        snapshot.error = f"Could not read the attendance database: {exc}"
        return snapshot
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _read_table(path: Path, kind: str, date_text: str) -> AttendanceSnapshot:
    snapshot = AttendanceSnapshot(source_path=str(path), kind=kind, attendance_date=date_text)
    try:
        import pandas as pd

        if kind == "csv":
            frame = pd.read_csv(path, dtype=str)
        else:
            frame = pd.read_excel(path, dtype=str)
    except Exception as exc:
        snapshot.error = f"Could not read attendance sheet: {exc}"
        return snapshot
    if frame is None or frame.empty:
        snapshot.error = "The attendance sheet has no student rows."
        return snapshot
    columns = [str(c) for c in frame.columns]
    id_col = _find_column(columns, _ID_COLUMNS)
    name_col = _find_column(columns, _NAME_COLUMNS)
    status_col = _find_column(columns, _STATUS_COLUMNS)
    seat_col = _find_column(columns, _SEAT_COLUMNS)
    if not id_col or not name_col:
        snapshot.error = (
            "Attendance sheet needs a student name column and a roll number / student ID column. "
            f"Found columns: {', '.join(columns)}"
        )
        return snapshot
    for _, row in frame.iterrows():
        sid = str(row.get(id_col, "") or "").strip()
        name = str(row.get(name_col, "") or "").strip()
        if not sid or not name or sid.lower() == "nan" or name.lower() == "nan":
            continue
        if sid.endswith(".0"):
            sid = sid[:-2]
        status = normalise_attendance_status(row.get(status_col)) if status_col else "Not marked"
        seat = ""
        if seat_col:
            raw_seat = row.get(seat_col)
            if raw_seat is not None and str(raw_seat).strip().lower() not in ("nan", ""):
                seat = str(raw_seat).strip()
        snapshot.students.append(
            StudentRecord(student_id=sid, name=name, attendance_status=status, seat_number=seat)
        )
    if not snapshot.students:
        snapshot.error = "No usable student rows were found in the attendance sheet."
    return snapshot


def load_attendance_snapshot(
    source: str | Path = "",
    date: Optional[str] = None,
) -> AttendanceSnapshot:
    """Load students and attendance status from SQLite, Excel, or CSV (read-only)."""
    date_text = date or date_cls.today().isoformat()
    path = Path(source) if str(source or "").strip() else resolve_attendance_path()
    if not path.exists():
        return AttendanceSnapshot(
            source_path=str(path),
            kind="missing",
            attendance_date=date_text,
            error=(
                f"Attendance source not found: {path}. Choose your attendance file in Settings "
                "(attendance.db, Excel, or CSV)."
            ),
        )
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls", ".xlsm"):
        return _read_table(path, "excel", date_text)
    if suffix == ".csv":
        return _read_table(path, "csv", date_text)
    if suffix in (".db", ".sqlite", ".sqlite3", ""):
        return _read_sqlite(path, date_text)
    return AttendanceSnapshot(
        source_path=str(path),
        kind="unsupported",
        attendance_date=date_text,
        error=f"Unsupported attendance file type: {suffix or 'unknown'}",
    )
