"""Local SQLite storage for students, examination sessions, and monitoring events.

Only structured records are stored here. Camera frames are never written to this
database. Event clips are stored as local files and only their relative paths are
kept in the database.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from config import DATABASE_PATH

ISO_FORMAT = "%Y-%m-%d %H:%M:%S"


def now_iso() -> str:
    return datetime.now().strftime(ISO_FORMAT)


class Database:
    """Small thread-safe wrapper around a local SQLite database file."""

    def __init__(self, db_path: Path | str = DATABASE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._initialize()

    # ------------------------------------------------------------------ setup
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        """Add missing columns to an existing table without touching stored rows."""
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for name, definition in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    exam_name TEXT NOT NULL,
                    exam_date TEXT NOT NULL,
                    planned_duration_minutes INTEGER NOT NULL,
                    started_at TEXT,
                    ended_at TEXT,
                    status TEXT NOT NULL DEFAULT 'initializing',
                    settings_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    exam_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_detail TEXT NOT NULL DEFAULT '',
                    event_date TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    end_timestamp TEXT NOT NULL,
                    duration_seconds REAL NOT NULL DEFAULT 0,
                    confidence REAL,
                    review_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
                CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
                CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
                """
            )
            # Migration for databases created by version 1.x.
            self._ensure_columns(
                conn,
                "sessions",
                {
                    "seat_number": "TEXT NOT NULL DEFAULT ''",
                    "attendance_status": "TEXT NOT NULL DEFAULT ''",
                    "attendance_source": "TEXT NOT NULL DEFAULT ''",
                    "roster_json": "TEXT NOT NULL DEFAULT '[]'",
                    "classroom": "INTEGER NOT NULL DEFAULT 0",
                    "subject": "TEXT NOT NULL DEFAULT ''",
                    "reading_time_minutes": "INTEGER NOT NULL DEFAULT 0",
                    "reading_started_at": "TEXT",
                    "reading_ended_at": "TEXT",
                    "monitoring_started_at": "TEXT",
                },
            )
            self._ensure_columns(
                conn,
                "events",
                {
                    "seat_number": "TEXT NOT NULL DEFAULT ''",
                    "tracking_id": "TEXT NOT NULL DEFAULT ''",
                    "recording_path": "TEXT NOT NULL DEFAULT ''",
                    "association_status": "TEXT NOT NULL DEFAULT ''",
                },
            )
            conn.commit()

    # --------------------------------------------------------------- students
    def upsert_student(self, student_id: str, name: str) -> None:
        student_id = student_id.strip()
        name = name.strip()
        if not student_id or not name:
            raise ValueError("Student ID and name are required.")
        stamp = now_iso()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO students (student_id, name, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    name = excluded.name,
                    updated_at = excluded.updated_at
                """,
                (student_id, name, stamp, stamp),
            )
            conn.commit()

    def get_student(self, student_id: str) -> Optional[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE student_id = ?", (student_id.strip(),)
            ).fetchone()
        return dict(row) if row else None

    # --------------------------------------------------------------- sessions
    def create_session(
        self,
        student_id: str,
        student_name: str,
        exam_name: str,
        planned_duration_minutes: int,
        settings: dict[str, Any] | None = None,
        started_at: str | None = None,
        status: str = "initializing",
        seat_number: str = "",
        attendance_status: str = "",
        attendance_source: str = "",
        roster: list[dict[str, Any]] | None = None,
        classroom: bool = False,
        subject: str = "",
        reading_time_minutes: int = 0,
        exam_date: str | None = None,
    ) -> int:
        created = now_iso()
        date_text = (str(exam_date or "").strip() or (started_at or created)[:10])[:10]
        settings_json = json.dumps(settings or {})
        roster_json = json.dumps(roster or [])
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO sessions (
                    student_id, student_name, exam_name, exam_date,
                    planned_duration_minutes, started_at, ended_at, status,
                    settings_json, created_at, seat_number, attendance_status,
                    attendance_source, roster_json, classroom,
                    subject, reading_time_minutes
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id.strip(),
                    student_name.strip(),
                    exam_name.strip(),
                    date_text,
                    int(planned_duration_minutes),
                    started_at,
                    status,
                    settings_json,
                    created,
                    str(seat_number or ""),
                    str(attendance_status or ""),
                    str(attendance_source or ""),
                    roster_json,
                    1 if classroom else 0,
                    str(subject or "").strip(),
                    max(0, int(reading_time_minutes or 0)),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def mark_session_started(
        self, session_id: int, started_at: str | None = None, status: str = "active"
    ) -> Optional[str]:
        """Record the real start time (when the camera is ready) and set the phase status."""
        stamp = started_at or now_iso()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE sessions
                SET started_at = ?, exam_date = ?, status = ?
                WHERE id = ?
                """,
                (stamp, stamp[:10], str(status or "active"), int(session_id)),
            )
            conn.commit()
        return stamp

    _SESSION_FIELDS = {
        "status",
        "subject",
        "exam_date",
        "reading_time_minutes",
        "reading_started_at",
        "reading_ended_at",
        "monitoring_started_at",
        "roster_json",
        "attendance_status",
        "attendance_source",
    }

    def update_session_fields(self, session_id: int, **fields: Any) -> bool:
        """Update the allowed examination metadata columns for one session."""
        updates: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            if key not in self._SESSION_FIELDS:
                raise ValueError(f"Unknown session field: {key}")
            updates.append(f"{key} = ?")
            values.append(value)
        if not updates:
            return False
        values.append(int(session_id))
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE id = ?", values
            )
            conn.commit()
            return cur.rowcount > 0

    def update_session_roster(
        self,
        session_id: int,
        roster: list[dict[str, Any]],
        attendance_status: str | None = None,
    ) -> bool:
        """Save the current attendance roster and optional attendance summary."""
        fields: dict[str, Any] = {"roster_json": json.dumps(roster or [])}
        if attendance_status is not None:
            fields["attendance_status"] = str(attendance_status)
        return self.update_session_fields(int(session_id), **fields)

    def end_session(self, session_id: int, ended_at: str | None = None, status: str = "completed") -> None:
        stamp = ended_at or now_iso()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?",
                (stamp, status, int(session_id)),
            )
            conn.commit()

    def _decode_session(self, row: sqlite3.Row) -> dict[str, Any]:
        session = dict(row)
        try:
            session["settings"] = json.loads(session.get("settings_json") or "{}")
        except ValueError:
            session["settings"] = {}
        try:
            roster = json.loads(session.get("roster_json") or "[]")
            session["roster"] = roster if isinstance(roster, list) else []
        except ValueError:
            session["roster"] = []
        return session

    def get_session(self, session_id: int) -> Optional[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (int(session_id),)).fetchone()
        if not row:
            return None
        return self._decode_session(row)

    def list_sessions(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM events e WHERE e.session_id = s.id) AS event_count,
                       (SELECT COUNT(*) FROM events e
                         WHERE e.session_id = s.id AND e.review_status = 'Requires Teacher Verification')
                         AS verification_count,
                       (SELECT COUNT(*) FROM events e
                         WHERE e.session_id = s.id AND e.recording_path <> '')
                         AS recording_count
                FROM sessions s
                ORDER BY COALESCE(s.started_at, s.created_at) DESC, s.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [self._decode_session(row) for row in rows]

    def count_sessions(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()
        return int(row["n"]) if row else 0

    # ----------------------------------------------------------------- events
    def add_event(self, event: dict[str, Any]) -> int:
        stamp = now_iso()
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO events (
                    session_id, student_id, student_name, exam_name, event_type,
                    event_detail, event_date, timestamp, end_timestamp,
                    duration_seconds, confidence, review_status, created_at,
                    seat_number, tracking_id, recording_path, association_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(event["session_id"]),
                    event["student_id"],
                    event["student_name"],
                    event["exam_name"],
                    event["event_type"],
                    event.get("event_detail", ""),
                    event["event_date"],
                    event["timestamp"],
                    event.get("end_timestamp") or event["timestamp"],
                    float(event.get("duration_seconds", 0.0)),
                    event.get("confidence"),
                    event["review_status"],
                    stamp,
                    str(event.get("seat_number") or ""),
                    str(event.get("tracking_id") or ""),
                    str(event.get("recording_path") or ""),
                    str(event.get("association_status") or ""),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_event(
        self,
        event_id: int,
        end_timestamp: str,
        duration_seconds: float,
        confidence: float | None = None,
        event_detail: str | None = None,
    ) -> None:
        with self._lock, closing(self._connect()) as conn:
            if event_detail is None:
                conn.execute(
                    """
                    UPDATE events
                    SET end_timestamp = ?, duration_seconds = ?, confidence = ?
                    WHERE id = ?
                    """,
                    (end_timestamp, round(float(duration_seconds), 2), confidence, int(event_id)),
                )
            else:
                conn.execute(
                    """
                    UPDATE events
                    SET end_timestamp = ?, duration_seconds = ?, confidence = ?, event_detail = ?
                    WHERE id = ?
                    """,
                    (
                        end_timestamp,
                        round(float(duration_seconds), 2),
                        confidence,
                        event_detail,
                        int(event_id),
                    ),
                )
            conn.commit()

    def update_event_review_status(self, event_id: int, review_status: str) -> bool:
        """Change the teacher review label of one event. Returns True if a row changed."""
        if review_status not in ("Flagged for Review", "Requires Teacher Verification", "Normal"):
            raise ValueError(f"Unknown review status: {review_status}")
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE events SET review_status = ? WHERE id = ?",
                (review_status, int(event_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def set_event_recording(self, event_id: int, recording_path: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE events SET recording_path = ? WHERE id = ?",
                (str(recording_path or ""), int(event_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def update_event_identity(
        self,
        event_id: int,
        student_id: str,
        student_name: str,
        seat_number: str = "",
        confirmed_by_teacher: bool = True,
    ) -> bool:
        """Manually confirm which student an event belongs to."""
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                UPDATE events
                SET student_id = ?, student_name = ?, seat_number = ?,
                    association_status = ?
                WHERE id = ?
                """,
                (
                    str(student_id).strip(),
                    str(student_name).strip(),
                    str(seat_number or ""),
                    "confirmed_by_teacher" if confirmed_by_teacher else "unconfirmed",
                    int(event_id),
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_event(self, event_id: int) -> Optional[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM events WHERE id = ?", (int(event_id),)).fetchone()
        return dict(row) if row else None

    def get_events(self, session_id: int) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT * FROM events
                WHERE session_id = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (int(session_id),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_event_counts(self, session_id: int) -> dict[str, int]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT event_type, COUNT(*) AS n FROM events WHERE session_id = ? GROUP BY event_type",
                (int(session_id),),
            ).fetchall()
        return {row["event_type"]: int(row["n"]) for row in rows}

    # ---------------------------------------------------------------- health
    def check_connection(self) -> bool:
        try:
            with self._lock, closing(self._connect()) as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False
