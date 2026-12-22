"""Central event-monitoring logic for single-student and classroom sessions.

Detectors send a simple ``EventSignal`` for each event category on every processed
frame. Signals can target one subject (a tracking ID, seat, or other key) so a
classroom session keeps separate debounce, cooldown, and review records for each
student. The manager turns these signals into clean, grouped events:

* A signal must stay active for the category's minimum time before an event is logged.
* Short dropouts (below ``clear_seconds``) do not split one event into several.
* After an event ends, a cooldown blocks repeat events of the same category for
  the same subject.
* A continuously active signal is logged exactly once.
* The event stores the student metadata supplied by the signal. Unidentified
  subjects are stored without a student ID and need teacher confirmation.

All events are stored with a review label. Nothing is ever marked as cheating.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from threading import RLock
from typing import Callable, Optional

from config import (
    DEFAULT_EVENT_RULES,
    EVENT_LABELS,
    EVENT_TYPES,
    REVIEW_TEACHER,
    EventRule,
)
from database.database import ISO_FORMAT, Database

SubjectKey = tuple[str, str]   # (event_type, subject)


@dataclass
class EventSignal:
    """One category's raw state for the current frame.

    ``subject`` identity metadata is optional. When omitted, the event uses the
    session's stored student details (legacy single-student behaviour).
    """

    active: bool = False
    confidence: Optional[float] = None
    detail: str = ""
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    seat_number: str = ""
    tracking_id: str = ""
    association_status: str = ""
    review_status: Optional[str] = None


@dataclass
class EventUpdate:
    """What changed in the database after ``EventManager.update``."""

    new_events: list[dict] = field(default_factory=list)
    finalized_events: list[dict] = field(default_factory=list)


@dataclass
class _Episode:
    state: str = "idle"              # idle -> pending -> open -> idle / suppressed
    pending_since: float = 0.0
    first_active: float = 0.0
    last_active: float = 0.0
    gap_started: Optional[float] = None
    first_active_dt: Optional[datetime] = None
    confidence: Optional[float] = None
    detail: str = ""
    event_id: Optional[int] = None
    last_db_update: float = 0.0
    cooldown_until: float = 0.0
    # Subject metadata captured when the episode opens.
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    seat_number: str = ""
    tracking_id: str = ""
    association_status: str = ""
    review_status: Optional[str] = None


class EventManager:
    """Debounce, group, persist, and cooldown monitoring events for one session."""

    def __init__(
        self,
        db: Database,
        session_id: int,
        cooldown_seconds: float = 20.0,
        rules: Optional[dict[str, EventRule]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        update_interval_seconds: float = 1.0,
    ) -> None:
        session = db.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} does not exist.")
        self._db = db
        self.session_id = int(session_id)
        self._session = session
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._rules: dict[str, EventRule] = dict(rules or DEFAULT_EVENT_RULES)
        self._clock = clock or datetime.now
        self._update_interval = max(0.05, float(update_interval_seconds))
        self._episodes: dict[SubjectKey, _Episode] = {}
        self._lock = RLock()
        self._closed = False
        self._events: list[dict] = db.get_events(self.session_id)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _iso(moment: datetime) -> str:
        return moment.strftime(ISO_FORMAT)

    @staticmethod
    def _normalise_confidence(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            return round(max(0.0, min(1.0, float(value))), 3)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _merge_confidence(current: Optional[float], new: Optional[float]) -> Optional[float]:
        if new is None:
            return current
        if current is None:
            return new
        return max(current, new)

    def _episode(self, etype: str, subject: str) -> _Episode:
        key = (etype, subject)
        episode = self._episodes.get(key)
        if episode is None:
            episode = _Episode()
            self._episodes[key] = episode
        return episode

    @staticmethod
    def _group_signals(signals: dict) -> dict[str, dict[str, EventSignal]]:
        """Accept plain ``etype`` keys (legacy) or ``(etype, subject)`` tuple keys."""
        grouped: dict[str, dict[str, EventSignal]] = {}
        for key, signal in (signals or {}).items():
            if not isinstance(signal, EventSignal):
                continue
            if isinstance(key, tuple):
                if len(key) != 2:
                    continue
                etype, subject = str(key[0]), str(key[1])
            else:
                etype, subject = str(key), ""
            if etype not in EVENT_TYPES:
                continue
            grouped.setdefault(subject, {})[etype] = signal
        return grouped

    # ---------------------------------------------------------------- update
    def update(self, signals: dict, now: float) -> EventUpdate:
        """Process one frame worth of signals at monotonic time ``now`` (seconds)."""
        update = EventUpdate()
        grouped = self._group_signals(signals)
        with self._lock:
            if self._closed:
                return update
            # Subjects with existing episodes must still be processed when their
            # signals are omitted, so open events can clear and close correctly.
            subjects = set(grouped.keys())
            for (_, subject), episode in self._episodes.items():
                if episode.state != "idle":
                    subjects.add(subject)
            for subject in subjects:
                subject_signals = grouped.get(subject, {})
                for etype in EVENT_TYPES:
                    episode = self._episode(etype, subject)
                    signal = subject_signals.get(etype) or EventSignal()
                    rule = self._rules[etype]
                    self._process_episode(etype, episode, signal, rule, now, update)
        return update

    def _process_episode(
        self,
        etype: str,
        episode: _Episode,
        signal: EventSignal,
        rule: EventRule,
        now: float,
        update: EventUpdate,
    ) -> None:
        if episode.state == "suppressed":
            # Ignore the rest of this notification episode, including if it
            # stays active past the cooldown. A new episode can start only
            # after the signal has been inactive.
            if not signal.active:
                episode.state = "idle"
            return

        if episode.state == "idle":
            if not signal.active:
                return
            if now < episode.cooldown_until:
                episode.state = "suppressed"
                return
            self._begin_pending(episode, signal, now)
            if now - episode.pending_since + 1e-9 >= rule.min_active_seconds:
                update.new_events.append(self._open_event(etype, episode, now, rule))
            return

        if episode.state == "pending":
            if not signal.active:
                self._reset_episode(episode)
                return
            episode.last_active = now
            episode.confidence = self._merge_confidence(
                episode.confidence, self._normalise_confidence(signal.confidence)
            )
            if signal.detail:
                episode.detail = signal.detail
            if signal.student_id:
                episode.student_id = signal.student_id
                episode.student_name = signal.student_name or signal.student_id
            if signal.seat_number:
                episode.seat_number = signal.seat_number
            if signal.tracking_id:
                episode.tracking_id = signal.tracking_id
            if signal.association_status:
                episode.association_status = signal.association_status
            if signal.review_status:
                episode.review_status = signal.review_status
            if now - episode.pending_since + 1e-9 >= rule.min_active_seconds:
                update.new_events.append(self._open_event(etype, episode, now, rule))
            return

        if episode.state == "open":
            if signal.active:
                episode.last_active = now
                episode.gap_started = None
                episode.confidence = self._merge_confidence(
                    episode.confidence, self._normalise_confidence(signal.confidence)
                )
                if signal.detail:
                    episode.detail = signal.detail
                if now - episode.last_db_update >= self._update_interval:
                    self._update_open_event(episode, now)
            else:
                if episode.gap_started is None:
                    episode.gap_started = now
                if now - episode.gap_started + 1e-9 >= rule.clear_seconds:
                    event = self._finalise_episode(episode, now, ending_session=False)
                    update.finalized_events.append(event)
                    episode.event_id = None
                    episode.cooldown_until = now + self.cooldown_seconds
                    episode.gap_started = None
                    episode.state = "idle"

    def finalize(self, now: float) -> list[dict]:
        """Close the session: finalise open events and discard too-short pending ones."""
        finalized: list[dict] = []
        with self._lock:
            if self._closed:
                return finalized
            for (etype, _subject), episode in self._episodes.items():
                if episode.state == "open":
                    event = self._finalise_episode(episode, now, ending_session=True)
                    finalized.append(event)
                self._reset_episode(episode)
                episode.cooldown_until = now + self.cooldown_seconds
            self._closed = True
        return finalized

    def get_events(self) -> list[dict]:
        """Return a snapshot copy of all events (existing and newly logged)."""
        with self._lock:
            return [dict(event) for event in self._events]

    def get_event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def set_recording_path(self, event_id: int, recording_path: str) -> None:
        """Attach a saved clip path to the cached event (and persist it)."""
        with self._lock:
            try:
                self._db.set_event_recording(int(event_id), str(recording_path))
            except Exception:
                pass
            for event in self._events:
                if event.get("id") == int(event_id):
                    event["recording_path"] = str(recording_path)
                    break

    # -------------------------------------------------------------- internals
    def _begin_pending(self, episode: _Episode, signal: EventSignal, now: float) -> None:
        episode.state = "pending"
        episode.pending_since = now
        episode.first_active = now
        episode.last_active = now
        episode.gap_started = None
        episode.first_active_dt = self._clock()
        episode.confidence = self._normalise_confidence(signal.confidence)
        episode.detail = signal.detail
        episode.event_id = None
        episode.last_db_update = now
        episode.student_id = signal.student_id
        episode.student_name = signal.student_name
        episode.seat_number = signal.seat_number
        episode.tracking_id = signal.tracking_id
        episode.association_status = signal.association_status
        episode.review_status = signal.review_status

    @staticmethod
    def _reset_episode(episode: _Episode) -> None:
        episode.state = "idle"
        episode.pending_since = 0.0
        episode.first_active = 0.0
        episode.last_active = 0.0
        episode.gap_started = None
        episode.first_active_dt = None
        episode.confidence = None
        episode.detail = ""
        episode.event_id = None
        episode.last_db_update = 0.0
        episode.student_id = None
        episode.student_name = None
        episode.seat_number = ""
        episode.tracking_id = ""
        episode.association_status = ""
        episode.review_status = None

    def _open_event(self, etype: str, episode: _Episode, now: float, rule: EventRule) -> dict:
        assert episode.first_active_dt is not None
        timestamp = self._iso(episode.first_active_dt)
        session = self._session
        student_id = episode.student_id if episode.student_id is not None else session["student_id"]
        student_name = episode.student_name if episode.student_name is not None else session["student_name"]
        event = {
            "session_id": self.session_id,
            "student_id": student_id,
            "student_name": student_name,
            "exam_name": session["exam_name"],
            "event_type": etype,
            "event_detail": episode.detail or EVENT_LABELS.get(etype, etype),
            "event_date": timestamp[:10],
            "timestamp": timestamp,
            "end_timestamp": timestamp,
            "duration_seconds": 0.0,
            "confidence": episode.confidence,
            "review_status": episode.review_status or rule.review_status,
            "seat_number": episode.seat_number,
            "tracking_id": episode.tracking_id,
            "recording_path": "",
            "association_status": episode.association_status,
        }
        event_id = self._db.add_event(event)
        event["id"] = event_id
        self._events.append(event)
        episode.event_id = event_id
        episode.state = "open"
        episode.last_db_update = now
        episode.gap_started = None
        return dict(event)

    def _update_open_event(self, episode: _Episode, now: float) -> None:
        if episode.event_id is None or episode.first_active_dt is None:
            return
        end_ref = now if episode.gap_started is None else episode.last_active
        duration = max(0.0, end_ref - episode.first_active)
        end_dt = episode.first_active_dt + timedelta(seconds=duration)
        end_iso = self._iso(end_dt)
        self._db.update_event(
            episode.event_id,
            end_timestamp=end_iso,
            duration_seconds=duration,
            confidence=episode.confidence,
            event_detail=episode.detail or None,
        )
        self._update_cached_event(episode.event_id, end_iso, duration, episode.confidence, episode.detail)
        episode.last_db_update = now

    def _finalise_episode(self, episode: _Episode, now: float, ending_session: bool) -> dict:
        if episode.event_id is None or episode.first_active_dt is None:
            return {}
        if ending_session and episode.gap_started is None:
            end_ref = now
        else:
            end_ref = episode.last_active
        duration = max(0.0, end_ref - episode.first_active)
        end_dt = episode.first_active_dt + timedelta(seconds=duration)
        end_iso = self._iso(end_dt)
        self._db.update_event(
            episode.event_id,
            end_timestamp=end_iso,
            duration_seconds=duration,
            confidence=episode.confidence,
            event_detail=episode.detail or None,
        )
        updated = self._update_cached_event(
            episode.event_id, end_iso, duration, episode.confidence, episode.detail
        )
        return dict(updated)

    def _update_cached_event(
        self,
        event_id: int,
        end_timestamp: str,
        duration: float,
        confidence: Optional[float],
        detail: str,
    ) -> dict:
        for event in self._events:
            if event.get("id") == event_id:
                event["end_timestamp"] = end_timestamp
                event["duration_seconds"] = round(float(duration), 2)
                event["confidence"] = confidence
                if detail:
                    event["event_detail"] = detail
                return event
        return {}
