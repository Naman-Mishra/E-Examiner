"""Event-based classroom clip recording with a thread-safe rolling frame buffer.

The camera worker pushes frames into a short in-memory rolling buffer. When the
event manager opens a new event, a background writer thread saves the configured
pre-event frames from the buffer, then writes the next post-event frames, and
finally links the clip path to the event row in SQLite.

Recording never runs on the GUI thread, and failures are reported through the
recording status instead of stopping monitoring.
"""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

import config
from config import EVENT_LABELS, RECORDING_FPS_FALLBACK

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")


def resolve_recording_path(stored: str | Path | None) -> Optional[Path]:
    """Resolve a stored clip path (relative to the project folder or absolute)."""
    text = str(stored or "").strip()
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    return (Path(config.BASE_DIR) / path).resolve()


def _safe_part(text: Any, fallback: str, max_length: int = 40) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_length].rstrip("._-") or fallback


def cleanup_expired_recordings(
    recordings_dir: Path | str | None = None,
    retention_days: int = 30,
    now: Optional[float] = None,
) -> list[str]:
    """Delete clips older than the retention period. Returns removed file paths."""
    directory = Path(recordings_dir) if recordings_dir is not None else Path(config.RECORDINGS_DIR)
    if not directory.exists():
        return []
    days = max(1, int(retention_days))
    cutoff = (time.time() if now is None else float(now)) - days * 86400.0
    removed: list[str] = []
    for path in sorted(directory.rglob("*"), reverse=True):
        try:
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed.append(str(path))
            elif path.is_dir():
                try:
                    if not any(path.iterdir()):
                        path.rmdir()
                except OSError:
                    pass
        except OSError:
            continue
    return removed


class RollingFrameBuffer:
    """Thread-safe rolling buffer of recent camera frames."""

    def __init__(self, max_seconds: float = 6.0, max_width: int = config.EVENT_RECORDING_MAX_WIDTH) -> None:
        self.max_seconds = max(1.0, float(max_seconds))
        self.max_width = max(160, int(max_width))
        self._frames: deque[tuple[float, np.ndarray]] = deque()
        self._lock = threading.Lock()

    def _prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        frame = frame_bgr
        height, width = frame.shape[:2]
        if width > self.max_width:
            scale = self.max_width / float(width)
            frame = cv2.resize(
                frame, (self.max_width, max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        return np.ascontiguousarray(frame).copy()

    def push(self, now: float, frame_bgr: np.ndarray) -> np.ndarray:
        """Store a frame and return the buffered (resized) copy."""
        prepared = self._prepare(frame_bgr)
        with self._lock:
            self._frames.append((float(now), prepared))
            cutoff = float(now) - self.max_seconds
            while self._frames and self._frames[0][0] < cutoff:
                self._frames.popleft()
        return prepared

    def snapshot(self, since: float) -> list[np.ndarray]:
        with self._lock:
            return [frame for timestamp, frame in self._frames if timestamp >= since]

    def fps(self) -> float:
        with self._lock:
            timestamps = [timestamp for timestamp, _ in self._frames]
        if len(timestamps) < 2:
            return RECORDING_FPS_FALLBACK
        span = timestamps[-1] - timestamps[0]
        if span <= 0.05:
            return RECORDING_FPS_FALLBACK
        estimate = (len(timestamps) - 1) / span
        return float(max(8.0, min(30.0, estimate)))

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()


@dataclass
class RecordingJob:
    event_id: int
    event_type: str
    label: str
    timestamp: str
    student_id: str
    student_name: str
    seat_number: str
    tracking_id: str
    path: Path
    start_time: float
    end_time: float
    fps: float
    pre_frames: list[np.ndarray] = field(default_factory=list)
    queue: "queue.Queue[Optional[np.ndarray]]" = field(default_factory=queue.Queue)
    status: str = "recording"          # recording, saved, failed
    error: str = ""
    frames_written: int = 0
    closed: bool = False
    thread: Optional[threading.Thread] = None


class EventClipRecorder:
    """Manage rolling buffer, background clip writers, and retention."""

    def __init__(
        self,
        recordings_dir: Path | str | None = None,
        db: Any = None,
        enabled: bool = True,
        pre_seconds: float = 4.0,
        post_seconds: float = 4.0,
        max_width: int = config.EVENT_RECORDING_MAX_WIDTH,
        on_saved: Optional[Callable[[int, str], None]] = None,
        exam_dir: Optional[str] = None,
    ) -> None:
        self.recordings_dir = Path(recordings_dir) if recordings_dir is not None else Path(config.RECORDINGS_DIR)
        self.db = db
        self.enabled = bool(enabled)
        self.pre_seconds = max(0.5, float(pre_seconds))
        self.post_seconds = max(0.5, float(post_seconds))
        self.buffer = RollingFrameBuffer(
            max_seconds=min(self.pre_seconds + 2.0, config.RECORDING_MAX_BUFFER_SECONDS),
            max_width=max_width,
        )
        self.on_saved = on_saved
        self._exam_dir = exam_dir
        self._lock = threading.RLock()
        self._jobs: dict[int, RecordingJob] = {}
        self._recorded: dict[int, str] = {}
        self._statuses: dict[int, dict[str, Any]] = {}
        self._closed = False

    # -------------------------------------------------------------- properties
    def recorded_paths(self) -> dict[int, str]:
        with self._lock:
            return dict(self._recorded)

    def job_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._statuses.values()]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for job in self._jobs.values() if not job.closed)

    # ------------------------------------------------------------------ frames
    def submit_frame(self, now: float, frame_bgr: np.ndarray) -> None:
        """Push one captured frame to the buffer and to all active clip writers."""
        if not self.enabled or frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return
        prepared = self.buffer.push(now, frame_bgr)
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.closed:
                continue
            if now <= job.end_time:
                job.queue.put(prepared)
            else:
                job.queue.put(None)
                job.closed = True
                # Keep the job in ``_jobs`` until its writer thread exits so
                # ``finish_all`` can still wait for the file to be closed and linked.

    # --------------------------------------------------------------- recording
    def _build_path(self, event: dict[str, Any]) -> Path:
        exam_value = event.get("exam_name") or self._exam_dir or "Examination"
        exam_part = _safe_part(exam_value, "Examination", 36)
        student_value = str(event.get("student_id") or "").strip() or "UNIDENTIFIED"
        if event.get("student_id") and event.get("association_status") == "seat_assignment":
            student_value = str(event.get("student_id"))
        student_part = _safe_part(student_value, "UNIDENTIFIED", 28)
        stamp_source = str(event.get("timestamp") or "")
        try:
            stamp = datetime.strptime(stamp_source[:19], "%Y-%m-%d %H:%M:%S").strftime("%Y%m%d-%H%M%S")
        except ValueError:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        event_type = _safe_part(event.get("event_type"), "EVENT", 36)
        extras: list[str] = []
        seat = str(event.get("seat_number") or "").strip()
        track = str(event.get("tracking_id") or "").strip()
        if seat:
            extras.append(f"seat-{_safe_part(seat, 'seat', 16)}")
        if track:
            extras.append(f"track-{_safe_part(track, 'track', 16)}")
        suffix = ("_" + "_".join(extras)) if extras else ""
        folder = self.recordings_dir / exam_part / student_part
        folder.mkdir(parents=True, exist_ok=True)
        base = f"{stamp}_{event_type}{suffix}"
        candidate = folder / f"{base}.mp4"
        counter = 2
        while candidate.exists():
            candidate = folder / f"{base}_{counter}.mp4"
            counter += 1
        return candidate

    def start_event_recording(self, event: dict[str, Any], now: float) -> Optional[RecordingJob]:
        """Start one background clip for a newly opened event. Deduplicated per event ID."""
        if not self.enabled or self._closed:
            return None
        try:
            event_id = int(event.get("id") or 0)
        except (TypeError, ValueError):
            return None
        if event_id <= 0:
            return None
        with self._lock:
            if event_id in self._recorded or event_id in self._jobs:
                return None
        pre_frames = self.buffer.snapshot(now - self.pre_seconds)
        try:
            path = self._build_path(event)
        except Exception as exc:
            logger.warning("Could not prepare recording path: %s", exc)
            self._record_status(event_id, event, "failed", "", f"Could not prepare clip path: {exc}")
            return None
        job = RecordingJob(
            event_id=event_id,
            event_type=str(event.get("event_type") or ""),
            label=EVENT_LABELS.get(str(event.get("event_type") or ""), str(event.get("event_type") or "Event")),
            timestamp=str(event.get("timestamp") or ""),
            student_id=str(event.get("student_id") or ""),
            student_name=str(event.get("student_name") or ""),
            seat_number=str(event.get("seat_number") or ""),
            tracking_id=str(event.get("tracking_id") or ""),
            path=path,
            start_time=float(now),
            end_time=float(now) + self.post_seconds,
            fps=self.buffer.fps(),
            pre_frames=pre_frames,
        )
        with self._lock:
            self._jobs[event_id] = job
            self._statuses[event_id] = {
                "event_id": event_id,
                "event_type": job.event_type,
                "label": job.label,
                "student_name": job.student_name,
                "tracking_id": job.tracking_id,
                "seat_number": job.seat_number,
                "status": "recording",
                "path": "",
                "filename": path.name,
                "error": "",
            }
        thread = threading.Thread(
            target=self._write_job, args=(job,), name=f"clip-writer-{event_id}", daemon=True
        )
        job.thread = thread
        thread.start()
        return job

    def _record_status(
        self, event_id: int, event: dict[str, Any], status: str, path: str, error: str = ""
    ) -> None:
        with self._lock:
            entry = self._statuses.get(event_id, {"event_id": event_id})
            entry.update(
                {
                    "event_id": event_id,
                    "event_type": event.get("event_type", entry.get("event_type", "")),
                    "label": EVENT_LABELS.get(
                        str(event.get("event_type", "")), entry.get("label", "Event")
                    ),
                    "student_name": event.get("student_name", entry.get("student_name", "")),
                    "tracking_id": event.get("tracking_id", entry.get("tracking_id", "")),
                    "seat_number": event.get("seat_number", entry.get("seat_number", "")),
                    "status": status,
                    "path": path,
                    "error": error,
                }
            )
            self._statuses[event_id] = entry

    def _write_job(self, job: RecordingJob) -> None:
        writer: Optional[cv2.VideoWriter] = None
        written = 0
        error = ""
        relative_path = ""
        try:
            first_frame = job.pre_frames[0] if job.pre_frames else None
            if first_frame is None:
                try:
                    item = job.queue.get(timeout=3.0)
                except queue.Empty:
                    item = None
                if isinstance(item, np.ndarray):
                    first_frame = item
                    pending_extra = [item]
                else:
                    pending_extra = []
            else:
                pending_extra = []
            if first_frame is None or getattr(first_frame, "size", 0) == 0:
                raise RuntimeError("No camera frames were available for this clip.")
            height, width = first_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(job.path), fourcc, job.fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("VideoWriter could not open an MP4 file on this computer.")
            for frame in job.pre_frames:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
                written += 1
            for frame in pending_extra:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
                written += 1
            deadline = job.end_time + 4.0
            while True:
                try:
                    item = job.queue.get(timeout=0.25)
                except queue.Empty:
                    if time.monotonic() > deadline:
                        break
                    continue
                if item is None:
                    break
                if getattr(item, "size", 0) == 0:
                    continue
                if item.shape[1] != width or item.shape[0] != height:
                    item = cv2.resize(item, (width, height))
                writer.write(item)
                written += 1
            writer.release()
            writer = None
            if written == 0 or not job.path.is_file() or job.path.stat().st_size == 0:
                raise RuntimeError("The clip file was not written correctly.")
            job.frames_written = written
            try:
                relative_path = str(job.path.resolve().relative_to(Path(config.BASE_DIR).resolve()))
            except ValueError:
                relative_path = str(job.path.resolve())
            job.status = "saved"
            with self._lock:
                self._recorded[job.event_id] = relative_path
                self._record_status(
                    job.event_id,
                    {
                        "event_type": job.event_type,
                        "student_name": job.student_name,
                        "tracking_id": job.tracking_id,
                        "seat_number": job.seat_number,
                    },
                    "saved",
                    relative_path,
                )
            if self.db is not None:
                try:
                    self.db.set_event_recording(job.event_id, relative_path)
                except Exception as exc:
                    logger.warning("Could not link clip to event %s: %s", job.event_id, exc)
            if self.on_saved is not None:
                try:
                    self.on_saved(job.event_id, relative_path)
                except Exception:
                    logger.exception("Recording saved callback failed")
            logger.info("Event clip saved: %s (%d frames)", job.path, written)
        except Exception as exc:
            error = str(exc)
            logger.warning("Clip recording failed for event %s: %s", job.event_id, exc)
            job.status = "failed"
            job.error = error
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            try:
                if job.path.exists() and job.path.stat().st_size == 0:
                    job.path.unlink()
            except OSError:
                pass
            with self._lock:
                self._record_status(
                    job.event_id,
                    {
                        "event_type": job.event_type,
                        "student_name": job.student_name,
                        "tracking_id": job.tracking_id,
                        "seat_number": job.seat_number,
                    },
                    "failed",
                    "",
                    error,
                )
        finally:
            job.status = job.status if job.status != "recording" else "failed"
            job.frames_written = written
            with self._lock:
                self._jobs.pop(job.event_id, None)

    def finish_all(self, timeout: float = 4.0) -> None:
        """Stop accepting frames, let active clips finish, and join writer threads."""
        with self._lock:
            jobs = list(self._jobs.values())
            for job in jobs:
                if not job.closed:
                    job.closed = True
                    job.queue.put(None)
        deadline = time.monotonic() + max(0.1, float(timeout))
        for job in jobs:
            thread = job.thread
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=max(0.05, deadline - time.monotonic()))
        self.buffer.clear()

    def close(self) -> None:
        self._closed = True
        self.finish_all()

    # ------------------------------------------------------------------ status
    def recording_state(self, now: float) -> dict[str, str]:
        if not self.enabled:
            return {
                "level": "neutral",
                "value": "Recording off",
                "detail": "Event clip recording is turned off in Settings.",
            }
        active = self.active_count()
        if active > 0:
            return {
                "level": "alert",
                "value": f"● SAVING CLIP ({active})",
                "detail": "Saving pre-event and post-event footage to local storage...",
            }
        return {
            "level": "warn",
            "value": "● REC BUFFER",
            "detail": (
                f"Rolling in-memory buffer ({self.pre_seconds:.0f} s before + "
                f"{self.post_seconds:.0f} s after an event). A clip saves only for flagged events."
            ),
        }
