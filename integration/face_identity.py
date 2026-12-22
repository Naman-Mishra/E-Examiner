"""Reuse Attendify's InsightFace recognition and enrolled embeddings.

Attendify (``recognizer.py`` and ``attendance.db``) is the single source of
enrolled face embeddings. This module reads the embeddings read-only and imports
the existing ``FaceEngine`` and ``match_embedding`` implementation from Attendify
instead of building a second recognition system.

No face templates are written to reports, copied, or shown in the GUI.
"""
from __future__ import annotations

import importlib.util
import logging
import sqlite3
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

import config
from integration.attendance import resolve_attendance_path

logger = logging.getLogger(__name__)

_RECOGNIZER_LOCK = threading.Lock()
_RECOGNIZER_CACHE: dict[str, Any] = {}


@dataclass
class FaceGallery:
    """Enrolled face embeddings and their student IDs (never shown in reports)."""

    embeddings: Optional[np.ndarray] = None
    labels: list[str] = field(default_factory=list)
    student_fks: list[int] = field(default_factory=list)
    error: str = ""

    @property
    def count(self) -> int:
        return len(self.labels)

    @property
    def available(self) -> bool:
        return self.embeddings is not None and self.count > 0 and not self.error


@dataclass
class FaceMatch:
    """One detected face and its best match in the enrolled gallery."""

    bbox: tuple[int, int, int, int]        # x1, y1, x2, y2 in frame pixels
    student_id: Optional[str]
    distance: float
    confidence: float                      # match quality in 0..1
    matched: bool = False

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


def load_attendance_recognizer(recognizer_path: Path | str | None = None) -> tuple[Any, str]:
    """Import the attendance project's existing recognizer module.

    Returns ``(module, error)``. The module exposes ``FaceEngine`` and
    ``match_embedding`` and is imported directly from the attendance folder.
    """
    path = Path(recognizer_path) if recognizer_path else Path(config.ATTENDANCE_RECOGNIZER_PATH)
    key = str(path.resolve()) if path.exists() else str(path)
    with _RECOGNIZER_LOCK:
        if key in _RECOGNIZER_CACHE:
            cached = _RECOGNIZER_CACHE[key]
            return cached, ""
        if not path.is_file():
            return None, f"Attendance face-recognition file not found: {path}"
        try:
            spec = importlib.util.spec_from_file_location("attendance_recognizer", str(path))
            if spec is None or spec.loader is None:
                return None, "Could not load the attendance recognizer module."
            module = importlib.util.module_from_spec(spec)
            sys.modules["attendance_recognizer"] = module
            spec.loader.exec_module(module)
            _RECOGNIZER_CACHE[key] = module
            return module, ""
        except Exception as exc:
            return None, (
                "The attendance face-recognition engine could not be loaded. "
                f"Install its packages (insightface, onnxruntime) and check the model cache. Details: {exc}"
            )


def load_face_gallery(attendance_db_path: Path | str | None = None) -> FaceGallery:
    """Read enrolled face embeddings from the attendance database (read-only)."""
    if attendance_db_path is None:
        source = resolve_attendance_path()
    else:
        source = Path(attendance_db_path)
    if source.suffix.lower() in (".xlsx", ".xls", ".xlsm", ".csv"):
        # Excel attendance sheets hold names and status only, not biometric templates.
        # Enrolled embeddings stay in Attendify's SQLite database.
        source = Path(config.ATTENDANCE_DB_PATH)
    if not source.exists():
        return FaceGallery(error=f"Attendance face database not found: {source}")
    try:
        uri = source.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    except Exception as exc:
        return FaceGallery(error=f"Could not open the attendance face database: {exc}")
    try:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "face_samples" not in tables or "students" not in tables:
            return FaceGallery(error="The attendance database has no enrolled face samples table.")
        rows = conn.execute(
            """
            SELECT s.id AS fk, s.student_id AS sid, fs.embedding AS emb
            FROM face_samples fs JOIN students s ON s.id = fs.student_fk
            """
        ).fetchall()
        if not rows:
            return FaceGallery(error="No enrolled face samples found in Attendify.")
        embeddings: list[np.ndarray] = []
        labels: list[str] = []
        fks: list[int] = []
        for row in rows:
            raw = row["emb"]
            if not raw:
                continue
            vector = np.frombuffer(raw, dtype=np.float32)
            if vector.size != 512:
                continue
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-6:
                continue
            embeddings.append(vector / norm)
            labels.append(str(row["sid"]))
            fks.append(int(row["fk"]))
        if not embeddings:
            return FaceGallery(error="Enrolled face samples could not be read.")
        return FaceGallery(embeddings=np.stack(embeddings).astype(np.float32), labels=labels, student_fks=fks)
    except sqlite3.Error as exc:
        return FaceGallery(error=f"Could not read enrolled face samples: {exc}")
    finally:
        try:
            conn.close()
        except Exception:
            pass


class FaceIdentityEngine:
    """Detect faces and reuse the attendance recognizer to identify students."""

    def __init__(
        self,
        attendance_source: str | Path = "",
        threshold: float = 0.40,
        det_size: int = config.FACE_DETECTION_SIZE,
        recognizer_path: Path | str | None = None,
        enabled: bool = True,
    ) -> None:
        self.attendance_source = str(attendance_source or "")
        self.threshold = float(threshold)
        self.det_size = int(det_size)
        self.recognizer_path = recognizer_path
        self.enabled = bool(enabled)
        self.available = False
        self.error = ""
        self.gallery_count = 0
        self._module: Any = None
        self._engine: Any = None
        self._embs: Optional[np.ndarray] = None
        self._labels: list[str] = []
        self._fks: list[int] = []
        self._lock = threading.Lock()

    def load(self) -> bool:
        """Load the existing recognizer and the enrolled gallery. Never raises."""
        if not self.enabled:
            self.error = "Face recognition is turned off in Settings."
            return False
        self._module, module_error = load_attendance_recognizer(self.recognizer_path)
        if module_error or self._module is None:
            self.error = module_error or "Attendance recognizer unavailable."
            return False
        if not hasattr(self._module, "FaceEngine") or not hasattr(self._module, "match_embedding"):
            self.error = "The attendance recognizer does not provide FaceEngine and match_embedding."
            return False
        gallery = load_face_gallery(self.attendance_source or None)
        if not gallery.available:
            self.error = gallery.error or "No enrolled face samples are available."
            return False
        try:
            self._engine = self._module.FaceEngine(det_size=(self.det_size, self.det_size))
        except Exception as exc:
            self.error = f"Attendance face engine could not start: {exc}"
            logger.warning("Face engine unavailable: %s", exc)
            self._engine = None
            return False
        self._embs = gallery.embeddings
        self._labels = list(gallery.labels)
        self._fks = list(gallery.student_fks)
        self.gallery_count = gallery.count
        self.available = True
        self.error = ""
        return True

    def detect(self, frame_bgr: np.ndarray) -> list[FaceMatch]:
        """Return face matches for one frame. Never raises."""
        if not self.available or self._engine is None or self._module is None:
            return []
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return []
        try:
            with self._lock:
                faces = self._engine.detect(frame_bgr)
            matches: list[FaceMatch] = []
            for face in faces or []:
                bbox_raw = face.bbox
                x1, y1, x2, y2 = (int(round(float(v))) for v in bbox_raw[:4])
                if x2 <= x1 or y2 <= y1:
                    continue
                try:
                    student_id, distance = self._module.match_embedding(
                        face.normed_embedding,
                        self._embs,
                        self._labels,
                        self._fks,
                        threshold=self.threshold,
                    )
                except Exception:
                    student_id, distance = None, 1.0
                distance = float(distance)
                confidence = float(np.clip(1.0 - distance, 0.0, 1.0))
                matches.append(
                    FaceMatch(
                        bbox=(x1, y1, x2, y2),
                        student_id=student_id,
                        distance=distance,
                        confidence=confidence,
                        matched=student_id is not None,
                    )
                )
            matches.sort(key=lambda item: item.area, reverse=True)
            return matches
        except Exception as exc:
            logger.warning("Face recognition frame error: %s", exc)
            return []
