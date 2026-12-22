"""Multiple-person detection logic based on the face boxes found in a frame."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from detection.face_detection import FaceBox, FaceDetectionResult


@dataclass
class MultipleFaceResult:
    """Result of the multi-face check for one frame."""

    face_count: int = 0
    primary_face: Optional[FaceBox] = None
    extra_faces: list[FaceBox] = field(default_factory=list)
    confidence: Optional[float] = None   # lowest detection score among the extra faces

    @property
    def is_multiple(self) -> bool:
        return bool(self.extra_faces)

    @property
    def extra_count(self) -> int:
        return len(self.extra_faces)


class MultipleFaceDetector:
    """Flags frames that contain more than the allowed number of faces."""

    def __init__(self, max_allowed_faces: int = 1) -> None:
        if max_allowed_faces < 0:
            raise ValueError("max_allowed_faces cannot be negative.")
        self.max_allowed_faces = int(max_allowed_faces)

    def evaluate(self, face_result: FaceDetectionResult) -> MultipleFaceResult:
        faces = list(face_result.faces)
        extra_faces = faces[self.max_allowed_faces:]
        confidence: Optional[float] = None
        if extra_faces:
            confidence = float(min(face.score for face in extra_faces))
        return MultipleFaceResult(
            face_count=len(faces),
            primary_face=faces[0] if faces else None,
            extra_faces=extra_faces,
            confidence=confidence,
        )
