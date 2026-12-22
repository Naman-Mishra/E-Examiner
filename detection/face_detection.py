"""Real-time face detection and facial landmark tracking with MediaPipe.

MediaPipe Face Detection finds every face in the frame (this powers both the
single-face check and the multiple-face check). MediaPipe FaceMesh then extracts
468 face landmarks plus 10 iris landmarks for the largest face.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class FaceBox:
    """A detected face in pixel coordinates of the processed frame."""

    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


@dataclass
class FaceDetectionResult:
    """Everything found in one frame."""

    faces: list[FaceBox] = field(default_factory=list)
    landmarks: Optional[np.ndarray] = None   # (478, 3) normalised x, y and relative z
    error: str = ""

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def face_present(self) -> bool:
        return bool(self.faces)

    @property
    def primary_face(self) -> Optional[FaceBox]:
        return self.faces[0] if self.faces else None


class FaceDetector:
    """MediaPipe Face Detection + FaceMesh wrapped in one reusable detector."""

    def __init__(
        self,
        detection_confidence: float = 0.55,
        mesh_confidence: float = 0.50,
        max_faces: int = 5,
        process_width: int = 640,
    ) -> None:
        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover - depends on the local install
            raise RuntimeError(
                "MediaPipe is not available. Install it with: pip install mediapipe"
            ) from exc
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "This MediaPipe version does not provide the Face Mesh API. "
                "Install mediapipe==0.10.21."
            )
        self._mp = mp
        self._process_width = int(process_width)
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=float(detection_confidence)
        )
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=float(mesh_confidence),
            min_tracking_confidence=0.5,
        )
        self._closed = False

    def detect(self, frame_bgr: np.ndarray) -> FaceDetectionResult:
        """Detect faces and landmarks. Never raises for a bad frame; returns ``error``."""
        if self._closed:
            return FaceDetectionResult(error="Face detector is closed.")
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return FaceDetectionResult(error="Empty frame.")

        try:
            height, width = frame_bgr.shape[:2]
            scale = 1.0
            working = frame_bgr
            if width > self._process_width:
                scale = self._process_width / float(width)
                working = cv2.resize(
                    frame_bgr,
                    (self._process_width, max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            detection_result = self._detector.process(rgb)

            faces: list[FaceBox] = []
            detections = detection_result.detections if detection_result else None
            if detections:
                for detection in detections:
                    relative = detection.location_data.relative_bounding_box
                    score = float(detection.score[0]) if detection.score else 0.0
                    x1 = int(round(relative.xmin * width))
                    y1 = int(round(relative.ymin * height))
                    x2 = int(round((relative.xmin + relative.width) * width))
                    y2 = int(round((relative.ymin + relative.height) * height))
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    faces.append(FaceBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1, score=score))
            faces.sort(key=lambda box: box.area, reverse=True)

            landmarks: Optional[np.ndarray] = None
            if faces:
                landmarks = self._extract_landmarks(frame_bgr, faces[0])
            return FaceDetectionResult(faces=faces, landmarks=landmarks)
        except Exception as exc:
            return FaceDetectionResult(error=f"Face detection error: {exc}")

    def _extract_landmarks(self, frame_bgr: np.ndarray, face: FaceBox) -> Optional[np.ndarray]:
        """Run FaceMesh on a padded crop around the largest face."""
        height, width = frame_bgr.shape[:2]
        margin_x = int(face.w * 0.25)
        margin_y = int(face.h * 0.30)
        x1 = max(0, face.x - margin_x)
        y1 = max(0, face.y - margin_y)
        x2 = min(width, face.x2 + margin_x)
        y2 = min(height, face.y2 + margin_y)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return None
        crop_w, crop_h = x2 - x1, y2 - y1
        rgb_crop = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        rgb_crop.flags.writeable = False
        mesh_result = self._mesh.process(rgb_crop)
        if not mesh_result.multi_face_landmarks:
            # A full-frame retry can recover faces close to the image border.
            rgb_full = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            rgb_full.flags.writeable = False
            mesh_result = self._mesh.process(rgb_full)
            if not mesh_result.multi_face_landmarks:
                return None
            landmarks = mesh_result.multi_face_landmarks[0].landmark
            return np.array([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float32)

        landmarks = mesh_result.multi_face_landmarks[0].landmark
        points = np.empty((len(landmarks), 3), dtype=np.float32)
        for i, lm in enumerate(landmarks):
            points[i, 0] = (x1 + lm.x * crop_w) / float(width)
            points[i, 1] = (y1 + lm.y * crop_h) / float(height)
            points[i, 2] = lm.z * (crop_w / float(width))
        return points

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for resource in (self._detector, self._mesh):
            try:
                resource.close()
            except Exception:
                pass

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
