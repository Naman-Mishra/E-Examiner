"""YOLO object detection for visible phones and other relevant classroom objects.

Mobile phones (COCO class 67) can raise a review event. Other visible objects
such as laptops, books, keyboards, and mice are shown for context only and do
not create events by default, because they are normal examination items.
Hidden objects (under a desk, behind a person, or outside the frame) cannot be
detected and are never invented.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import config
from config import PHONE_IMAGE_SIZE, YOLO_MODEL_PATH
from monitoring.classroom_map import ClassroomMap, SeatRegion

logger = logging.getLogger(__name__)

COCO_CELL_PHONE = 67
COCO_LAPTOP = 63
COCO_MOUSE = 64
COCO_REMOTE = 65
COCO_KEYBOARD = 66
COCO_BOOK = 73

OBJECT_LABELS = {
    COCO_CELL_PHONE: "Mobile phone",
    COCO_LAPTOP: "Laptop",
    COCO_MOUSE: "Mouse",
    COCO_REMOTE: "Remote",
    COCO_KEYBOARD: "Keyboard",
    COCO_BOOK: "Book",
}
EVENT_CLASSES = (COCO_CELL_PHONE,)
CONTEXT_CLASSES = (COCO_LAPTOP, COCO_MOUSE, COCO_REMOTE, COCO_KEYBOARD, COCO_BOOK)
ALL_CLASSES = EVENT_CLASSES + CONTEXT_CLASSES


@dataclass
class DetectedObject:
    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    center_norm: tuple[float, float]

    @property
    def bbox_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


@dataclass
class ObjectFrameResult:
    phones: list[DetectedObject] = field(default_factory=list)
    others: list[DetectedObject] = field(default_factory=list)
    available: bool = False
    error: str = ""

    @property
    def best_phone_confidence(self) -> Optional[float]:
        return max((phone.confidence for phone in self.phones), default=None)


class ClassroomObjectDetector:
    """YOLO object detector restricted to phones and a few relevant objects."""

    def __init__(
        self,
        model_path: Path | str = YOLO_MODEL_PATH,
        phone_confidence: float = 0.45,
        context_confidence: float = 0.35,
        image_size: int = PHONE_IMAGE_SIZE,
        max_detections: int = 40,
    ) -> None:
        self.model_path = Path(model_path)
        self.phone_confidence = float(phone_confidence)
        self.context_confidence = float(context_confidence)
        self.image_size = int(image_size)
        self.max_detections = int(max_detections)
        self._model = None
        self._load_error = ""
        self._last_error = ""

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> str:
        return self._load_error or self._last_error

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_file():
            self._load_error = (
                f"YOLO object model not found at {self.model_path}. "
                "Run 'python scripts/download_models.py' to download it."
            )
            raise FileNotFoundError(self._load_error)
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path), task="detect")
            self._load_error = ""
        except Exception as exc:
            self._load_error = f"Could not load the YOLO object model: {exc}"
            raise RuntimeError(self._load_error) from exc

    def detect(self, frame_bgr: np.ndarray) -> ObjectFrameResult:
        if self._model is None:
            return ObjectFrameResult(available=False, error=self.error or "Object model is not loaded.")
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return ObjectFrameResult(available=self.available, error="Empty frame.")
        height, width = frame_bgr.shape[:2]
        if width <= 0 or height <= 0:
            return ObjectFrameResult(available=self.available, error="Invalid frame shape.")
        try:
            predictions = self._model.predict(
                source=frame_bgr,
                imgsz=self.image_size,
                conf=min(self.phone_confidence, self.context_confidence),
                iou=0.45,
                classes=list(ALL_CLASSES),
                max_det=self.max_detections,
                verbose=False,
            )
            phones: list[DetectedObject] = []
            others: list[DetectedObject] = []
            for prediction in predictions or []:
                boxes = getattr(prediction, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                classes = boxes.cls.detach().cpu().numpy()
                for coordinates, score, class_value in zip(xyxy, confs, classes):
                    score = float(score)
                    class_id = int(class_value)
                    is_phone = class_id in EVENT_CLASSES
                    limit = self.phone_confidence if is_phone else self.context_confidence
                    if score < limit:
                        continue
                    x1, y1, x2, y2 = (int(round(float(v))) for v in coordinates[:4])
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    item = DetectedObject(
                        class_id=class_id,
                        label=OBJECT_LABELS.get(class_id, str(class_id)),
                        confidence=round(score, 4),
                        bbox=(x1, y1, x2, y2),
                        center_norm=(
                            round((x1 + x2) / 2.0 / width, 4),
                            round((y1 + y2) / 2.0 / height, 4),
                        ),
                    )
                    (phones if is_phone else others).append(item)
            phones.sort(key=lambda obj: obj.confidence, reverse=True)
            others.sort(key=lambda obj: obj.confidence, reverse=True)
            self._last_error = ""
            return ObjectFrameResult(phones=phones, others=others, available=True)
        except Exception as exc:
            self._last_error = f"Object detection failed: {exc}"
            logger.warning("Object detection error: %s", exc)
            return ObjectFrameResult(available=True, error=self._last_error)


def associate_object_to_seat(
    item: DetectedObject, classroom: ClassroomMap
) -> Optional[SeatRegion]:
    """Find the seat region that contains the visible object's centre."""
    nx, ny = item.center_norm
    seat = classroom.seat_at(nx, ny)
    if seat is not None:
        return seat
    return classroom.nearest_seat(nx, ny, max_distance=0.06)
