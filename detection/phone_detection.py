"""Mobile-phone detection with a pretrained Ultralytics YOLO model.

The model is loaded lazily from ``models/yolo11n.pt``. If the model file is missing
or cannot be loaded, the detector reports a clear error and the rest of the
monitoring system keeps working.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from config import PHONE_IMAGE_SIZE, YOLO_MODEL_PATH

COCO_CELL_PHONE_CLASS = 67


@dataclass
class PhoneDetection:
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2 in frame pixels
    confidence: float


@dataclass
class PhoneDetectionResult:
    phones: list[PhoneDetection] = field(default_factory=list)
    available: bool = False
    error: str = ""

    @property
    def detected(self) -> bool:
        return bool(self.phones)

    @property
    def best(self) -> Optional[PhoneDetection]:
        return self.phones[0] if self.phones else None

    @property
    def confidence(self) -> Optional[float]:
        return self.phones[0].confidence if self.phones else None


class PhoneDetector:
    """YOLO-based phone detector restricted to the COCO "cell phone" class."""

    def __init__(
        self,
        model_path: Path | str = YOLO_MODEL_PATH,
        confidence_threshold: float = 0.45,
        image_size: int = PHONE_IMAGE_SIZE,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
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
        """Load the YOLO model. Raises a descriptive exception on failure."""
        if self._model is not None:
            return
        if not self.model_path.is_file():
            self._load_error = (
                f"YOLO model not found at {self.model_path}. "
                "Run 'python scripts/download_models.py' to download it."
            )
            raise FileNotFoundError(self._load_error)
        try:
            from ultralytics import YOLO
        except Exception as exc:
            self._load_error = (
                "Ultralytics YOLO is not available. Install it with: pip install ultralytics"
            )
            raise RuntimeError(self._load_error) from exc
        try:
            self._model = YOLO(str(self.model_path), task="detect")
            self._load_error = ""
        except Exception as exc:
            self._load_error = f"Could not load the YOLO model: {exc}"
            raise RuntimeError(self._load_error) from exc

    def detect(self, frame_bgr: np.ndarray, confidence_threshold: Optional[float] = None) -> PhoneDetectionResult:
        """Detect mobile phones above the confidence threshold."""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return PhoneDetectionResult(available=self.available, error="Empty frame.")
        if self._model is None:
            return PhoneDetectionResult(available=False, error=self.error or "Phone model is not loaded.")

        threshold = self.confidence_threshold if confidence_threshold is None else float(confidence_threshold)
        try:
            predictions = self._model.predict(
                source=frame_bgr,
                imgsz=self.image_size,
                conf=threshold,
                iou=0.45,
                classes=[COCO_CELL_PHONE_CLASS],
                max_det=5,
                verbose=False,
            )
            phones: list[PhoneDetection] = []
            for prediction in predictions or []:
                boxes = getattr(prediction, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                for coordinates, score in zip(xyxy, confs):
                    score = float(score)
                    if score < threshold:
                        continue
                    x1, y1, x2, y2 = (int(round(float(v))) for v in coordinates[:4])
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    phones.append(PhoneDetection(bbox=(x1, y1, x2, y2), confidence=round(score, 4)))
            phones.sort(key=lambda item: item.confidence, reverse=True)
            self._last_error = ""
            return PhoneDetectionResult(phones=phones, available=True)
        except Exception as exc:
            self._last_error = f"Phone detection failed: {exc}"
            return PhoneDetectionResult(available=True, error=self._last_error)
