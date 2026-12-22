"""Multi-person YOLO Pose detection with ByteTrack person tracking.

YOLO Pose (``yolo11n-pose.pt``) detects every visible person in the classroom
frame and returns 17 COCO keypoints per person. Ultralytics ByteTrack keeps a
temporary tracking ID for each person across frames. A tracking ID is only a
temporary handle; it is never treated as a permanent student identity.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import config
from config import MAX_POSE_PEOPLE, POSE_MODEL_PATH

logger = logging.getLogger(__name__)

# COCO-17 keypoint order used by YOLO Pose.
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16
KEYPOINT_COUNT = 17

KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

SKELETON_LINKS = (
    (NOSE, LEFT_EYE), (NOSE, RIGHT_EYE), (LEFT_EYE, LEFT_EAR), (RIGHT_EYE, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (NOSE, LEFT_SHOULDER), (NOSE, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE),
)


@dataclass
class PersonPose:
    """One detected person with a temporary tracking ID and 17 keypoints."""

    track_id: int
    bbox: tuple[float, float, float, float]      # x1, y1, x2, y2 in frame pixels
    confidence: float = 0.0
    keypoints: np.ndarray = field(
        default_factory=lambda: np.zeros((KEYPOINT_COUNT, 3), dtype=np.float32)
    )                                             # normalised x, y and visible confidence

    def keypoint(self, index: int) -> tuple[float, float, float]:
        """Return (x_norm, y_norm, confidence) for one keypoint."""
        if index < 0 or index >= self.keypoints.shape[0]:
            return 0.0, 0.0, 0.0
        x, y, conf = self.keypoints[index]
        return float(x), float(y), float(conf)

    def visible(self, index: int, min_conf: float = 0.30) -> bool:
        return self.keypoint(index)[2] >= min_conf

    @property
    def bbox_width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def bbox_height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def center_norm(self, frame_width: int, frame_height: int) -> tuple[float, float]:
        """Body anchor (shoulder midpoint when visible, else box centre), normalised."""
        if frame_width <= 0 or frame_height <= 0:
            return 0.5, 0.5
        if self.visible(LEFT_SHOULDER) and self.visible(RIGHT_SHOULDER):
            lx, ly, _ = self.keypoint(LEFT_SHOULDER)
            rx, ry, _ = self.keypoint(RIGHT_SHOULDER)
            return (lx + rx) / 2.0, (ly + ry) / 2.0
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0) / frame_width, ((y1 + y2) / 2.0) / frame_height

    def bbox_iou(self, other_bbox: tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = self.bbox
        bx1, by1, bx2, by2 = other_bbox
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = iw * ih
        if intersection <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0


@dataclass
class PoseFrameResult:
    people: list[PersonPose] = field(default_factory=list)
    available: bool = False
    error: str = ""

    @property
    def count(self) -> int:
        return len(self.people)


class _FallbackTracker:
    """Assigns temporary IDs when the YOLO tracker does not return one."""

    def __init__(self) -> None:
        self._next_id = 100000
        self._previous: list[tuple[int, tuple[float, float, float, float]]] = []

    def assign(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        assigned: list[int] = []
        used: set[int] = set()
        for box in boxes:
            best_id, best_iou = None, 0.25
            for prev_id, prev_box in self._previous:
                if prev_id in used:
                    continue
                ix1, iy1 = max(box[0], prev_box[0]), max(box[1], prev_box[1])
                ix2, iy2 = min(box[2], prev_box[2]), min(box[3], prev_box[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                area_b = max(0.0, prev_box[2] - prev_box[0]) * max(0.0, prev_box[3] - prev_box[1])
                union = area_a + area_b - inter
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_id, best_iou = prev_id, iou
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            used.add(best_id)
            assigned.append(best_id)
        self._previous = list(zip(assigned, boxes))
        return assigned


class YoloPoseTracker:
    """Joint multi-person pose detection and ByteTrack identity tracking."""

    def __init__(
        self,
        model_path: Path | str = POSE_MODEL_PATH,
        confidence: float = 0.30,
        image_size: int = 640,
        max_people: int = MAX_POSE_PEOPLE,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.max_people = int(max_people)
        self._model = None
        self._load_error = ""
        self._fallback = _FallbackTracker()
        self._tracking_started = False

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> str:
        return self._load_error

    def load(self) -> None:
        """Load the YOLO pose model. Raises a clear error when the file is missing."""
        if self._model is not None:
            return
        if not self.model_path.is_file():
            self._load_error = (
                f"YOLO Pose model not found at {self.model_path}. "
                "Run 'python scripts/download_models.py' to download it."
            )
            raise FileNotFoundError(self._load_error)
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path), task="pose")
            self._load_error = ""
        except Exception as exc:
            self._load_error = f"Could not load the YOLO Pose model: {exc}"
            raise RuntimeError(self._load_error) from exc

    def process(self, frame_bgr: np.ndarray) -> PoseFrameResult:
        """Run tracking pose estimation on one frame. Never raises for a bad frame."""
        if self._model is None:
            return PoseFrameResult(available=False, error=self.error or "Pose model is not loaded.")
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return PoseFrameResult(available=self.available, error="Empty frame.")
        height, width = frame_bgr.shape[:2]
        if width <= 0 or height <= 0:
            return PoseFrameResult(available=self.available, error="Invalid frame shape.")
        try:
            results = self._model.track(
                source=frame_bgr,
                persist=True,
                classes=[0],
                conf=self.confidence,
                iou=0.5,
                imgsz=self.image_size,
                tracker="bytetrack.yaml",
                max_det=self.max_people,
                verbose=False,
            )
            return self._parse_result(results, width, height, use_ids=True)
        except Exception as exc:
            self._load_error = f"Pose tracking error: {exc}"
            logger.warning("Pose tracking error: %s", exc)
            return PoseFrameResult(available=self.available, error=self._load_error)

    def detect(self, frame_bgr: np.ndarray) -> PoseFrameResult:
        """Single-frame pose detection without tracking state (used by calibration preview)."""
        if self._model is None:
            return PoseFrameResult(available=False, error=self.error or "Pose model is not loaded.")
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return PoseFrameResult(available=self.available, error="Empty frame.")
        height, width = frame_bgr.shape[:2]
        try:
            results = self._model.predict(
                source=frame_bgr,
                classes=[0],
                conf=self.confidence,
                iou=0.5,
                imgsz=self.image_size,
                max_det=self.max_people,
                verbose=False,
            )
            return self._parse_result(results, width, height, use_ids=False)
        except Exception as exc:
            logger.warning("Pose preview error: %s", exc)
            return PoseFrameResult(available=self.available, error=f"Pose preview error: {exc}")

    def _parse_result(
        self, results: object, width: int, height: int, use_ids: bool
    ) -> PoseFrameResult:
        people: list[PersonPose] = []
        result_list = list(results or [])
        for result in result_list:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            raw_ids: list[Optional[int]] = [None] * len(xyxy)
            if use_ids and getattr(boxes, "id", None) is not None:
                try:
                    ids = boxes.id.detach().cpu().numpy().astype(int).reshape(-1)
                    for index in range(min(len(ids), len(xyxy))):
                        raw_ids[index] = int(ids[index])
                except Exception:
                    raw_ids = [None] * len(xyxy)
            if any(item is None for item in raw_ids):
                boxes_plain = [tuple(float(v) for v in row[:4]) for row in xyxy]
                fallback_ids = self._fallback.assign(boxes_plain)
                for index in range(len(xyxy)):
                    if raw_ids[index] is None:
                        raw_ids[index] = fallback_ids[index]
            keypoints_data = getattr(result, "keypoints", None)
            kp_array = None
            if keypoints_data is not None and getattr(keypoints_data, "data", None) is not None:
                kp_array = keypoints_data.data.detach().cpu().numpy()
            for index in range(len(xyxy)):
                x1, y1, x2, y2 = (float(v) for v in xyxy[index][:4])
                if x2 <= x1 or y2 <= y1:
                    continue
                kp_norm = np.zeros((KEYPOINT_COUNT, 3), dtype=np.float32)
                if kp_array is not None and index < len(kp_array):
                    person_kp = kp_array[index]
                    for point in range(min(KEYPOINT_COUNT, len(person_kp))):
                        px = float(person_kp[point][0]) / float(width)
                        py = float(person_kp[point][1]) / float(height)
                        pc = float(person_kp[point][2]) if len(person_kp[point]) > 2 else 0.0
                        kp_norm[point] = (
                            float(np.clip(px, 0.0, 1.0)),
                            float(np.clip(py, 0.0, 1.0)),
                            float(np.clip(pc, 0.0, 1.0)),
                        )
                people.append(
                    PersonPose(
                        track_id=int(raw_ids[index]) if raw_ids[index] is not None else 0,
                        bbox=(
                            float(np.clip(x1, 0, width)),
                            float(np.clip(y1, 0, height)),
                            float(np.clip(x2, 0, width)),
                            float(np.clip(y2, 0, height)),
                        ),
                        confidence=float(confs[index]) if index < len(confs) else 0.0,
                        keypoints=kp_norm,
                    )
                )
        people.sort(key=lambda person: (person.bbox[1], person.bbox[0]))
        return PoseFrameResult(people=people, available=self.available)

    def close(self) -> None:
        self._model = None
        self._tracking_started = False
