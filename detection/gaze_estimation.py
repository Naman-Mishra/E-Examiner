"""Gaze-direction estimation from MediaPipe iris landmarks and a sustained-deviation tracker.

The estimator compares iris position with the eye corners on both eyes. A short
calibration records the student's neutral eye position while the head is forward.
The tracker raises a flag only when the gaze stays away from neutral long enough.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import GazeThresholds

# FaceMesh landmark ids (with refine_landmarks=True)
LEFT_EYE = {"outer": 33, "inner": 133, "top": 159, "bottom": 145, "iris": 468}
RIGHT_EYE = {"outer": 263, "inner": 362, "top": 386, "bottom": 374, "iris": 473}

DIRECTIONS = ("Center", "Left", "Right", "Up", "Down")


@dataclass
class GazeResult:
    """Per-frame gaze estimate."""

    success: bool = False
    horizontal_ratio: float = 0.0   # 0 = left eye corner, 1 = right eye corner
    vertical_ratio: float = 0.0     # 0 = top lid, 1 = bottom lid
    rel_horizontal: float = 0.0     # relative to calibrated neutral (positive = image right)
    rel_vertical: float = 0.0       # relative to calibrated neutral (positive = down)
    direction: str = "Unknown"      # Center, Left, Right, Up, Down, Unknown
    confidence: float = 0.0
    baseline_ready: bool = False
    error: str = ""


@dataclass
class GazeStatus:
    """Output of the sustained-gaze-deviation tracker."""

    active: bool = False
    detail: str = ""
    confidence: Optional[float] = None
    direction: str = "Center"
    deviation_seconds: float = 0.0


class GazeEstimator:
    """Iris-based gaze estimation. Practical for moderate head orientations only."""

    def __init__(
        self,
        thresholds: GazeThresholds,
        calibration_frames: int = 25,
    ) -> None:
        self.thresholds = thresholds
        self.calibration_frames = max(1, int(calibration_frames))
        self._calibration_h: list[float] = []
        self._calibration_v: list[float] = []
        self._baseline_h = 0.5
        self._baseline_v = 0.5
        self.baseline_ready = False

    def reset(self) -> None:
        self._calibration_h.clear()
        self._calibration_v.clear()
        self._baseline_h = 0.5
        self._baseline_v = 0.5
        self.baseline_ready = False

    def estimate(
        self,
        landmarks: Optional[np.ndarray],
        frame_shape: tuple[int, ...],
        head_forward: bool = True,
    ) -> GazeResult:
        if landmarks is None or len(landmarks) < 478:
            return GazeResult(error="Iris landmarks are not available.")
        try:
            ratios_h: list[float] = []
            ratios_v: list[float] = []
            for eye in (LEFT_EYE, RIGHT_EYE):
                outer = landmarks[eye["outer"]]
                inner = landmarks[eye["inner"]]
                top = landmarks[eye["top"]]
                bottom = landmarks[eye["bottom"]]
                iris = landmarks[eye["iris"]]
                left_x, right_x = min(float(outer[0]), float(inner[0])), max(float(outer[0]), float(inner[0]))
                eye_width = right_x - left_x
                eye_height = float(abs(bottom[1] - top[1]))
                if eye_width < 0.006 or eye_height < 0.003:
                    continue
                h = (float(iris[0]) - left_x) / eye_width
                # top lid has the smaller y value; ratio grows downward.
                top_y, bottom_y = sorted((float(top[1]), float(bottom[1])))
                v_height = max(1e-6, bottom_y - top_y)
                v = (float(iris[1]) - top_y) / v_height
                if -0.5 <= h <= 1.5 and -0.5 <= v <= 1.5:
                    ratios_h.append(float(np.clip(h, -0.5, 1.5)))
                    ratios_v.append(float(np.clip(v, -0.5, 1.5)))
            if not ratios_h:
                return GazeResult(error="Eyes are not clear enough for gaze estimation.")

            horizontal = float(np.mean(ratios_h))
            vertical = float(np.mean(ratios_v))

            if not self.baseline_ready and head_forward:
                self._calibration_h.append(horizontal)
                self._calibration_v.append(vertical)
                if len(self._calibration_h) >= self.calibration_frames:
                    self._baseline_h = float(np.median(self._calibration_h))
                    self._baseline_v = float(np.median(self._calibration_v))
                    self.baseline_ready = True

            rel_h = horizontal - self._baseline_h
            rel_v = vertical - self._baseline_v
            direction = self._classify(rel_h, rel_v)
            confidence = self._confidence(direction, rel_h, rel_v)
            return GazeResult(
                success=True,
                horizontal_ratio=horizontal,
                vertical_ratio=vertical,
                rel_horizontal=rel_h,
                rel_vertical=rel_v,
                direction=direction,
                confidence=confidence,
                baseline_ready=self.baseline_ready,
            )
        except Exception as exc:
            return GazeResult(error=f"Gaze estimation error: {exc}")

    def _classify(self, rel_h: float, rel_v: float) -> str:
        t = self.thresholds
        h_ratio = abs(rel_h) / max(t.horizontal_ratio, 1e-6)
        v_ratio = abs(rel_v) / max(t.vertical_ratio, 1e-6)
        if max(h_ratio, v_ratio) < 1.0:
            return "Center"
        if h_ratio >= v_ratio:
            return "Right" if rel_h > 0 else "Left"
        return "Down" if rel_v > 0 else "Up"

    def _confidence(self, direction: str, rel_h: float, rel_v: float) -> float:
        if direction == "Center":
            return 0.75
        t = self.thresholds
        ratio = max(abs(rel_h) / max(t.horizontal_ratio, 1e-6), abs(rel_v) / max(t.vertical_ratio, 1e-6))
        return round(float(np.clip(0.60 + 0.15 * ratio, 0.60, 0.90)), 3)


class GazeDeviationTracker:
    """Raise a signal only when gaze stays away from neutral for a sustained period."""

    def __init__(self, thresholds: GazeThresholds) -> None:
        self.thresholds = thresholds
        self._deviation_start: Optional[float] = None
        self._current_direction = "Center"
        self._forward_since: Optional[float] = None
        self._active = False
        self._detail = ""
        self._confidence: Optional[float] = None
        self._last_status = GazeStatus()

    def reset(self) -> None:
        self._deviation_start = None
        self._current_direction = "Center"
        self._forward_since = None
        self._active = False
        self._detail = ""
        self._confidence = None
        self._last_status = GazeStatus()

    def update(self, now: float, gaze: GazeResult) -> GazeStatus:
        if not gaze.success:
            return self._last_status

        direction = gaze.direction if gaze.direction in ("Left", "Right", "Up", "Down") else "Center"
        if direction == "Center":
            self._deviation_start = None
            self._current_direction = "Center"
            if self._active:
                if self._forward_since is None:
                    self._forward_since = now
                if now - self._forward_since >= self.thresholds.return_clear_seconds:
                    self._active = False
                    self._forward_since = None
            else:
                self._forward_since = None
            self._last_status = GazeStatus(
                active=self._active,
                detail=self._detail if self._active else "",
                confidence=self._confidence if self._active else None,
                direction="Center",
                deviation_seconds=0.0,
            )
            return self._last_status

        self._forward_since = None
        if self._deviation_start is None or self._current_direction != direction:
            self._deviation_start = now
            self._current_direction = direction
        duration = max(0.0, now - self._deviation_start)
        if duration >= self.thresholds.sustained_seconds:
            if not self._active:
                self._detail = ""
            self._active = True
            self._detail = f"Sustained {direction.lower()}ward gaze deviation ({duration:.1f} s)"
            self._confidence = max(self._confidence or 0.0, gaze.confidence)
        self._last_status = GazeStatus(
            active=self._active,
            detail=self._detail if self._active else "",
            confidence=self._confidence if self._active else None,
            direction=direction,
            deviation_seconds=round(duration, 2),
        )
        return self._last_status

    def status(self) -> GazeStatus:
        return self._last_status
