"""Head-pose estimation (MediaPipe landmarks + OpenCV solvePnP) and movement analysis.

Angles are relative to a short per-student calibration. The calibration records the
median forward-facing pose during the first stable frames, so small natural offsets
do not count as deviations. The movement tracker only raises an event after repeated
or sustained deviations; short glances are ignored.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config import HeadThresholds

# Canonical 3D face model (millimetres) in camera-style coordinates:
# x = image right, y = image down, z = away from the camera. The nose tip is the
# origin; the chin is lower (+y), the eyes are higher (-y), and the face plane sits
# slightly behind the nose (+z). Using this layout avoids the upside-down
# (roughly 180 degree) solution that a y-up model produces with solvePnP.
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # nose tip
        (0.0, 330.0, 65.0),       # chin
        (-225.0, -170.0, 135.0),  # image-left eye outer corner
        (225.0, -170.0, 135.0),   # image-right eye outer corner
        (-150.0, 150.0, 125.0),   # image-left mouth corner
        (150.0, 150.0, 125.0),    # image-right mouth corner
    ],
    dtype=np.float64,
)
LANDMARK_IDS = (1, 152, 33, 263, 61, 291)  # nose, chin, eye corners, mouth corners


@dataclass
class HeadPoseResult:
    """Head orientation for one frame. Yaw is positive to the student's left (image right); pitch is positive upward."""

    success: bool = False
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    rel_yaw: float = 0.0
    rel_pitch: float = 0.0
    direction: str = "Unknown"  # Forward, Left, Right, Up, Down, Unknown
    confidence: float = 0.0
    baseline_ready: bool = False
    error: str = ""


@dataclass
class MovementStatus:
    """Output of the repeated/sustained head-movement tracker."""

    active: bool = False
    detail: str = ""
    confidence: Optional[float] = None
    direction: str = "Forward"
    deviation_seconds: float = 0.0
    episodes_in_window: int = 0


class HeadPoseEstimator:
    """Estimate head orientation from MediaPipe landmarks using OpenCV solvePnP."""

    def __init__(
        self,
        yaw_threshold: float = 28.1,
        pitch_threshold: float = 25.4,
        calibration_frames: int = 30,
        calibration_yaw_limit: float = 22.0,
        calibration_pitch_limit: float = 18.0,
    ) -> None:
        self.yaw_threshold = float(yaw_threshold)
        self.pitch_threshold = float(pitch_threshold)
        self.calibration_frames = max(1, int(calibration_frames))
        self.calibration_yaw_limit = float(calibration_yaw_limit)
        self.calibration_pitch_limit = float(calibration_pitch_limit)
        self._calibration_samples: list[tuple[float, float]] = []
        self._baseline_yaw = 0.0
        self._baseline_pitch = 0.0
        self.baseline_ready = False

    def reset(self) -> None:
        self._calibration_samples.clear()
        self._baseline_yaw = 0.0
        self._baseline_pitch = 0.0
        self.baseline_ready = False

    def estimate(self, landmarks: Optional[np.ndarray], frame_shape: tuple[int, ...]) -> HeadPoseResult:
        """Return head pose angles in degrees from normalised FaceMesh landmarks."""
        if landmarks is None or len(landmarks) < 468:
            return HeadPoseResult(error="Face landmarks are not available.")
        try:
            height, width = int(frame_shape[0]), int(frame_shape[1])
            if width <= 0 or height <= 0:
                return HeadPoseResult(error="Invalid frame shape.")

            image_points = np.array(
                [(landmarks[i, 0] * width, landmarks[i, 1] * height) for i in LANDMARK_IDS],
                dtype=np.float64,
            )
            camera_matrix = np.array(
                [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)
            # Start from a neutral guess so the iterative solver picks the physical
            # face-forward solution rather than a flipped alternative.
            rvec_guess = np.zeros((3, 1), dtype=np.float64)
            tvec_guess = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)
            ok, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS,
                image_points,
                camera_matrix,
                dist_coeffs,
                rvec=rvec_guess,
                tvec=tvec_guess,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                return HeadPoseResult(error="Head-pose solver did not converge.")

            rotation, _ = cv2.Rodrigues(rvec)
            # Rotation matrix decomposition: raw pitch (X), raw yaw (Y), raw roll (Z).
            sy = float(np.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2))
            if sy > 1e-6:
                raw_pitch = float(np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2])))
                raw_yaw = float(np.degrees(np.arctan2(-rotation[2, 0], sy)))
                raw_roll = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
            else:
                raw_pitch = float(np.degrees(np.arctan2(-rotation[1, 2], rotation[1, 1])))
                raw_yaw = float(np.degrees(np.arctan2(-rotation[2, 0], sy)))
                raw_roll = 0.0
            # Camera coordinates are x-right, y-down, z-forward. Invert the raw
            # angles so the public result is intuitive: yaw positive = image right,
            # pitch positive = looking up.
            pitch = -raw_pitch
            yaw = -raw_yaw
            roll = -raw_roll

            # Reprojection error gives a simple, bounded confidence value.
            projected, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, camera_matrix, dist_coeffs)
            reprojection = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))
            confidence = float(np.clip(0.95 - (reprojection / float(width)) * 12.0, 0.40, 0.95))

            # Calibrate the neutral forward pose from stable, roughly frontal samples.
            if not self.baseline_ready:
                if abs(yaw) <= self.calibration_yaw_limit and abs(pitch) <= self.calibration_pitch_limit:
                    self._calibration_samples.append((yaw, pitch))
                    if len(self._calibration_samples) >= self.calibration_frames:
                        samples = np.array(self._calibration_samples, dtype=np.float64)
                        self._baseline_yaw = float(np.median(samples[:, 0]))
                        self._baseline_pitch = float(np.median(samples[:, 1]))
                        self.baseline_ready = True

            rel_yaw = yaw - self._baseline_yaw
            rel_pitch = pitch - self._baseline_pitch
            direction = self._classify(rel_yaw, rel_pitch)
            return HeadPoseResult(
                success=True,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                rel_yaw=rel_yaw,
                rel_pitch=rel_pitch,
                direction=direction,
                confidence=confidence,
                baseline_ready=self.baseline_ready,
            )
        except Exception as exc:
            return HeadPoseResult(error=f"Head-pose estimation error: {exc}")

    def _classify(self, rel_yaw: float, rel_pitch: float) -> str:
        yaw_ratio = abs(rel_yaw) / max(self.yaw_threshold, 1e-6)
        pitch_ratio = abs(rel_pitch) / max(self.pitch_threshold, 1e-6)
        if max(yaw_ratio, pitch_ratio) < 1.0:
            return "Forward"
        if yaw_ratio >= pitch_ratio:
            return "Right" if rel_yaw > 0 else "Left"
        return "Up" if rel_pitch > 0 else "Down"


class HeadMovementTracker:
    """Turn per-frame head poses into noisy-proof repeated/sustained movement signals.

    A deviation episode starts when the head leaves the calibrated forward zone. Short
    episodes below ``min_episode_seconds`` are ignored. One alert is raised when either:
      * the same deviation lasts ``sustained_seconds``, or
      * ``repeat_count`` qualifying episodes occur inside ``repeat_window_seconds``.

    The alert stays active during short returns to centre (``return_clear_seconds``) so
    small head movements do not split one event into many.
    """

    def __init__(self, thresholds: HeadThresholds) -> None:
        self.thresholds = thresholds
        self._episode_times: deque[float] = deque()
        self._deviation_start: Optional[float] = None
        self._current_direction = "Forward"
        self._episode_counted = False
        self._forward_since: Optional[float] = None
        self._active = False
        self._detail = ""
        self._confidence: Optional[float] = None
        self._last_status = MovementStatus()

    def reset(self) -> None:
        self._episode_times.clear()
        self._deviation_start = None
        self._current_direction = "Forward"
        self._episode_counted = False
        self._forward_since = None
        self._active = False
        self._detail = ""
        self._confidence = None
        self._last_status = MovementStatus()

    def update(self, now: float, pose: HeadPoseResult) -> MovementStatus:
        if not pose.success:
            return self._last_status

        t = self.thresholds
        self._prune(now)
        direction = pose.direction if pose.direction in ("Left", "Right", "Up", "Down") else "Forward"

        if direction == "Forward":
            self._deviation_start = None
            self._current_direction = "Forward"
            self._episode_counted = False
            if self._active:
                if self._forward_since is None:
                    self._forward_since = now
                if now - self._forward_since >= t.return_clear_seconds:
                    self._active = False
                    self._forward_since = None
            else:
                self._forward_since = None
            self._last_status = MovementStatus(
                active=self._active,
                detail=self._detail if self._active else "",
                confidence=self._confidence if self._active else None,
                direction="Forward",
                deviation_seconds=0.0,
                episodes_in_window=len(self._episode_times),
            )
            return self._last_status

        # A deviation direction is active (Left / Right / Up / Down).
        self._forward_since = None
        if self._deviation_start is None or self._current_direction != direction:
            self._deviation_start = now
            self._current_direction = direction
            self._episode_counted = False

        duration = max(0.0, now - self._deviation_start)
        if not self._episode_counted and duration >= t.min_episode_seconds:
            self._episode_times.append(now)
            self._episode_counted = True
            self._prune(now)

        count = len(self._episode_times)
        if duration >= t.sustained_seconds:
            self._activate(
                f"Sustained {direction.lower()}ward head position ({duration:.1f} s)", pose, 1.0
            )
        elif count >= t.repeat_count:
            self._activate(
                f"Repeated head movement: {count} deviations within {t.repeat_window_seconds:.0f} s "
                f"(latest: {direction.lower()}ward)",
                pose,
                min(1.0, count / float(t.repeat_count)),
            )

        self._last_status = MovementStatus(
            active=self._active,
            detail=self._detail if self._active else "",
            confidence=self._confidence if self._active else None,
            direction=direction,
            deviation_seconds=round(duration, 2),
            episodes_in_window=count,
        )
        return self._last_status

    def _activate(self, detail: str, pose: HeadPoseResult, strength: float) -> None:
        if not self._active:
            self._active = True
            self._detail = detail
            self._confidence = round(float(np.clip(0.70 + 0.22 * strength, 0.0, 0.95)), 3)
        elif self._deviation_start is not None:
            # Keep the user-visible detail current for a sustained deviation.
            duration = self._last_status.deviation_seconds
            if duration >= self.thresholds.sustained_seconds:
                self._detail = detail

    def _prune(self, now: float) -> None:
        window = self.thresholds.repeat_window_seconds
        while self._episode_times and now - self._episode_times[0] > window:
            self._episode_times.popleft()

    def status(self) -> MovementStatus:
        return self._last_status
