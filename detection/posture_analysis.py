"""Per-student body posture analysis from YOLO Pose keypoints.

Each tracked person has an independent tracker with its own short calibration.
The analysis looks at head position (nose relative to the ear/eye line), shoulder
tilt, upper-body lean, landmark visibility, and visible hand movement. Events
are raised only after time-based rules: short glances, ordinary writing, and
normal reading posture are ignored.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import PostureThresholds, posture_thresholds_for
from detection.hand_analysis import HandMovementAnalyzer, HandObservation, HandSignal
from detection.pose_tracker import (
    LEFT_EAR,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PersonPose,
)

KEYPOINT_VISIBLE = 0.30
UPPER_BODY_POINTS = (
    NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR,
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_WRIST, RIGHT_WRIST,
)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class PostureObservation:
    coverage_ok: bool = False
    visibility: float = 0.0
    bbox_height_ratio: float = 0.0
    head_direction: str = "Unknown"      # Forward, Left, Right, Down, Unknown
    head_down_ratio: float = 0.0
    head_side_ratio: float = 0.0
    shoulder_tilt_degrees: float = 0.0
    lean_ratio: float = 0.0
    hand: HandObservation = field(default_factory=HandObservation)
    detail: str = ""
    confidence: float = 0.0


@dataclass
class PostureSignals:
    down_active: bool = False
    sideways_active: bool = False
    posture_active: bool = False
    hand_active: bool = False
    low_visibility: bool = False
    calibration_ready: bool = False
    down_detail: str = ""
    sideways_detail: str = ""
    posture_detail: str = ""
    hand_detail: str = ""
    visibility_detail: str = ""
    confidence: Optional[float] = None


@dataclass
class TrackAnalysis:
    track_id: int
    observation: PostureObservation
    signals: PostureSignals


class _DeviationTracker:
    """Repeated or sustained deviation episode tracker for one condition."""

    def __init__(self, min_episode: float, sustained: float, repeat_count: int, window: float, clear: float):
        self.min_episode = min_episode
        self.sustained = sustained
        self.repeat_count = repeat_count
        self.window = window
        self.clear = clear
        self._episodes: deque[float] = deque()
        self._deviation_since: Optional[float] = None
        self._episode_counted = False
        self._active = False
        self._detail = ""
        self._confidence: Optional[float] = None
        self._normal_since: Optional[float] = None
        self._detail_kind = ""

    def update(self, now: float, deviating: bool, kind: str, strength: float = 0.8) -> tuple[bool, str, Optional[float]]:
        while self._episodes and now - self._episodes[0] > self.window:
            self._episodes.popleft()
        if deviating:
            self._normal_since = None
            if self._deviation_since is None or self._detail_kind != kind:
                self._deviation_since = now
                self._episode_counted = False
                self._detail_kind = kind
            duration = max(0.0, now - self._deviation_since)
            if not self._episode_counted and duration >= self.min_episode:
                self._episodes.append(now)
                self._episode_counted = True
                while self._episodes and now - self._episodes[0] > self.window:
                    self._episodes.popleft()
            count = len(self._episodes)
            if not self._active:
                if duration >= self.sustained:
                    self._activate(kind, f"sustained for {duration:.1f} s", strength)
                elif count >= self.repeat_count:
                    self._activate(
                        kind,
                        f"repeated {count} times within {self.window:.0f} s",
                        min(1.0, count / float(self.repeat_count)),
                    )
            elif self._active and duration >= self.sustained and self._detail_kind == kind:
                prefix = "Sustained" if kind == "down" else "Repeated"
                label = {
                    "down": "downward head position",
                    "side": "sideways head position",
                    "posture": "unusual body posture",
                }.get(kind, kind)
                if kind != "posture":
                    self._detail = f"Sustained {label} ({duration:.1f} s)"
        else:
            self._deviation_since = None
            self._episode_counted = False
            if self._active:
                if self._normal_since is None:
                    self._normal_since = now
                if now - self._normal_since >= self.clear:
                    self._active = False
                    self._detail = ""
                    self._confidence = None
                    self._normal_since = None
            else:
                self._normal_since = None
        return self._active, (self._detail if self._active else ""), (self._confidence if self._active else None)

    def _activate(self, kind: str, reason: str, strength: float) -> None:
        if self._active:
            return
        label = {
            "down": "Sustained downward head movement",
            "side": "Repeated sideways head movement",
            "posture": "Unusual body posture",
        }.get(kind, kind)
        self._active = True
        self._detail = f"{label}: {reason}."
        self._confidence = round(float(np.clip(0.68 + 0.24 * min(1.0, strength), 0.0, 0.94)), 3)

    def reset(self) -> None:
        self._episodes.clear()
        self._deviation_since = None
        self._episode_counted = False
        self._active = False
        self._detail = ""
        self._confidence = None
        self._normal_since = None
        self._detail_kind = ""


class StudentPostureTracker:
    """Time-based posture analysis for one tracked person."""

    def __init__(self, thresholds: PostureThresholds) -> None:
        self.thresholds = thresholds
        self.hands = HandMovementAnalyzer(thresholds)
        self._calibration: list[tuple[float, float, float, float]] = []
        self._base_down = 0.0
        self._base_side = 0.0
        self._base_tilt = 0.0
        self._base_lean = 0.0
        self.baseline_ready = False
        self._down_tracker = _DeviationTracker(
            thresholds.min_episode_seconds, thresholds.sustained_seconds,
            thresholds.repeat_count, thresholds.repeat_window_seconds, thresholds.return_clear_seconds,
        )
        self._side_tracker = _DeviationTracker(
            thresholds.min_episode_seconds, thresholds.sustained_seconds,
            thresholds.repeat_count, thresholds.repeat_window_seconds, thresholds.return_clear_seconds,
        )
        self._posture_tracker = _DeviationTracker(
            thresholds.min_episode_seconds, thresholds.sustained_seconds,
            thresholds.repeat_count, thresholds.repeat_window_seconds, thresholds.return_clear_seconds,
        )
        self._low_start: Optional[float] = None
        self._low_clear_since: Optional[float] = None
        self._low_active = False
        self._last_observation = PostureObservation()
        self._last_signals = PostureSignals()
        self.last_seen = 0.0

    def update(self, now: float, person: PersonPose, frame_shape: tuple[int, ...]) -> TrackAnalysis:
        self.last_seen = now
        threshold = self.thresholds
        frame_h = float(frame_shape[0]) if len(frame_shape) >= 1 else 1.0
        frame_w = float(frame_shape[1]) if len(frame_shape) >= 2 else 1.0
        bbox_height_ratio = person.bbox_height / max(1.0, frame_h)

        hand_obs, hand_signal = self.hands.update(now, person)

        nose = person.keypoint(NOSE)
        l_sh = person.keypoint(LEFT_SHOULDER)
        r_sh = person.keypoint(RIGHT_SHOULDER)
        shoulders_ok = l_sh[2] >= KEYPOINT_VISIBLE and r_sh[2] >= KEYPOINT_VISIBLE
        shoulder_width = _dist((l_sh[0], l_sh[1]), (r_sh[0], r_sh[1])) if shoulders_ok else 0.0

        vis_values = [person.keypoint(i)[2] for i in UPPER_BODY_POINTS if person.keypoint(i)[2] >= KEYPOINT_VISIBLE]
        visibility = len(vis_values) / float(len(UPPER_BODY_POINTS))
        coverage_ok = bool(
            shoulders_ok
            and nose[2] >= KEYPOINT_VISIBLE
            and shoulder_width >= 0.008
            and bbox_height_ratio >= threshold.min_box_height_ratio
            and visibility >= threshold.min_visibility
        )

        observation = PostureObservation(
            coverage_ok=coverage_ok,
            visibility=round(visibility, 3),
            bbox_height_ratio=round(bbox_height_ratio, 3),
            hand=hand_obs,
        )

        signals = PostureSignals(calibration_ready=self.baseline_ready)
        signals.hand_active = bool(hand_signal.active)
        signals.hand_detail = hand_signal.detail
        signals.confidence = hand_signal.confidence

        if not coverage_ok:
            # Insufficient visual coverage: no geometry guesses from missing points.
            self._low_clear_since = None
            if self._low_start is None:
                self._low_start = now
            duration = max(0.0, now - self._low_start)
            if duration >= threshold.visibility_sustained_seconds:
                self._low_active = True
            signals.low_visibility = self._low_active
            if self._low_active:
                signals.visibility_detail = (
                    f"Insufficient visual coverage for {duration:.1f} s: only "
                    f"{int(round(visibility * 100))}% of upper-body landmarks are clear "
                    "(person may be far away, partly hidden, or badly lit)."
                )
            else:
                signals.visibility_detail = (
                    f"Only {int(round(visibility * 100))}% of upper-body landmarks are clear; "
                    f"waiting {max(0.0, threshold.visibility_sustained_seconds - duration):.1f} s before flagging."
                )
            observation.detail = signals.visibility_detail
            signals.down_active, signals.down_detail, conf = self._down_tracker.update(now, False, "down")
            signals.sideways_active, signals.sideways_detail, _ = self._side_tracker.update(now, False, "side")
            signals.posture_active, signals.posture_detail, _ = self._posture_tracker.update(now, False, "posture")
            signals.calibration_ready = self.baseline_ready
            self._last_observation = observation
            self._last_signals = signals
            return TrackAnalysis(track_id=person.track_id, observation=observation, signals=signals)

        self._low_start = None
        if self._low_active:
            if self._low_clear_since is None:
                self._low_clear_since = now
            if now - self._low_clear_since >= threshold.return_clear_seconds:
                self._low_active = False
                self._low_clear_since = None
        else:
            self._low_clear_since = None
        signals.low_visibility = self._low_active
        if self._low_active:
            signals.visibility_detail = "Visual coverage is low but a person was detected; verify camera placement or lighting."

        # ---- Geometry in shoulder-width units --------------------------------
        shoulder_mid = ((l_sh[0] + r_sh[0]) / 2.0, (l_sh[1] + r_sh[1]) / 2.0)
        head_refs: list[tuple[float, float]] = []
        for index in (LEFT_EAR, RIGHT_EAR, LEFT_EYE, RIGHT_EYE):
            kp = person.keypoint(index)
            if kp[2] >= KEYPOINT_VISIBLE:
                head_refs.append((kp[0], kp[1]))
        if head_refs:
            head_ref = (
                sum(p[0] for p in head_refs) / len(head_refs),
                sum(p[1] for p in head_refs) / len(head_refs),
            )
        else:
            head_ref = (shoulder_mid[0], shoulder_mid[1] - shoulder_width * 1.20)
        head_down = (nose[1] - head_ref[1]) / shoulder_width
        head_side = (nose[0] - head_ref[0]) / shoulder_width
        shoulder_tilt = float(
            np.degrees(np.arctan2(r_sh[1] - l_sh[1], r_sh[0] - l_sh[0]))
        )
        l_hip = person.keypoint(LEFT_HIP)
        r_hip = person.keypoint(RIGHT_HIP)
        if l_hip[2] >= KEYPOINT_VISIBLE and r_hip[2] >= KEYPOINT_VISIBLE and shoulder_width > 0.008:
            hip_mid_x = (l_hip[0] + r_hip[0]) / 2.0
            lean = (shoulder_mid[0] - hip_mid_x) / shoulder_width
        else:
            box_center_x = ((person.bbox[0] + person.bbox[2]) / 2.0) / max(1.0, frame_w)
            lean = (shoulder_mid[0] - box_center_x) / shoulder_width

        observation.head_down_ratio = round(head_down, 3)
        observation.head_side_ratio = round(head_side, 3)
        observation.shoulder_tilt_degrees = round(shoulder_tilt, 1)
        observation.lean_ratio = round(lean, 3)
        observation.confidence = round(person.confidence, 3)

        # ---- Short calibration of the student's usual sitting position ------
        if not self.baseline_ready:
            self._calibration.append((head_down, head_side, shoulder_tilt, lean))
            if len(self._calibration) >= max(1, threshold.calibration_frames):
                samples = np.array(self._calibration, dtype=np.float64)
                self._base_down = float(np.median(samples[:, 0]))
                self._base_side = float(np.median(samples[:, 1]))
                self._base_tilt = float(np.median(samples[:, 2]))
                self._base_lean = float(np.median(samples[:, 3]))
                self.baseline_ready = True
            observation.head_direction = "Calibrating"
            observation.detail = "Calibrating this student's usual sitting posture..."
            signals.calibration_ready = self.baseline_ready
            self._last_observation = observation
            self._last_signals = signals
            return TrackAnalysis(track_id=person.track_id, observation=observation, signals=signals)

        rel_down = head_down - self._base_down
        rel_side = head_side - self._base_side
        rel_tilt = abs(shoulder_tilt - self._base_tilt)
        rel_lean = abs(lean - self._base_lean)

        nose_near_shoulder = nose[1] >= shoulder_mid[1] - shoulder_width * 0.05
        down_deviating = bool(rel_down > threshold.head_down_delta or nose_near_shoulder)
        side_deviating = bool(abs(rel_side) > threshold.head_side_delta)
        posture_deviating = bool(
            rel_tilt > threshold.shoulder_tilt_delta_degrees or rel_lean > threshold.lean_delta
        )

        if down_deviating:
            head_direction = "Down"
        elif side_deviating:
            head_direction = "Right" if rel_side > 0 else "Left"
        else:
            head_direction = "Forward"
        observation.head_direction = head_direction
        if down_deviating:
            observation.detail = f"Head lowered (change {rel_down:+.2f} shoulder-widths)"
        elif side_deviating:
            observation.detail = f"Head turned {head_direction.lower()} (change {rel_side:+.2f})"
        elif posture_deviating:
            observation.detail = (
                f"Posture change: shoulder tilt {rel_tilt:.1f} deg, lean {rel_lean:.2f}"
            )
        else:
            observation.detail = "Usual sitting posture"

        down_ratio = min(1.0, max(rel_down, 0.0) / max(1e-6, threshold.head_down_delta) * 0.75 + 0.25)
        side_ratio = min(1.0, abs(rel_side) / max(1e-6, threshold.head_side_delta) * 0.75 + 0.25)
        posture_ratio = min(
            1.0,
            max(
                rel_tilt / max(1e-6, threshold.shoulder_tilt_delta_degrees),
                rel_lean / max(1e-6, threshold.lean_delta),
            ) * 0.75 + 0.25,
        )

        down_active, down_detail, down_conf = self._down_tracker.update(now, down_deviating, "down", down_ratio)
        side_active, side_detail, side_conf = self._side_tracker.update(now, side_deviating, "side", side_ratio)
        posture_active, posture_detail, posture_conf = self._posture_tracker.update(
            now, posture_deviating, "posture", posture_ratio
        )

        signals.down_active = down_active
        signals.down_detail = down_detail
        signals.sideways_active = side_active
        signals.sideways_detail = side_detail
        signals.posture_active = posture_active
        signals.posture_detail = posture_detail
        signals.calibration_ready = self.baseline_ready
        candidates = [value for value in (down_conf, side_conf, posture_conf, hand_signal.confidence) if value is not None]
        signals.confidence = max(candidates) if candidates else None

        self._last_observation = observation
        self._last_signals = signals
        return TrackAnalysis(track_id=person.track_id, observation=observation, signals=signals)

    def status(self) -> PostureSignals:
        return self._last_signals


class PostureAnalyzer:
    """Keeps one posture tracker per temporary tracking ID."""

    def __init__(self, thresholds: Optional[PostureThresholds] = None) -> None:
        self.thresholds = thresholds or posture_thresholds_for(0.55)
        self._trackers: dict[int, StudentPostureTracker] = {}

    def update(self, now: float, people: list[PersonPose], frame_shape: tuple[int, ...]) -> dict[int, TrackAnalysis]:
        results: dict[int, TrackAnalysis] = {}
        active_ids: set[int] = set()
        for person in people:
            active_ids.add(person.track_id)
            tracker = self._trackers.get(person.track_id)
            if tracker is None:
                tracker = StudentPostureTracker(self.thresholds)
                self._trackers[person.track_id] = tracker
            results[person.track_id] = tracker.update(now, person, frame_shape)
        # Prune trackers that have not been seen for a while.
        stale = [tid for tid, tracker in self._trackers.items() if now - tracker.last_seen > 15.0]
        for tid in stale:
            self._trackers.pop(tid, None)
        return results

    def tracker_for(self, track_id: int) -> Optional[StudentPostureTracker]:
        return self._trackers.get(track_id)

    def reset(self) -> None:
        self._trackers.clear()
