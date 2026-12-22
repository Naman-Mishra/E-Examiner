"""Visible hand and wrist movement analysis for one tracked student.

Only wrists and elbows that the camera can actually see are analysed. A normal
webcam cannot see hands hidden under a desk, so this module never reports a
hidden hand or a hidden phone. Ordinary writing movement (hands low in the desk
area) does not raise a signal. Repeated visible raises towards the shoulder or
head, or a long visible raise, can raise a signal for teacher review.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import PostureThresholds
from detection.pose_tracker import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PersonPose,
)

KEYPOINT_VISIBLE = 0.30


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class HandObservation:
    wrists_visible: int = 0
    raised: bool = False
    left_state: str = "Not visible"      # Desk, Raised, Not visible
    right_state: str = "Not visible"
    detail: str = ""
    confidence: float = 0.0


@dataclass
class HandSignal:
    active: bool = False
    detail: str = ""
    confidence: Optional[float] = None
    episodes_in_window: int = 0
    raised_seconds: float = 0.0


class HandMovementAnalyzer:
    """Time-based visible hand-raise detector for one tracked person."""

    def __init__(self, thresholds: PostureThresholds) -> None:
        self.thresholds = thresholds
        self._episodes: deque[float] = deque()
        self._raised_since: Optional[float] = None
        self._raise_counted = False
        self._active = False
        self._detail = ""
        self._confidence: Optional[float] = None
        self._normal_since: Optional[float] = None
        self._last_signal = HandSignal()
        self._last_observation = HandObservation()

    def reset(self) -> None:
        self._episodes.clear()
        self._raised_since = None
        self._raise_counted = False
        self._active = False
        self._detail = ""
        self._confidence = None
        self._normal_since = None
        self._last_signal = HandSignal()
        self._last_observation = HandObservation()

    def update(self, now: float, person: PersonPose) -> tuple[HandObservation, HandSignal]:
        threshold = self.thresholds
        nose = person.keypoint(NOSE)
        left_wrist = person.keypoint(LEFT_WRIST)
        right_wrist = person.keypoint(RIGHT_WRIST)
        left_shoulder = person.keypoint(LEFT_SHOULDER)
        right_shoulder = person.keypoint(RIGHT_SHOULDER)

        shoulder_ok = left_shoulder[2] >= KEYPOINT_VISIBLE and right_shoulder[2] >= KEYPOINT_VISIBLE
        shoulder_mid = (
            ((left_shoulder[0] + right_shoulder[0]) / 2.0, (left_shoulder[1] + right_shoulder[1]) / 2.0)
            if shoulder_ok else None
        )
        if shoulder_ok and shoulder_mid is not None:
            shoulder_width = _distance((left_shoulder[0], left_shoulder[1]), (right_shoulder[0], right_shoulder[1]))
        else:
            shoulder_width = 0.0
            shoulder_mid = None
        if shoulder_width < 0.006:
            shoulder_width = max(0.04, (person.bbox_width / max(1.0, float(person.bbox_width))))
            shoulder_ok = shoulder_mid is not None and shoulder_ok

        left_visible = left_wrist[2] >= KEYPOINT_VISIBLE
        right_visible = right_wrist[2] >= KEYPOINT_VISIBLE
        visible_count = int(left_visible) + int(right_visible)

        if not shoulder_ok or shoulder_mid is None or visible_count == 0:
            # Wrists or shoulders are hidden: keep the previous active state instead
            # of guessing. No hidden-hand detection is ever attempted.
            observation = HandObservation(
                wrists_visible=visible_count,
                raised=False,
                detail="Wrists are not visible; no hidden-hand detection is possible.",
            )
            self._last_observation = observation
            self._last_signal = HandSignal(
                active=self._active,
                detail=self._detail if self._active else "",
                confidence=self._confidence if self._active else None,
                episodes_in_window=len(self._episodes),
                raised_seconds=0.0,
            )
            return observation, self._last_signal

        def wrist_state(wrist: tuple[float, float, float], visible: bool) -> tuple[str, bool]:
            if not visible:
                return "Not visible", False
            wx, wy = wrist[0], wrist[1]
            raised_above_shoulder = wy < shoulder_mid[1] + shoulder_width * 0.05
            near_head = nose[2] >= KEYPOINT_VISIBLE and _distance((wx, wy), (nose[0], nose[1])) < shoulder_width * 0.95
            if raised_above_shoulder or near_head:
                return "Raised", True
            return "Desk", False

        left_state, left_raised = wrist_state(left_wrist, left_visible)
        right_state, right_raised = wrist_state(right_wrist, right_visible)
        raised = left_raised or right_raised
        observation = HandObservation(
            wrists_visible=visible_count,
            raised=raised,
            left_state=left_state,
            right_state=right_state,
        )

        self._prune(now)
        if raised:
            self._normal_since = None
            if self._raised_since is None:
                self._raised_since = now
                self._raise_counted = False
            duration = max(0.0, now - self._raised_since)
            if not self._raise_counted and duration >= threshold.min_episode_seconds:
                self._episodes.append(now)
                self._raise_counted = True
                self._prune(now)
            count = len(self._episodes)
            if not self._active:
                if duration >= threshold.hand_sustained_seconds:
                    self._activate(
                        f"Hand visible above the desk / near the head for {duration:.1f} s "
                        "(visible wrists only)",
                        strength=min(1.0, duration / max(0.1, threshold.hand_sustained_seconds)),
                    )
                elif count >= threshold.hand_raise_episodes:
                    self._activate(
                        f"Repeated visible hand raises: {count} times within "
                        f"{threshold.hand_window_seconds:.0f} s (visible wrists only)",
                        strength=min(1.0, count / float(threshold.hand_raise_episodes)),
                    )
            observed_for = duration
        else:
            self._raised_since = None
            self._raise_counted = False
            observed_for = 0.0
            if self._active:
                if self._normal_since is None:
                    self._normal_since = now
                if now - self._normal_since >= threshold.return_clear_seconds:
                    self._active = False
                    self._detail = ""
                    self._confidence = None
                    self._normal_since = None
            else:
                self._normal_since = None

        signal = HandSignal(
            active=self._active,
            detail=self._detail if self._active else "",
            confidence=self._confidence if self._active else None,
            episodes_in_window=len(self._episodes),
            raised_seconds=round(observed_for, 2),
        )
        self._last_observation = observation
        self._last_signal = signal
        return observation, signal

    def _activate(self, detail: str, strength: float) -> None:
        if not self._active:
            self._active = True
            self._detail = detail
            self._confidence = round(float(np.clip(0.68 + 0.24 * strength, 0.0, 0.94)), 3)

    def _prune(self, now: float) -> None:
        window = self.thresholds.hand_window_seconds
        while self._episodes and now - self._episodes[0] > window:
            self._episodes.popleft()

    def status(self) -> HandSignal:
        return self._last_signal
