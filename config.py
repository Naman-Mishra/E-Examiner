"""Central configuration for eExaminer.

All paths are relative to the project folder. Settings that a teacher can change
from the Settings screen are stored in ``data/settings.json``.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

APP_NAME = "eExaminer"
APP_SHORT_NAME = "eExaminer"
APP_TAGLINE = "Examination Management & Monitoring"
APP_VERSION = "3.0.0"

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "generated_reports"
RECORDINGS_DIR = BASE_DIR / "recordings"
MODELS_DIR = BASE_DIR / "models"

DATABASE_PATH = DATA_DIR / "exam_monitor.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
CLASSROOM_MAP_PATH = DATA_DIR / "classroom_map.json"
LOG_PATH = DATA_DIR / "app.log"
LOGO_PATH = ASSETS_DIR / "logo.png"

# Attendify (read-only integration). Its SQLite database holds student records,
# attendance rows and enrolled InsightFace embeddings.
ATTENDANCE_APP_DIR = BASE_DIR.parent.parent / "attendance"
ATTENDANCE_DB_PATH = ATTENDANCE_APP_DIR / "attendance.db"
ATTENDANCE_RECOGNIZER_PATH = ATTENDANCE_APP_DIR / "recognizer.py"

# Pretrained YOLO models
YOLO_MODEL_NAME = "yolo11n.pt"
YOLO_MODEL_PATH = MODELS_DIR / YOLO_MODEL_NAME
POSE_MODEL_NAME = "yolo11n-pose.pt"
POSE_MODEL_PATH = MODELS_DIR / POSE_MODEL_NAME

# Camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "640x480": (640, 480),
    "960x540": (960, 540),
    "1280x720": (1280, 720),
    "1920x1080": (1920, 1080),
}
DEFAULT_CAMERA_RESOLUTION = "1280x720"
PHONE_DETECTION_INTERVAL_FRAMES = 3
PHONE_IMAGE_SIZE = 416
MAX_CAMERA_INDEX_TO_SCAN = 4
MAX_POSE_PEOPLE = 40

# Classroom processing cadence (frames are still captured at camera speed)
POSE_INTERVAL_FRAMES = 2          # run multi-person pose every Nth captured frame
OBJECT_INTERVAL_FRAMES = 4        # run object detection every Nth captured frame
FACE_INTERVAL_FRAMES = 8          # run face recognition every Nth captured frame
FACE_DETECTION_SIZE = 640         # InsightFace detection size (pixels)
FACE_CONFIRM_FRAMES = 2           # consistent face matches needed to confirm an identity
IDENTITY_GRACE_SECONDS = 2.0      # keep an identity while track continuity is reliable
IDENTITY_TRACK_IOU_MIN = 0.05     # continuity check between processed pose frames
IDENTITY_CONFIDENCE_STRONG = 0.75 # strong match confirmation ratio
ATTENDANCE_STRONG_CONFIDENCE = 0.80   # single strong face match auto-marks present
ATTENDANCE_CONFIRM_FRAMES = 2         # consistent matches needed for automatic attendance
EVENT_RECORDING_MAX_WIDTH = 640   # clips are stored at most this wide to save memory
RECORDING_FPS_FALLBACK = 20.0
RECORDING_MAX_BUFFER_SECONDS = 10.0
RECORDING_MAX_POST_SECONDS = 10.0
RECORDING_RETENTION_MAX_DAYS = 365

# Privacy / honest limitation notices shown in the GUI
UNDER_DESK_LIMITATION = (
    "A webcam cannot see objects hidden under a desk or behind a person. "
    "Only visible signals are reported as review indicators."
)


def ensure_directories() -> None:
    """Create the folders the application writes to, if they do not exist."""
    for folder in (ASSETS_DIR, DATA_DIR, MODELS_DIR, REPORTS_DIR, RECORDINGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def camera_dimensions(resolution: str) -> tuple[int, int]:
    """Return (width, height) for a resolution string such as ``960x540``."""
    return CAMERA_RESOLUTIONS.get(str(resolution), CAMERA_RESOLUTIONS[DEFAULT_CAMERA_RESOLUTION])


# ---------------------------------------------------------------------------
# Detection event definitions
# ---------------------------------------------------------------------------

# Legacy single-student categories (kept so old sessions and tests still work).
EVENT_FACE_NOT_DETECTED = "FACE_NOT_DETECTED"
EVENT_MULTIPLE_FACES = "MULTIPLE_FACES"
EVENT_REPEATED_HEAD_MOVEMENT = "REPEATED_HEAD_MOVEMENT"
EVENT_SUSTAINED_GAZE_DEVIATION = "SUSTAINED_GAZE_DEVIATION"
EVENT_MOBILE_PHONE = "MOBILE_PHONE_DETECTED"

# Classroom monitoring categories.
EVENT_SUSTAINED_DOWNWARD_HEAD = "SUSTAINED_DOWNWARD_HEAD"
EVENT_REPEATED_SIDEWAYS_HEAD = "REPEATED_SIDEWAYS_HEAD"
EVENT_UNUSUAL_BODY_POSTURE = "UNUSUAL_BODY_POSTURE"
EVENT_REPEATED_HAND_MOVEMENT = "REPEATED_HAND_MOVEMENT"
EVENT_MULTIPLE_PEOPLE = "MULTIPLE_PEOPLE"
EVENT_OUTSIDE_REGION = "OUTSIDE_MONITORING_REGION"
EVENT_INSUFFICIENT_VISIBILITY = "INSUFFICIENT_CAMERA_VISIBILITY"
EVENT_UNCERTAIN_ASSOCIATION = "UNCERTAIN_STUDENT_ASSOCIATION"

EVENT_TYPES = (
    EVENT_FACE_NOT_DETECTED,
    EVENT_MULTIPLE_FACES,
    EVENT_REPEATED_HEAD_MOVEMENT,
    EVENT_SUSTAINED_GAZE_DEVIATION,
    EVENT_MOBILE_PHONE,
    EVENT_SUSTAINED_DOWNWARD_HEAD,
    EVENT_REPEATED_SIDEWAYS_HEAD,
    EVENT_UNUSUAL_BODY_POSTURE,
    EVENT_REPEATED_HAND_MOVEMENT,
    EVENT_MULTIPLE_PEOPLE,
    EVENT_OUTSIDE_REGION,
    EVENT_INSUFFICIENT_VISIBILITY,
    EVENT_UNCERTAIN_ASSOCIATION,
)

EVENT_LABELS = {
    EVENT_FACE_NOT_DETECTED: "Face not detected",
    EVENT_MULTIPLE_FACES: "Multiple faces detected",
    EVENT_REPEATED_HEAD_MOVEMENT: "Repeated head movement",
    EVENT_SUSTAINED_GAZE_DEVIATION: "Sustained gaze deviation",
    EVENT_MOBILE_PHONE: "Mobile phone detected",
    EVENT_SUSTAINED_DOWNWARD_HEAD: "Sustained downward head movement",
    EVENT_REPEATED_SIDEWAYS_HEAD: "Repeated sideways head movement",
    EVENT_UNUSUAL_BODY_POSTURE: "Unusual body posture",
    EVENT_REPEATED_HAND_MOVEMENT: "Repeated hand movement",
    EVENT_MULTIPLE_PEOPLE: "Multiple people detected",
    EVENT_OUTSIDE_REGION: "Student outside monitoring region",
    EVENT_INSUFFICIENT_VISIBILITY: "Insufficient camera visibility",
    EVENT_UNCERTAIN_ASSOCIATION: "Uncertain student association",
}

EVENT_DESCRIPTIONS = {
    EVENT_FACE_NOT_DETECTED: "The student's face was outside the camera view for a sustained period.",
    EVENT_MULTIPLE_FACES: "More than one face was visible in the camera frame.",
    EVENT_REPEATED_HEAD_MOVEMENT: "Repeated or sustained head turns away from the usual forward position.",
    EVENT_SUSTAINED_GAZE_DEVIATION: "Gaze stayed away from the usual forward direction for a sustained period.",
    EVENT_MOBILE_PHONE: "A visible object classified as a mobile phone was detected in the camera frame.",
    EVENT_SUSTAINED_DOWNWARD_HEAD: "A student's head stayed lowered towards the desk for a sustained period.",
    EVENT_REPEATED_SIDEWAYS_HEAD: "A student turned their head sideways repeatedly within a short time.",
    EVENT_UNUSUAL_BODY_POSTURE: "Sustained leaning, shoulder tilt, or a clear change from the student's usual sitting posture.",
    EVENT_REPEATED_HAND_MOVEMENT: "A student repeatedly raised a visible hand or wrist away from the desk area.",
    EVENT_MULTIPLE_PEOPLE: "More than one person was detected in the same seat region.",
    EVENT_OUTSIDE_REGION: "No student was detected in an assigned seat region for a sustained period.",
    EVENT_INSUFFICIENT_VISIBILITY: "A person was only partly visible or too far away for reliable body analysis.",
    EVENT_UNCERTAIN_ASSOCIATION: "Face identity and seat, or repeated face matches, did not agree. A teacher must confirm the student.",
}

# Review labels. No event is ever labelled as cheating.
REVIEW_NORMAL = "Normal"
REVIEW_FLAGGED = "Flagged for Review"
REVIEW_TEACHER = "Requires Teacher Verification"
REVIEW_STATUSES = (REVIEW_FLAGGED, REVIEW_TEACHER, REVIEW_NORMAL)

# Debounce settings shared by the event manager and the live status display.
FACE_ABSENCE_SECONDS = 3.0        # legacy single-student rule
MULTIPLE_FACE_SECONDS = 0.6
PHONE_PRESENCE_SECONDS = 0.5
SIGNAL_SETTLE_SECONDS = 0.15       # small guard on top of the trackers' own time logic


@dataclass(frozen=True)
class EventRule:
    """Time rules for one event category."""

    min_active_seconds: float
    clear_seconds: float
    review_status: str


DEFAULT_EVENT_RULES: dict[str, EventRule] = {
    # Legacy rules (unchanged)
    EVENT_FACE_NOT_DETECTED: EventRule(FACE_ABSENCE_SECONDS, 1.0, REVIEW_FLAGGED),
    EVENT_MULTIPLE_FACES: EventRule(MULTIPLE_FACE_SECONDS, 1.0, REVIEW_TEACHER),
    EVENT_REPEATED_HEAD_MOVEMENT: EventRule(SIGNAL_SETTLE_SECONDS, 1.0, REVIEW_FLAGGED),
    EVENT_SUSTAINED_GAZE_DEVIATION: EventRule(SIGNAL_SETTLE_SECONDS, 0.8, REVIEW_FLAGGED),
    EVENT_MOBILE_PHONE: EventRule(PHONE_PRESENCE_SECONDS, 1.2, REVIEW_TEACHER),
    # Classroom rules
    EVENT_SUSTAINED_DOWNWARD_HEAD: EventRule(SIGNAL_SETTLE_SECONDS, 0.8, REVIEW_FLAGGED),
    EVENT_REPEATED_SIDEWAYS_HEAD: EventRule(SIGNAL_SETTLE_SECONDS, 0.8, REVIEW_FLAGGED),
    EVENT_UNUSUAL_BODY_POSTURE: EventRule(SIGNAL_SETTLE_SECONDS, 1.0, REVIEW_FLAGGED),
    EVENT_REPEATED_HAND_MOVEMENT: EventRule(SIGNAL_SETTLE_SECONDS, 1.0, REVIEW_FLAGGED),
    EVENT_MULTIPLE_PEOPLE: EventRule(0.8, 1.0, REVIEW_TEACHER),
    EVENT_OUTSIDE_REGION: EventRule(SIGNAL_SETTLE_SECONDS, 1.0, REVIEW_FLAGGED),
    EVENT_INSUFFICIENT_VISIBILITY: EventRule(SIGNAL_SETTLE_SECONDS, 1.0, REVIEW_FLAGGED),
    EVENT_UNCERTAIN_ASSOCIATION: EventRule(SIGNAL_SETTLE_SECONDS, 1.0, REVIEW_TEACHER),
}


# ---------------------------------------------------------------------------
# Sensitivity mapping
# ---------------------------------------------------------------------------

def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class HeadThresholds:
    """Thresholds derived from the head movement sensitivity setting (0.1 - 1.0)."""

    yaw_degrees: float
    pitch_degrees: float
    min_episode_seconds: float
    sustained_seconds: float
    repeat_count: int
    repeat_window_seconds: float
    return_clear_seconds: float = 0.8


def head_thresholds_for(sensitivity: float) -> HeadThresholds:
    """Map sensitivity to practical thresholds. Higher sensitivity = smaller triggers."""
    s = _clamp(float(sensitivity), 0.1, 1.0)
    return HeadThresholds(
        yaw_degrees=round(38.0 - 18.0 * s, 1),             # 0.55 -> 28.1 degrees
        pitch_degrees=round(32.0 - 12.0 * s, 1),           # 0.55 -> 25.4 degrees
        min_episode_seconds=round(0.50 - 0.20 * s, 2),     # very short glances are ignored
        sustained_seconds=round(3.2 - 1.4 * s, 2),         # 0.55 -> 2.43 seconds
        repeat_count=3,
        repeat_window_seconds=15.0,
    )


@dataclass(frozen=True)
class GazeThresholds:
    """Thresholds derived from the gaze sensitivity setting (0.1 - 1.0)."""

    horizontal_ratio: float
    vertical_ratio: float
    sustained_seconds: float
    return_clear_seconds: float = 0.8


def gaze_thresholds_for(sensitivity: float) -> GazeThresholds:
    """Map sensitivity to iris-position thresholds. Higher sensitivity = smaller triggers."""
    s = _clamp(float(sensitivity), 0.1, 1.0)
    return GazeThresholds(
        horizontal_ratio=round(0.16 - 0.08 * s, 3),        # 0.55 -> 0.116 of eye width
        vertical_ratio=round(0.20 - 0.10 * s, 3),          # 0.55 -> 0.145 of eye height
        sustained_seconds=round(3.0 - 1.2 * s, 2),         # 0.55 -> 2.34 seconds
    )


@dataclass(frozen=True)
class PostureThresholds:
    """Thresholds for multi-student body posture and hand analysis."""

    min_visibility: float
    min_box_height_ratio: float
    head_down_delta: float
    head_side_delta: float
    shoulder_tilt_delta_degrees: float
    lean_delta: float
    min_episode_seconds: float
    sustained_seconds: float
    repeat_count: int
    repeat_window_seconds: float
    return_clear_seconds: float
    hand_raise_episodes: int
    hand_window_seconds: float
    hand_sustained_seconds: float
    seat_absence_seconds: float
    visibility_sustained_seconds: float
    association_conflict_seconds: float
    calibration_frames: int = 20


def posture_thresholds_for(sensitivity: float) -> PostureThresholds:
    """Map posture sensitivity to thresholds. Higher sensitivity = smaller triggers."""
    s = _clamp(float(sensitivity), 0.1, 1.0)
    return PostureThresholds(
        min_visibility=round(0.62 - 0.18 * s, 3),                  # 0.55 -> 0.52
        min_box_height_ratio=round(0.11 - 0.04 * s, 3),           # 0.55 -> 0.088
        head_down_delta=round(0.48 - 0.26 * s, 3),                # 0.55 -> 0.337
        head_side_delta=round(0.62 - 0.30 * s, 3),                # 0.55 -> 0.455
        shoulder_tilt_delta_degrees=round(26.0 - 12.0 * s, 1),    # 0.55 -> 19.4 deg
        lean_delta=round(0.85 - 0.40 * s, 3),                     # 0.55 -> 0.63
        min_episode_seconds=round(0.55 - 0.25 * s, 2),            # 0.55 -> 0.41 s
        sustained_seconds=round(5.0 - 2.2 * s, 2),                # 0.55 -> 3.79 s
        repeat_count=3,
        repeat_window_seconds=20.0,
        return_clear_seconds=0.8,
        hand_raise_episodes=3,
        hand_window_seconds=20.0,
        hand_sustained_seconds=round(4.0 - 1.4 * s, 2),           # 0.55 -> 3.23 s
        seat_absence_seconds=round(7.0 - 2.0 * s, 2),             # 0.55 -> 5.9 s
        visibility_sustained_seconds=round(4.2 - 1.8 * s, 2),     # 0.55 -> 3.21 s
        association_conflict_seconds=round(3.2 - 1.4 * s, 2),     # 0.55 -> 2.43 s
    )


# ---------------------------------------------------------------------------
# Teacher-editable settings
# ---------------------------------------------------------------------------

def _finite_float(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    return default


@dataclass
class AppSettings:
    # Existing settings (kept for compatibility)
    phone_confidence_threshold: float = 0.45   # 0.20 - 0.90
    head_sensitivity: float = 0.55             # 0.10 - 1.00 (legacy single-face rules)
    gaze_sensitivity: float = 0.55             # 0.10 - 1.00 (legacy single-face rules)
    event_cooldown_seconds: float = 20.0       # 5 - 120
    camera_index: int = 0                      # 0 - 9
    # Classroom pose, identity, camera and recording settings
    pose_confidence: float = 0.30              # 0.10 - 0.90
    posture_sensitivity: float = 0.55          # 0.10 - 1.00
    face_recognition_enabled: bool = True
    face_match_threshold: float = 0.40         # 0.20 - 0.60 (existing attendance default 0.40)
    camera_resolution: str = DEFAULT_CAMERA_RESOLUTION
    recording_enabled: bool = True
    recording_pre_seconds: float = 4.0         # 1 - 10
    recording_post_seconds: float = 4.0        # 1 - 10
    recording_retention_days: int = 30         # 1 - 365
    attendance_source_path: str = ""           # empty = Attendify database
    # Live camera overlay options (configurable in the monitoring screen)
    show_skeletons: bool = True
    show_boxes: bool = True
    show_identity_labels: bool = True
    show_seat_regions: bool = False            # seat grid is hidden by default
    show_phone_boxes: bool = True
    show_hud: bool = True

    def clamped(self) -> "AppSettings":
        """Return a validated copy with every value inside its allowed range."""
        resolution = str(self.camera_resolution or "").strip().lower()
        if resolution not in CAMERA_RESOLUTIONS:
            resolution = DEFAULT_CAMERA_RESOLUTION
        source = str(self.attendance_source_path or "").strip()
        if len(source) > 300:
            source = source[:300]
        return AppSettings(
            phone_confidence_threshold=round(
                _clamp(_finite_float(self.phone_confidence_threshold, 0.45), 0.20, 0.90), 2
            ),
            head_sensitivity=round(
                _clamp(_finite_float(self.head_sensitivity, 0.55), 0.10, 1.00), 2
            ),
            gaze_sensitivity=round(
                _clamp(_finite_float(self.gaze_sensitivity, 0.55), 0.10, 1.00), 2
            ),
            event_cooldown_seconds=round(
                _clamp(_finite_float(self.event_cooldown_seconds, 20.0), 5.0, 120.0), 1
            ),
            camera_index=int(_clamp(_finite_float(self.camera_index, 0.0), 0.0, 9.0)),
            pose_confidence=round(
                _clamp(_finite_float(self.pose_confidence, 0.30), 0.10, 0.90), 2
            ),
            posture_sensitivity=round(
                _clamp(_finite_float(self.posture_sensitivity, 0.55), 0.10, 1.00), 2
            ),
            face_recognition_enabled=_as_bool(self.face_recognition_enabled, True),
            face_match_threshold=round(
                _clamp(_finite_float(self.face_match_threshold, 0.40), 0.20, 0.60), 2
            ),
            camera_resolution=resolution,
            recording_enabled=_as_bool(self.recording_enabled, True),
            recording_pre_seconds=round(
                _clamp(_finite_float(self.recording_pre_seconds, 4.0), 1.0, 10.0), 1
            ),
            recording_post_seconds=round(
                _clamp(_finite_float(self.recording_post_seconds, 4.0), 1.0, 10.0), 1
            ),
            recording_retention_days=int(
                _clamp(_finite_float(self.recording_retention_days, 30.0), 1.0, 365.0)
            ),
            attendance_source_path=source,
            show_skeletons=_as_bool(self.show_skeletons, True),
            show_boxes=_as_bool(self.show_boxes, True),
            show_identity_labels=_as_bool(self.show_identity_labels, True),
            show_seat_regions=_as_bool(self.show_seat_regions, False),
            show_phone_boxes=_as_bool(self.show_phone_boxes, True),
            show_hud=_as_bool(self.show_hud, True),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.clamped())


def load_settings(path: Path | str | None = None) -> AppSettings:
    """Load settings from JSON. Missing or damaged files fall back to defaults."""
    settings_path = Path(path) if path is not None else SETTINGS_PATH
    defaults = AppSettings()
    if not settings_path.exists():
        return defaults
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return defaults
        known = {f.name for f in fields(AppSettings)}
        values = {k: v for k, v in raw.items() if k in known}
        return AppSettings(**values).clamped()
    except (OSError, ValueError, TypeError):
        return defaults


def save_settings(settings: AppSettings, path: Path | str | None = None) -> AppSettings:
    """Validate and save settings atomically. Returns the saved settings."""
    settings_path = Path(path) if path is not None else SETTINGS_PATH
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    clean = settings.clamped()
    tmp_path = settings_path.with_suffix(settings_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(clean.to_dict(), indent=2), encoding="utf-8")
    tmp_path.replace(settings_path)
    return clean


# UI colour palette: dark navy with cyan / turquoise accents
COLORS = {
    "bg": "#070D18",
    "sidebar": "#0A1220",
    "card": "#0F1A2E",
    "card_alt": "#152441",
    "card_hover": "#1D3154",
    "border": "#1E3355",
    "text": "#EAF2FC",
    "muted": "#93A8C6",
    "dim": "#6A7F9E",
    "accent": "#22D3EE",
    "accent_hover": "#38BDF8",
    "accent_soft": "#0E3548",
    "accent_2": "#2DD4BF",
    "accent_2_soft": "#0D3A37",
    "green": "#34D399",
    "green_soft": "#0F3A30",
    "amber": "#FBBF24",
    "amber_soft": "#3A2F12",
    "red": "#F87171",
    "red_soft": "#3D1B22",
    "purple": "#A78BFA",
    "purple_soft": "#2A2148",
    "blue": "#60A5FA",
    "blue_soft": "#152A4A",
    "button_text_dark": "#04202B",
}
