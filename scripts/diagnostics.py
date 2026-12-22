"""Camera and performance diagnostics for eExaminer.

Measures the parts of the pipeline on this computer:

* webcam open time, delivered resolution and FPS
* Attendify attendance and face-gallery availability
* face detection / recognition time per pass
* multi-person pose tracking time per pass (YOLO Pose + ByteTrack)
* posture and visible-hand analysis time per pass
* visible phone / object detection time per pass
* tracking, seat occupancy, and event generation through the engine
* live feed rendering (resize) time per frame
* memory, CPU, and GPU availability

It then estimates whether this computer is suitable for 20-25 students in one
wide-angle frame and explains the trade-off of a 4K webcam.

Usage (from the project folder):
    python scripts/diagnostics.py
    python scripts/diagnostics.py --skip-camera
    python scripts/diagnostics.py --seconds 4 --json diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402
from config import AppSettings, posture_thresholds_for  # noqa: E402
from database.database import Database  # noqa: E402
from detection.object_detection import ClassroomObjectDetector  # noqa: E402
from detection.pose_tracker import YoloPoseTracker  # noqa: E402
from detection.posture_analysis import PostureAnalyzer  # noqa: E402
from integration.attendance import load_attendance_snapshot  # noqa: E402
from integration.face_identity import (  # noqa: E402
    FaceIdentityEngine,
    load_attendance_recognizer,
    load_face_gallery,
)
from monitoring.classroom_map import ClassroomMap  # noqa: E402
from monitoring.monitoring_controller import (  # noqa: E402
    CameraError,
    MonitoringController,
    open_camera,
)


def _ms(values: list[float]) -> float:
    return round(statistics.mean(values) * 1000.0, 1) if values else 0.0


def _timer(fn, repeats: int = 3) -> tuple[float, object]:
    times: list[float] = []
    result = None
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return _ms(times), result


def _memory_mb() -> dict[str, float]:
    try:
        import psutil  # type: ignore

        process = psutil.Process(os.getpid())
        return {
            "process_rss_mb": round(process.memory_info().rss / (1024 * 1024), 1),
            "system_memory_used_mb": round(psutil.virtual_memory().used / (1024 * 1024), 1),
            "system_memory_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 1),
            "cpu_percent": round(process.cpu_percent(interval=0.2), 1),
        }
    except Exception:
        return {"process_rss_mb": -1.0, "note": "psutil not installed"}


def _gpu_info() -> dict[str, object]:
    try:
        import torch  # type: ignore

        cuda = bool(torch.cuda.is_available())
        name = torch.cuda.get_device_name(0) if cuda else ""
        return {"torch_version": torch.__version__, "cuda_available": cuda, "gpu": name or "CPU only"}
    except Exception as exc:
        return {"torch_version": "unavailable", "cuda_available": False, "gpu": f"unknown ({exc})"}


def _camera_section(settings: AppSettings, seconds: float) -> dict[str, object]:
    info: dict[str, object] = {}
    if not settings.face_recognition_enabled:
        info["note"] = "Face recognition is disabled in settings."
    with tempfile.TemporaryDirectory(prefix="exam_diag_") as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "diag.db")
        classroom = ClassroomMap()
        classroom.generate_grid(1, 1)
        classroom.assign("R1C1", "DIAG-1", "Diagnostic Student")
        session_id = db.create_session(
            "CLASSROOM", "Diagnostic session", "Performance Diagnostic", 5,
            settings=settings.to_dict(), status="initializing",
            subject="Diagnostics", reading_time_minutes=1,
            attendance_source="diagnostic roster",
            roster=[{
                "student_id": "DIAG-1", "name": "Diagnostic Student",
                "attendance_status": "Not marked", "seat_id": "R1C1",
                "seat_label": classroom.seat_label("R1C1"),
            }],
            classroom=True,
        )
        controller = MonitoringController(
            db, session_id, settings, classroom_map=classroom,
            recordings_dir=tmp_path / "recordings",
        )
        started = time.perf_counter()
        controller.start()
        deadline = time.monotonic() + 90.0
        snap: dict = {}
        while time.monotonic() < deadline:
            snap = controller.get_snapshot()
            if snap.get("fatal_error") or snap.get("phase") in ("attendance", "ended"):
                break
            time.sleep(0.1)
        info["engine_and_camera_init_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        info["attendance_phase_reached"] = snap.get("phase") == "attendance"
        info["fatal_error"] = snap.get("fatal_error", "")
        info["face_recognition_available"] = snap.get("face_recognition_available")
        info["phone_model_available"] = snap.get("phone_model_available")

        attendance_times: list[float] = []
        monitoring_times: list[float] = []
        monitoring_fps: list[float] = []
        if info["attendance_phase_reached"]:
            end = time.monotonic() + min(2.0, max(0.5, seconds / 2.0))
            while time.monotonic() < end:
                attendance_times.append(time.perf_counter())
                time.sleep(0.05)
            controller.start_reading()
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                time.sleep(0.05)
            controller.start_monitoring()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                snap = controller.get_snapshot()
                if snap.get("phase") == "monitoring" or snap.get("phase") == "ended":
                    break
                time.sleep(0.1)
            end = time.monotonic() + max(1.0, seconds)
            while time.monotonic() < end:
                monitoring_times.append(time.perf_counter())
                snap = controller.get_snapshot()
                if snap.get("fps"):
                    monitoring_fps.append(float(snap["fps"]))
                if snap.get("phase") == "ended":
                    break
                time.sleep(0.1)
            info["attendance_phase_polls"] = len(attendance_times)
            info["monitoring_polls"] = len(monitoring_times)
            info["monitoring_processing_fps"] = round(
                sum(monitoring_fps) / len(monitoring_fps), 1
            ) if monitoring_fps else 0.0
            info["attendance_counts"] = snap.get("attendance_counts")
            info["events_generated"] = snap.get("total_events")
        stopped = controller.stop(timeout=15.0)
        info["stop_clean"] = bool(stopped)
        info["session_status"] = (db.get_session(session_id) or {}).get("status")
    return info


def run_diagnostics(skip_camera: bool = False, seconds: float = 3.0) -> dict[str, object]:
    settings = AppSettings().clamped()
    width, height = config.camera_dimensions(settings.camera_resolution)
    report: dict[str, object] = {
        "app": f"{config.APP_NAME} {config.APP_VERSION}",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "settings": {
            "camera_index": settings.camera_index,
            "camera_resolution": settings.camera_resolution,
            "face_recognition_enabled": settings.face_recognition_enabled,
            "recording_enabled": settings.recording_enabled,
            "posture_sensitivity": settings.posture_sensitivity,
        },
    }
    report["memory_and_cpu"] = _memory_mb()
    report["gpu"] = _gpu_info()

    # ---- Attendify integration -------------------------------------------
    try:
        snapshot = load_attendance_snapshot(settings.attendance_source_path)
        report["attendify"] = {
            "available": snapshot.available,
            "kind": snapshot.kind,
            "students": snapshot.total_count,
            "present_today": snapshot.present_count,
            "error": snapshot.error,
        }
    except Exception as exc:
        report["attendify"] = {"available": False, "error": str(exc)}
    module, recognizer_error = load_attendance_recognizer()
    gallery = load_face_gallery(settings.attendance_source_path or None)
    report["face_gallery"] = {
        "available": gallery.available,
        "enrolled_samples": gallery.count,
        "recognizer_loaded": module is not None,
        "error": recognizer_error or gallery.error,
    }

    # ---- Webcam ----------------------------------------------------------
    frames: list[np.ndarray] = []
    camera_info: dict[str, object] = {"requested_resolution": f"{width}x{height}"}
    if not skip_camera:
        cap = None
        try:
            open_started = time.perf_counter()
            cap = open_camera(settings.camera_index, width, height)
            camera_info["open_ms"] = round((time.perf_counter() - open_started) * 1000.0, 1)
            camera_info["actual_width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            camera_info["actual_height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            camera_info["reported_fps"] = round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 1)
            end = time.monotonic() + max(1.0, seconds)
            read_times: list[float] = []
            while time.monotonic() < end:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                read_times.append(time.perf_counter() - t0)
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                frames.append(frame)
            camera_info["frames_read"] = len(frames)
            camera_info["read_ms_avg"] = _ms(read_times)
            camera_info["measured_fps"] = round(len(frames) / max(0.001, sum(read_times) + 0.0), 1) if read_times else 0.0
        except CameraError as exc:
            camera_info["error"] = str(exc)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    report["webcam"] = camera_info

    test_frame = frames[0] if frames else np.zeros((height, width, 3), dtype=np.uint8)
    test_shape = test_frame.shape

    # ---- Face detection / recognition ------------------------------------
    face_info: dict[str, object] = {"available": False}
    try:
        engine = FaceIdentityEngine(
            attendance_source=settings.attendance_source_path or None,
            threshold=settings.face_match_threshold,
            enabled=settings.face_recognition_enabled,
        )
        if engine.load():
            face_ms, matches = _timer(lambda: engine.detect(test_frame), repeats=2)
            face_info = {
                "available": True,
                "gallery_samples": engine.gallery_count,
                "detect_ms_per_pass": face_ms,
                "faces_on_test_frame": len(matches or []),
                "cadence_every_n_frames": config.FACE_INTERVAL_FRAMES,
            }
        else:
            face_info = {"available": False, "error": engine.error}
    except Exception as exc:
        face_info = {"available": False, "error": str(exc)}
    report["face_detection"] = face_info

    # ---- Multi-person pose + tracking ------------------------------------
    pose_info: dict[str, object] = {"available": False}
    pose = None
    try:
        pose = YoloPoseTracker(confidence=settings.pose_confidence)
        pose.load()
        pose_ms, pose_result = _timer(lambda: pose.process(test_frame), repeats=2)
        pose_info = {
            "available": True,
            "model": config.POSE_MODEL_NAME,
            "pose_ms_per_pass": pose_ms,
            "people_on_test_frame": getattr(pose_result, "count", 0),
            "max_pose_people": config.MAX_POSE_PEOPLE,
            "cadence_every_n_frames": config.POSE_INTERVAL_FRAMES,
            "tracking": "YOLO Pose + ByteTrack temporary track IDs",
        }
    except Exception as exc:
        pose_info = {"available": False, "error": str(exc)}
    report["pose_tracking"] = pose_info

    # ---- Posture and visible-hand analysis --------------------------------
    cfg = posture_thresholds_for(settings.posture_sensitivity)
    report["posture_and_hands"] = {
        "pose_keypoints": 17,
        "hand_landmarks": "visible wrists from pose keypoints only (hidden hands are not analysed)",
        "sustained_seconds": cfg.sustained_seconds,
        "hand_raise_episodes": cfg.hand_raise_episodes,
        "hand_sustained_seconds": cfg.hand_sustained_seconds,
        "seat_absence_seconds": cfg.seat_absence_seconds,
        "association_conflict_seconds": cfg.association_conflict_seconds,
    }
    try:
        analyzer = PostureAnalyzer(cfg)
        people = getattr(pose_result, "people", []) if pose is not None else []

        def _posture_pass():
            return analyzer.update(1.0, people, test_shape)

        posture_ms, _ = _timer(_posture_pass, repeats=5)
        report["posture_and_hands"]["analysis_ms_per_pass"] = posture_ms
        report["posture_and_hands"]["people_analysed_on_test_frame"] = len(people)
    except Exception as exc:
        report["posture_and_hands"]["analysis_error"] = str(exc)
    finally:
        if pose is not None:
            try:
                pose.close()
            except Exception:
                pass

    # ---- Phone / object detection ----------------------------------------
    object_info: dict[str, object] = {"available": False}
    try:
        detector = ClassroomObjectDetector(phone_confidence=settings.phone_confidence_threshold)
        detector.load()
        object_ms, object_result = _timer(lambda: detector.detect(test_frame), repeats=2)
        object_info = {
            "available": True,
            "model": config.YOLO_MODEL_NAME,
            "detect_ms_per_pass": object_ms,
            "phones_on_test_frame": len(getattr(object_result, "phones", []) or []),
            "cadence_every_n_frames": config.OBJECT_INTERVAL_FRAMES,
        }
    except Exception as exc:
        object_info = {"available": False, "error": str(exc)}
    report["phone_detection"] = object_info

    # ---- Feed rendering ---------------------------------------------------
    render_times: list[float] = []
    frame_for_render = frames[-1] if frames else test_frame
    for _ in range(5):
        t0 = time.perf_counter()
        rgb = frame_for_render[:, :, ::-1].copy()
        image = Image.fromarray(rgb).resize((640, 360), Image.Resampling.BILINEAR)
        _ = image.tobytes()
        render_times.append(time.perf_counter() - t0)
    report["feed_rendering"] = {
        "render_ms_per_frame": _ms(render_times),
        "display_size": "640x360",
    }

    # ---- Controller / event generation -----------------------------------
    report["controller_run"] = _camera_section(settings, seconds)

    # ---- Suitability estimate --------------------------------------------
    budget_ms = 1000.0 / max(1, config.CAMERA_FPS)
    pose_ms = float(pose_info.get("pose_ms_per_pass", 0.0) or 0.0)
    object_ms = float(object_info.get("detect_ms_per_pass", 0.0) or 0.0)
    face_ms = float(face_info.get("detect_ms_per_pass", 0.0) or 0.0)
    per_frame_ms = (
        pose_ms / max(1, config.POSE_INTERVAL_FRAMES)
        + object_ms / max(1, config.OBJECT_INTERVAL_FRAMES)
        + face_ms / max(1, config.FACE_INTERVAL_FRAMES)
        + float(report["feed_rendering"].get("render_ms_per_frame", 0.0))
    )
    measured_fps = float(camera_info.get("measured_fps", 0.0) or 0.0)
    gpu_available = bool(report["gpu"].get("cuda_available"))
    suitable_20_25 = per_frame_ms < budget_ms * 1.6
    run_info = report.get("controller_run") or {}
    processing_fps = float(run_info.get("monitoring_processing_fps", 0.0) or 0.0)
    report["suitability"] = {
        "frame_budget_ms_at_30fps": round(budget_ms, 1),
        "estimated_work_per_captured_frame_ms": round(per_frame_ms, 1),
        "webcam_measured_fps": measured_fps,
        "measured_processing_fps": processing_fps,
        "gpu_available": gpu_available,
        "note": (
            "Pose, object, and face passes are spread over different frames, so the average work per frame "
            "is the useful figure. A single wide-angle camera with 20-25 students can see several small faces "
            "and partially blocked bodies; seating distance and camera placement matter more than pixel count. "
            "If processing FPS is below the camera FPS, lower the capture resolution or run pose/object passes "
            "less often; detection still covers all visible people in each processed frame."
        ),
        "suitable_for_20_25_students_on_this_computer": bool(suitable_20_25),
        "4k_webcam_advice": (
            "A 4K webcam can help distant faces only when the lens covers the whole room with enough light and "
            "the USB/CPU path sustains it. Higher resolution also raises memory, heat, and frame-resize cost, "
            "and does not remove occlusion by other students or hidden objects. Prefer a good wide-angle 1080p "
            "camera with a stable 30 FPS feed and clear face sizes for 20-25 students; test 1920x1080 first."
        ),
    }
    return report


def _print_report(report: dict[str, object]) -> None:
    def show(title: str, value: object) -> None:
        print(f"{title}: {value}")

    print(f"{report['app']} diagnostics")
    show("  Platform", f"{report['platform']} | Python {report['python']} | CPU cores {report['cpu_count']}")
    show("  GPU", report["gpu"])
    show("  Memory/CPU", report["memory_and_cpu"])
    show("  Attendify", report["attendify"])
    show("  Face gallery", report["face_gallery"])
    show("  Webcam", report["webcam"])
    show("  Face detection", report["face_detection"])
    show("  Pose & tracking", report["pose_tracking"])
    show("  Posture & hands", report["posture_and_hands"])
    show("  Phone detection", report["phone_detection"])
    show("  Feed rendering", report["feed_rendering"])
    show("  Controller run", report["controller_run"])
    print("Suitability")
    for key, value in (report["suitability"] or {}).items():
        print(f"  {key}: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run eExaminer camera and performance diagnostics.")
    parser.add_argument("--skip-camera", action="store_true", help="Skip the live webcam checks.")
    parser.add_argument("--seconds", type=float, default=3.0, help="Live camera measurement time.")
    parser.add_argument("--json", type=Path, default=None, help="Write the full report as JSON.")
    args = parser.parse_args()
    report = run_diagnostics(skip_camera=args.skip_camera, seconds=max(1.0, args.seconds))
    _print_report(report)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"JSON report written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
