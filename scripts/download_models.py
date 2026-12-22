"""Download the pretrained YOLO models used for phone objects and classroom pose tracking.

Usage (from the project folder):
    python scripts/download_models.py
    python scripts/download_models.py --force
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import (  # noqa: E402
    MODELS_DIR,
    POSE_MODEL_NAME,
    POSE_MODEL_PATH,
    YOLO_MODEL_NAME,
    YOLO_MODEL_PATH,
    ensure_directories,
)

MIN_MODEL_BYTES = 1_000_000
RELEASE_URLS = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}",
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/{name}",
)


def _valid_model_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size >= MIN_MODEL_BYTES


def _download_model(
    destination: Path,
    model_name: str,
    force: bool,
    label: str,
) -> Path:
    ensure_directories()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _valid_model_file(destination) and not force:
        return destination
    if destination.exists() and force:
        destination.unlink()

    errors: list[str] = []

    # Preferred route: let Ultralytics download its own official weights.
    try:
        from ultralytics import YOLO

        previous_cwd = Path.cwd()
        try:
            os.chdir(destination.parent)
            model = YOLO(model_name)
        finally:
            os.chdir(previous_cwd)
        if not _valid_model_file(destination):
            checkpoint = getattr(model, "ckpt_path", None)
            if checkpoint and Path(checkpoint).is_file() and Path(checkpoint).resolve() != destination.resolve():
                shutil.copy2(checkpoint, destination)
    except Exception as exc:  # network or package error; try direct download next
        errors.append(f"Ultralytics download: {exc}")

    # Fallback: direct HTTPS download of the official release asset.
    if not _valid_model_file(destination):
        for template in RELEASE_URLS:
            url = template.format(name=model_name)
            temp_path = destination.with_suffix(".pt.part")
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "SmartExamMonitor/2.0"})
                with urllib.request.urlopen(request, timeout=60) as response, open(temp_path, "wb") as handle:
                    shutil.copyfileobj(response, handle)
                if _valid_model_file(temp_path):
                    temp_path.replace(destination)
                    break
                temp_path.unlink(missing_ok=True)
                errors.append(f"{url}: downloaded file was too small")
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    if not _valid_model_file(destination):
        detail = "\n".join(f"  - {item}" for item in errors[-3:]) or "  - unknown download error"
        raise RuntimeError(
            f"Could not download {model_name} ({label}).\n{detail}\n\n"
            "Check the internet connection and try again. You can also download "
            f"'{model_name}' manually from the Ultralytics GitHub releases page and save it as:\n"
            f"  {destination}"
        )
    return destination


def download_yolo_model(
    dest: Path | str = YOLO_MODEL_PATH,
    model_name: str = YOLO_MODEL_NAME,
    force: bool = False,
) -> Path:
    """Ensure ``models/yolo11n.pt`` (phone/object detection) exists and return its path."""
    return _download_model(Path(dest), model_name, force, "object detection")


def download_pose_model(
    dest: Path | str = POSE_MODEL_PATH,
    model_name: str = POSE_MODEL_NAME,
    force: bool = False,
) -> Path:
    """Ensure ``models/yolo11n-pose.pt`` (classroom pose tracking) exists and return its path."""
    return _download_model(Path(dest), model_name, force, "pose tracking")


def download_all_models(force: bool = False) -> list[Path]:
    """Download every YOLO model the application needs."""
    return [
        download_yolo_model(force=force),
        download_pose_model(force=force),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the YOLO object and pose models.")
    parser.add_argument("--force", action="store_true", help="Download again even if a model already exists.")
    args = parser.parse_args()
    try:
        paths = download_all_models(force=args.force)
    except Exception as exc:
        print(f"Download failed: {exc}")
        return 1
    for path in paths:
        print(f"Model ready: {path} ({path.stat().st_size / 1_000_000:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
