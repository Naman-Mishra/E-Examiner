"""Entry point for eExaminer.

Run from the project folder:
    python main.py
    python main.py --setup-models
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import logging.handlers
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

REQUIRED_MODULES = [
    ("cv2", "opencv-python"),
    ("mediapipe", "mediapipe"),
    ("ultralytics", "ultralytics"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("openpyxl", "openpyxl"),
    ("customtkinter", "customtkinter"),
    ("PIL", "Pillow"),
    ("torch", "torch"),
    ("insightface", "insightface"),
    ("onnxruntime", "onnxruntime"),
]


def missing_dependencies() -> list[str]:
    missing: list[str] = []
    for module_name, package_name in REQUIRED_MODULES:
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)
    return missing


def _show_message(title: str, message: str, error: bool = True) -> None:
    """Show a native dialog when Tk is usable; otherwise keep the console message."""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        if error:
            messagebox.showerror(title, message, parent=root)
        else:
            messagebox.showinfo(title, message, parent=root)
        root.destroy()
    except Exception:
        pass


def _configure_logging() -> None:
    import config

    config.ensure_directories()
    handler = logging.handlers.RotatingFileHandler(
        config.LOG_PATH, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, console], force=True)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


def _run_setup_models() -> int:
    try:
        from scripts.download_models import download_all_models

        paths = download_all_models()
    except Exception as exc:
        print(f"Model setup failed: {exc}")
        logging.getLogger(__name__).exception("Model setup failed")
        _show_message("Model setup failed", str(exc))
        return 1
    message = "YOLO models are ready:\n" + "\n".join(str(path) for path in paths)
    print(message)
    _show_message("Model setup complete", message, error=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="eExaminer - Examination Management & Monitoring"
    )
    parser.add_argument(
        "--setup-models",
        action="store_true",
        help="Download the YOLO object and pose models into the models folder and exit.",
    )
    parser.add_argument("--version", action="store_true", help="Print the application version and exit.")
    args = parser.parse_args(argv)

    if args.version:
        import config

        print(f"{config.APP_NAME} {config.APP_VERSION}")
        return 0

    missing = missing_dependencies()
    if missing:
        message = (
            "The following required Python packages are missing:\n  - "
            + "\n  - ".join(missing)
            + "\n\nOpen a terminal in the project folder and run:\n"
            "  python -m pip install -r requirements.txt"
        )
        print(message)
        _show_message("eExaminer - missing dependencies", message)
        return 1

    _configure_logging()
    log = logging.getLogger("main")

    if args.setup_models:
        return _run_setup_models()

    try:
        import customtkinter as ctk
        import config

        config.ensure_directories()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        from ui.app import ExamMonitorApp

        app = ExamMonitorApp()
    except Exception as exc:
        log.exception("Application failed to start")
        _show_message(
            "eExaminer could not start",
            f"The application could not be started.\n\n{exc}\n\nSee data/app.log for details.",
        )
        return 1

    try:
        app.mainloop()
    except KeyboardInterrupt:
        log.info("Application interrupted by user")
    except Exception as exc:
        log.exception("Unexpected application error")
        _show_message(
            "eExaminer - unexpected error",
            f"An unexpected error occurred.\n\n{exc}\n\nSee data/app.log for details.",
        )
        return 1
    finally:
        try:
            if app.controller is not None:
                app.controller.stop(timeout=3.0)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
