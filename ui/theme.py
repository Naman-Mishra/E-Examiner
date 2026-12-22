"""Shared colours, fonts, and small UI helpers for the CustomTkinter screens."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import customtkinter as ctk
from PIL import Image

import config
from config import COLORS

FONT_FAMILY = "Segoe UI"

LEVEL_PALETTE = {
    "ok": (COLORS["green"], COLORS["green_soft"]),
    "warn": (COLORS["amber"], COLORS["amber_soft"]),
    "alert": (COLORS["red"], COLORS["red_soft"]),
    "neutral": (COLORS["muted"], COLORS["card_alt"]),
}


def ui_font(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(family=FONT_FAMILY, size=size, weight=weight)


def make_card(parent: Any, **kwargs: Any) -> ctk.CTkFrame:
    options: dict[str, Any] = {
        "fg_color": COLORS["card"],
        "corner_radius": 14,
        "border_width": 1,
        "border_color": COLORS["border"],
    }
    options.update(kwargs)
    return ctk.CTkFrame(parent, **options)


def make_button(parent: Any, text: str, command: Callable[[], Any], kind: str = "primary", **kwargs: Any) -> ctk.CTkButton:
    styles = {
        "primary": {
            "fg_color": COLORS["accent"],
            "hover_color": COLORS["accent_hover"],
            "text_color": COLORS["button_text_dark"],
            "border_width": 0,
        },
        "secondary": {
            "fg_color": COLORS["card_alt"],
            "hover_color": COLORS["card_hover"],
            "text_color": COLORS["text"],
            "border_width": 1,
            "border_color": COLORS["border"],
        },
        "ghost": {
            "fg_color": "transparent",
            "hover_color": COLORS["card_alt"],
            "text_color": COLORS["muted"],
            "border_width": 0,
        },
        "outline": {
            "fg_color": "transparent",
            "hover_color": COLORS["accent_soft"],
            "text_color": COLORS["accent"],
            "border_width": 1,
            "border_color": COLORS["accent"],
        },
        "danger": {
            "fg_color": COLORS["red_soft"],
            "hover_color": "#5A2630",
            "text_color": COLORS["red"],
            "border_width": 1,
            "border_color": "#7F3340",
        },
    }
    options: dict[str, Any] = {
        "height": 40,
        "corner_radius": 10,
        "font": ui_font(13, "bold"),
    }
    options.update(styles.get(kind, styles["primary"]))
    options.update(kwargs)
    return ctk.CTkButton(parent, text=text, command=command, **options)


def page_header(parent: Any, title: str, subtitle: str = "") -> ctk.CTkFrame:
    """Create a consistent page header. Returns the header frame for right-side actions."""
    header = ctk.CTkFrame(parent, fg_color="transparent")
    header.pack(fill="x", padx=26, pady=(20, 10))
    left = ctk.CTkFrame(header, fg_color="transparent")
    left.pack(side="left", fill="x", expand=True)
    ctk.CTkLabel(
        left, text=title, font=ui_font(25, "bold"), text_color=COLORS["text"], anchor="w"
    ).pack(anchor="w")
    if subtitle:
        ctk.CTkLabel(
            left,
            text=subtitle,
            font=ui_font(12),
            text_color=COLORS["muted"],
            anchor="w",
            justify="left",
            wraplength=780,
        ).pack(anchor="w", pady=(3, 0))
    return header


def load_logo(width: int = 44, height: int = 44) -> ctk.CTkImage | None:
    try:
        image = Image.open(config.LOGO_PATH).convert("RGBA")
        image = image.resize((width * 2, height * 2), Image.Resampling.LANCZOS)
        return ctk.CTkImage(light_image=image, dark_image=image, size=(width, height))
    except Exception:
        return None


def level_palette(level: str) -> tuple[str, str]:
    return LEVEL_PALETTE.get(level, LEVEL_PALETTE["neutral"])


def format_clock(seconds: Any) -> str:
    try:
        total = int(round(max(0.0, float(seconds))))
    except (TypeError, ValueError):
        total = 0
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_short_duration(seconds: Any) -> str:
    if seconds is None:
        return "—"
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "—"
    if value < 60:
        return f"{value:.1f} s"
    minutes = int(value // 60)
    remainder = int(round(value - minutes * 60))
    if remainder == 60:
        minutes += 1
        remainder = 0
    return f"{minutes}m {remainder:02d}s"


def format_confidence(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "—"


def open_local_path(path: Path | str) -> bool:
    """Open a file or folder in the operating system's default application."""
    target = Path(path)
    if not target.exists():
        return False
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return True
    except Exception:
        return False


def clear_children(widget: Any) -> None:
    for child in widget.winfo_children():
        child.destroy()


def fit_image(image: Image.Image, width: int, height: int, background: tuple[int, int, int] = (5, 11, 20)) -> Image.Image:
    """Fit an image inside (width, height) with letterbox bars; never distorts it."""
    source = image.convert("RGB") if image.mode != "RGB" else image
    canvas = Image.new("RGB", (int(width), int(height)), background)
    if source.width <= 0 or source.height <= 0:
        return canvas
    scale = min(width / float(source.width), height / float(source.height))
    new_w = max(1, int(round(source.width * scale)))
    new_h = max(1, int(round(source.height * scale)))
    resized = source.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas.paste(resized, ((int(width) - new_w) // 2, (int(height) - new_h) // 2))
    return canvas
