"""Create the application logo (assets/logo.png and assets/logo.ico) with Pillow."""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402


def create_logo(size: int = 512) -> Image.Image:
    scale = 4
    s = size * scale
    image = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Rounded square with a vertical navy gradient.
    radius = int(s * 0.22)
    background = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    grad = Image.new("RGBA", (s, s))
    grad_px = grad.load()
    top = (18, 41, 72)
    bottom = (8, 17, 33)
    for y in range(s):
        t = y / max(1, s - 1)
        color = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)) + (255,)
        for x in range(s):
            grad_px[x, y] = color
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, s - 1, s - 1), radius=radius, fill=255)
    background.paste(grad, (0, 0), mask)
    image = background
    draw = ImageDraw.Draw(image)

    # Soft cyan glow ring.
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    inset = int(s * 0.055)
    glow_draw.rounded_rectangle(
        (inset, inset, s - inset, s - inset), radius=int(radius * 0.88), outline=(34, 211, 238, 170), width=int(s * 0.022)
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=s * 0.016))
    image = Image.alpha_composite(image, glow)
    draw = ImageDraw.Draw(image)

    # Ring border.
    border = int(s * 0.035)
    draw.rounded_rectangle(
        (inset, inset, s - inset, s - inset),
        radius=int(radius * 0.88),
        outline=(34, 211, 238, 255),
        width=int(s * 0.018),
    )

    # Stylised eye: two arcs meeting at the corners.
    cx, cy = s * 0.5, s * 0.5
    rx, ry = s * 0.305, s * 0.19
    upper = []
    lower = []
    for i in range(81):
        t = -1.0 + 2.0 * i / 80.0
        x = cx + t * rx
        arc = max(0.0, 1.0 - t * t) ** 0.62
        upper.append((x, cy - ry * arc))
        lower.append((x, cy + ry * 0.92 * arc))
    eye_points = upper + list(reversed(lower))
    draw.polygon(eye_points, fill=(10, 24, 43, 235))
    lw = int(s * 0.036)
    draw.line(upper, fill=(232, 246, 255, 255), width=lw, joint="curve")
    draw.line(lower, fill=(34, 211, 238, 255), width=lw, joint="curve")

    # Iris, pupil, and catch-light.
    iris_r = s * 0.128
    draw.ellipse((cx - iris_r, cy - iris_r, cx + iris_r, cy + iris_r), fill=(34, 211, 238, 255))
    inner_r = s * 0.083
    draw.ellipse((cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r), fill=(7, 20, 36, 255))
    pupil_r = s * 0.043
    draw.ellipse((cx - pupil_r, cy - pupil_r, cx + pupil_r, cy + pupil_r), fill=(34, 211, 238, 255))
    hl_r = s * 0.025
    hx, hy = cx + s * 0.045, cy - s * 0.05
    draw.ellipse((hx - hl_r, hy - hl_r, hx + hl_r, hy + hl_r), fill=(255, 255, 255, 255))

    # Small scan ticks at left and right (monitoring symbol).
    tick = int(s * 0.018)
    for offset in (-0.10, 0.0, 0.10):
        y = cy + s * offset
        draw.line((s * 0.105, y, s * 0.155, y), fill=(34, 211, 238, 230), width=tick)
        draw.line((s * 0.845, y, s * 0.895, y), fill=(34, 211, 238, 230), width=tick)

    return image.resize((size, size), Image.Resampling.LANCZOS)


def main() -> int:
    config.ensure_directories()
    logo = create_logo(512)
    png_path = config.ASSETS_DIR / "logo.png"
    ico_path = config.ASSETS_DIR / "logo.ico"
    logo.save(png_path, "PNG")
    logo.save(ico_path, "ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Logo written: {png_path}")
    print(f"Icon written: {ico_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
