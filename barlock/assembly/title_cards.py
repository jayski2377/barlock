"""Reusable Broadcast Music Video Title Screen Renderer (`barlock/assembly/title_cards.py`).

Supports old-school MTV right-aligned (or left-aligned) stacked broadcast credits paired with
modern GTA 6 Vice City sunset neon gradients and vertical accent bar across both 16:9 (`1920x1080`)
and 9:16 (`1080x1920`) vertical reels (cleanly above Reels/TikTok/Shorts UI safe areas).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


class TitleCardStyle(str, Enum):
    MTV_GTA6 = "mtv_gta6"
    MTV_CLASSIC = "mtv_classic"


class TitleCardCorner(str, Enum):
    BOTTOM_RIGHT = "bottom_right"
    BOTTOM_LEFT = "bottom_left"


@dataclass(frozen=True)
class TitleCardSpec:
    artist_name: str
    song_title: str
    credit_line: str = ""
    style: TitleCardStyle = TitleCardStyle.MTV_GTA6
    corner: TitleCardCorner = TitleCardCorner.BOTTOM_RIGHT
    start_sec: float = 1.48
    fade_in_sec: float = 0.56
    end_sec: float = 7.60
    fade_out_sec: float = 0.72
    quote_title: bool = True


def _load_font(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont:
    search_dirs = [
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts"),
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for name in candidates:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _draw_tracked_aligned(
    draw: ImageDraw.ImageDraw,
    x_anchor: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, ...],
    align: str = "right",
    tracking: float = 0.0,
) -> Tuple[int, int, int, int]:
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    x = (float(x_anchor) - total_w) if align == "right" else float(x_anchor)
    x0 = int(round(x))
    for i, ch in enumerate(text):
        draw.text((x, y), ch, font=font, fill=fill)
        x += widths[i] + tracking
    x1 = int(round(x0 + total_w))
    bbox = draw.textbbox((x0, y), text, font=font)
    return (x0, bbox[1], x1, bbox[3])


def _render_gradient_text(
    size: Tuple[int, int],
    x_anchor: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    c_top: Tuple[int, int, int],
    c_mid: Tuple[int, int, int],
    c_bot: Tuple[int, int, int],
    align: str = "right",
    tracking: float = 0.0,
) -> Image.Image:
    w, h = size
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    _, y0, _, y1 = _draw_tracked_aligned(md, x_anchor, y, text, font, (255,), align=align, tracking=tracking)
    th = max(1, y1 - y0)

    grad = np.zeros((h, w, 4), dtype=np.uint8)
    ys = np.arange(h, dtype=np.float32)
    t = np.clip((ys - y0) / float(th), 0.0, 1.0)
    r = np.where(t < 0.55, c_top[0] + (c_mid[0] - c_top[0]) * (t / 0.55), c_mid[0] + (c_bot[0] - c_mid[0]) * ((t - 0.55) / 0.45))
    g = np.where(t < 0.55, c_top[1] + (c_mid[1] - c_top[1]) * (t / 0.55), c_mid[1] + (c_bot[1] - c_mid[1]) * ((t - 0.55) / 0.45))
    b = np.where(t < 0.55, c_top[2] + (c_mid[2] - c_top[2]) * (t / 0.55), c_mid[2] + (c_bot[2] - c_mid[2]) * ((t - 0.55) / 0.45))
    grad[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)[:, None]
    grad[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)[:, None]
    grad[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)[:, None]
    grad[:, :, 3] = np.array(mask, dtype=np.uint8)
    return Image.fromarray(grad, mode="RGBA")


def build_broadcast_title_overlay(
    spec: TitleCardSpec,
    width: int = 1920,
    height: int = 1080,
) -> np.ndarray:
    """Pre-render a crisp BGRA (`height`, `width`, 4) broadcast music-video title overlay."""
    is_vert = height > width
    is_right = spec.corner == TitleCardCorner.BOTTOM_RIGHT
    align = "right" if is_right else "left"
    scale = (width / 1920.0) if not is_vert else (width / 1080.0 * 0.86)

    artist_txt = spec.artist_name.strip().upper()
    raw_title = spec.song_title.strip().upper()
    title_txt = f'"{raw_title}"' if (spec.quote_title and not raw_title.startswith('"')) else raw_title
    credit_txt = spec.credit_line.strip().upper()

    f_artist = _load_font(["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"], max(14, int(round(36 * scale))))
    f_title = _load_font(["arialbi.ttf", "impact.ttf", "arialbd.ttf", "DejaVuSans-BoldOblique.ttf"], max(20, int(round(60 * scale))))
    f_prod = _load_font(["bahnschrift.ttf", "ARIALNB.TTF", "arialbd.ttf", "DejaVuSans.ttf"], max(12, int(round(22 * scale))))

    if is_vert:
        margin_x = int(round(54 * (width / 1080.0)))
        y_top = height - int(round(425 * (height / 1920.0)))
    else:
        margin_x = int(round(78 * (width / 1920.0)))
        y_top = height - int(round(222 * (height / 1080.0)))

    x_bar = (width - margin_x) if is_right else margin_x
    gap = int(round(24 * scale))
    x_anchor = (x_bar - gap) if is_right else (x_bar + gap)

    y_artist = y_top
    y_title = y_top + int(round(46 * scale))
    y_prod = y_top + int(round(118 * scale))
    bar_y0 = y_top + int(round(5 * scale))
    bar_y1 = (y_prod + int(round(27 * scale))) if credit_txt else (y_title + int(round(58 * scale)))

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    # 1. Atmospheric soft legibility vignette (zero boxy borders)
    scrim = np.zeros((height, width, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = float(x_bar - int(220 * scale)) if is_right else float(x_bar + int(220 * scale))
    cy = float((bar_y0 + bar_y1) * 0.5)
    rx = max(20.0, float(420 * scale))
    ry = max(20.0, float(140 * scale))
    dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    scrim[:, :, 3] = np.clip(np.exp(-dist2 * 1.45) * 145.0, 0, 145).astype(np.uint8)
    canvas = Image.alpha_composite(canvas, Image.fromarray(scrim, mode="RGBA"))

    # 2. Deep film drop shadow
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    off = max(2, int(round(4 * scale)))
    _draw_tracked_aligned(sd, x_anchor + off, y_artist + off, artist_txt, f_artist, (0, 0, 0, 225), align=align, tracking=5.0 * scale)
    _draw_tracked_aligned(sd, x_anchor + off, y_title + off, title_txt, f_title, (0, 0, 0, 235), align=align, tracking=2.5 * scale)
    if credit_txt:
        _draw_tracked_aligned(sd, x_anchor + off, y_prod + off, credit_txt, f_prod, (0, 0, 0, 220), align=align, tracking=3.8 * scale)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(2.0, 6.0 * scale)))
    canvas = Image.alpha_composite(canvas, shadow)

    # 3. GTA 6 Vice-City neon outer aura (or clean subtle gold glow in MTV_CLASSIC)
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    if spec.style == TitleCardStyle.MTV_GTA6:
        _draw_tracked_aligned(gd, x_anchor - int(round(2 * scale)), y_title, title_txt, f_title, (45, 225, 255, 85), align=align, tracking=2.5 * scale)
        _draw_tracked_aligned(gd, x_anchor + int(round(2 * scale)), y_title, title_txt, f_title, (255, 62, 134, 165), align=align, tracking=2.5 * scale)
        gd.rectangle([x_bar - int(4 * scale), bar_y0, x_bar + int(3 * scale), bar_y1], fill=(255, 76, 148, 200))
    else:
        _draw_tracked_aligned(gd, x_anchor, y_title, title_txt, f_title, (244, 185, 66, 120), align=align, tracking=2.5 * scale)
        gd.rectangle([x_bar - int(3 * scale), bar_y0, x_bar + int(3 * scale), bar_y1], fill=(244, 185, 66, 160))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(3.0, 11.0 * scale)))
    canvas = Image.alpha_composite(canvas, glow)

    # 4. Crisp foreground type
    txt = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt)
    _draw_tracked_aligned(td, x_anchor, y_artist, artist_txt, f_artist, (252, 250, 255, 255), align=align, tracking=5.0 * scale)
    if credit_txt:
        _draw_tracked_aligned(td, x_anchor, y_prod, credit_txt, f_prod, (232, 228, 240, 242), align=align, tracking=3.8 * scale)
    canvas = Image.alpha_composite(canvas, txt)

    if spec.style == TitleCardStyle.MTV_GTA6:
        title_grad = _render_gradient_text(
            (width, height), x_anchor, y_title, title_txt, f_title,
            c_top=(255, 242, 178), c_mid=(255, 148, 86), c_bot=(255, 58, 132),
            align=align, tracking=2.5 * scale,
        )
    else:
        title_grad = _render_gradient_text(
            (width, height), x_anchor, y_title, title_txt, f_title,
            c_top=(255, 252, 240), c_mid=(250, 226, 162), c_bot=(244, 185, 66),
            align=align, tracking=2.5 * scale,
        )
    canvas = Image.alpha_composite(canvas, title_grad)

    # 5. Vertical accent rule flush to anchor edge
    bar_w = max(3, int(round(4.5 * scale)))
    bar_arr = np.zeros((height, width, 4), dtype=np.uint8)
    for yy_i in range(max(0, bar_y0), min(height, bar_y1 + 1)):
        u = (yy_i - bar_y0) / float(max(1, bar_y1 - bar_y0))
        if spec.style == TitleCardStyle.MTV_GTA6:
            rgb = (255, int(225 - 95 * (u / 0.5)), int(125 - 35 * (u / 0.5))) if u < 0.5 else (
                int(255 - 65 * ((u - 0.5) / 0.5)), int(130 - 95 * ((u - 0.5) / 0.5)), int(90 + 140 * ((u - 0.5) / 0.5))
            )
        else:
            rgb = (255, int(228 - 40 * u), int(145 - 65 * u))
        bx0 = max(0, x_bar - bar_w // 2)
        bx1 = min(width, bx0 + bar_w)
        bar_arr[yy_i, bx0:bx1, 0:3] = rgb
        bar_arr[yy_i, bx0:bx1, 3] = 255
    canvas = Image.alpha_composite(canvas, Image.fromarray(bar_arr, mode="RGBA"))

    rgba = np.array(canvas, dtype=np.uint8)
    return rgba[:, :, [2, 1, 0, 3]].copy()


def composite_title_card(
    frame_bgr: np.ndarray,
    overlay_bgra: np.ndarray,
    t_sec: float,
    spec: TitleCardSpec,
) -> np.ndarray:
    """Alpha-composite the broadcast title overlay with smooth ease-out slide-in and cosine fade-out."""
    t_in0 = spec.start_sec
    t_in1 = spec.start_sec + max(0.05, spec.fade_in_sec)
    t_out1 = spec.end_sec
    t_out0 = spec.end_sec - max(0.05, spec.fade_out_sec)
    if t_sec < t_in0 or t_sec > t_out1:
        return frame_bgr

    is_right = spec.corner == TitleCardCorner.BOTTOM_RIGHT
    dx = 0
    if t_sec < t_in1:
        u = (t_sec - t_in0) / (t_in1 - t_in0)
        ease = 1.0 - (1.0 - u) ** 3
        alpha_mul = ease
        dx = int(round((1.0 - ease) * 24.0))
    elif t_sec > t_out0:
        u = (t_sec - t_out0) / (t_out1 - t_out0)
        alpha_mul = 0.5 * (1.0 + np.cos(np.pi * u))
        dx = int(round((1.0 - alpha_mul) * 10.0))
    else:
        alpha_mul = 1.0

    h, w = frame_bgr.shape[:2]
    y0 = int(h * 0.65)
    ov = overlay_bgra[y0:h, :]
    if dx > 0:
        shifted = np.zeros_like(ov)
        if is_right:
            shifted[:, dx:] = ov[:, :-dx]
        else:
            shifted[:, :-dx] = ov[:, dx:]
        ov = shifted

    a = (ov[:, :, 3:4].astype(np.float32) / 255.0) * float(alpha_mul)
    roi = frame_bgr[y0:h, :].astype(np.float32)
    out = frame_bgr.copy()
    out[y0:h, :] = np.clip(roi * (1.0 - a) + ov[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)
    return out
