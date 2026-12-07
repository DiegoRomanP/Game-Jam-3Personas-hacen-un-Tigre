"""Builds the Act 1 boss sprites from a public-domain portrait of President Keiko Fujimori.

Source: https://commons.wikimedia.org/wiki/File:Pdta._Keiko_Fujimori_(3x4_cropped).jpg (public domain).
Usage: uv run python tools/sprites/build_keiko_boss.py <portrait.jpg> [out_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pygame

GB = np.array([(15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15)], dtype=np.float32)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0 - 0.5
CROP = (120, 30, 960, 1120)
SIZE = (72, 92)


def bulge(img: np.ndarray, center: tuple[float, float], radius: float, power: float) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - center[0], yy - center[1]
    d = np.sqrt(dx * dx + dy * dy) / radius
    scale = np.where(d < 1.0, np.power(np.clip(d, 1e-4, 1.0), power - 1.0), 1.0)
    sx = np.clip(center[0] + dx * scale, 0, w - 1).astype(np.int32)
    sy = np.clip(center[1] + dy * scale, 0, h - 1).astype(np.int32)
    return img[sy, sx]


def to_gameboy(rgb: np.ndarray, alpha: np.ndarray, contrast: float) -> np.ndarray:
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255.0
    lum = np.clip((lum - 0.55) * contrast + 0.45, 0.0, 1.0)
    h, w = lum.shape
    dither = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    level = np.clip(np.round(lum * 3.0 + dither * 0.9), 0, 3).astype(np.int32)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = GB[level]
    out[..., 3] = (alpha > 0.5) * 255
    return out


def build(src: Path, power: float, contrast: float, glare: bool) -> pygame.Surface:
    rgb = pygame.surfarray.array3d(pygame.image.load(str(src))).transpose(1, 0, 2).astype(np.float32)
    x0, y0, x1, y1 = CROP
    rgb = rgb[y0:y1, x0:x1]
    hsv_max, hsv_min = rgb.max(axis=2), rgb.min(axis=2)
    sat = (hsv_max - hsv_min) / np.maximum(hsv_max, 1.0)
    h = rgb.shape[0]
    rows = np.arange(h)[:, None] / h
    cx, cy = 560 - x0, 520 - y0
    cols = np.arange(rgb.shape[1])[None, :]
    face = ((cols - cx) / 270.0) ** 2 + ((rows * h - cy) / 380.0) ** 2 < 1.0
    alpha = (face | ~((hsv_max > 150) & (sat < 0.33) & (rows < 0.78))) * 1.0
    rgb = bulge(rgb, (cx, cy), 420.0, power)
    alpha = bulge(alpha[..., None], (cx, cy), 420.0, power)[..., 0]
    surf = pygame.surfarray.make_surface(rgb.transpose(1, 0, 2).astype(np.uint8))
    small = pygame.transform.smoothscale(surf, SIZE)
    a_surf = pygame.surfarray.make_surface(np.repeat((alpha * 255).astype(np.uint8)[..., None], 3, 2).transpose(1, 0, 2))
    a_small = pygame.surfarray.array3d(pygame.transform.smoothscale(a_surf, SIZE))[..., 0].T / 255.0
    pix = to_gameboy(pygame.surfarray.array3d(small).transpose(1, 0, 2).astype(np.float32), a_small, contrast)
    if glare:
        for ex, ey in ((int(SIZE[0] * 0.40), int(SIZE[1] * 0.30)), (int(SIZE[0] * 0.78), int(SIZE[1] * 0.33))):
            pix[ey - 1 : ey + 2, ex - 2 : ex + 3, :3] = GB[3]
            pix[ey, ex - 1 : ex + 2, :3] = GB[0]
    out = pygame.Surface(SIZE, pygame.SRCALPHA)
    pygame.surfarray.blit_array(out, pix[..., :3].transpose(1, 0, 2))
    pygame.surfarray.pixels_alpha(out)[:] = pix[..., 3].T
    return out


def main() -> None:
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("assets/sprites")
    out_dir.mkdir(parents=True, exist_ok=True)
    pygame.init()
    pygame.image.save(build(src, 1.45, 1.5, False), str(out_dir / "keiko_boss.png"))
    pygame.image.save(build(src, 1.9, 2.1, True), str(out_dir / "keiko_boss_rage.png"))


if __name__ == "__main__":
    main()
