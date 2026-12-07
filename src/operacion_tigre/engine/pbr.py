from __future__ import annotations

import numpy as np

RGBM_RANGE = 8.0


def encode_rgbm(hdr: np.ndarray, rgbm_range: float = RGBM_RANGE) -> np.ndarray:
    rgb = np.clip(np.asarray(hdr, dtype=np.float32)[..., :3] / rgbm_range, 0.0, 1.0)
    m = np.clip(rgb.max(axis=-1, keepdims=True), 1.0 / 255.0, 1.0)
    m = np.ceil(m * 255.0) / 255.0
    out = np.concatenate([rgb / m, m], axis=-1)
    return np.round(out * 255.0).astype(np.uint8)


def decode_rgbm(rgbm: np.ndarray, rgbm_range: float = RGBM_RANGE) -> np.ndarray:
    f = np.asarray(rgbm, dtype=np.float32) / 255.0
    return f[..., :3] * f[..., 3:4] * rgbm_range


_SH_BAND = np.array([np.pi, *[2.0 * np.pi / 3.0] * 3, *[np.pi / 4.0] * 5], dtype=np.float64)


def sh9_basis(d: np.ndarray) -> np.ndarray:
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack(
        [
            np.full_like(x, 0.282095),
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ],
        axis=-1,
    )


def equirect_directions(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    theta = (np.arange(height) + 0.5) / height * np.pi
    phi = ((np.arange(width) + 0.5) / width - 0.5) * 2.0 * np.pi
    t, p = np.meshgrid(theta, phi, indexing="ij")
    dirs = np.stack([np.sin(t) * np.sin(p), np.cos(t), -np.sin(t) * np.cos(p)], axis=-1)
    solid_angle = np.sin(t) * (np.pi / height) * (2.0 * np.pi / width)
    return dirs, solid_angle


def project_sh9(equirect_hdr: np.ndarray) -> np.ndarray:
    env = np.asarray(equirect_hdr, dtype=np.float64)[..., :3]
    dirs, solid_angle = equirect_directions(*env.shape[:2])
    weighted = sh9_basis(dirs) * solid_angle[..., None]
    radiance = np.einsum("hwk,hwc->kc", weighted, env)
    return (radiance * (_SH_BAND / np.pi)[:, None]).astype(np.float32)


def evaluate_sh9(coeffs: np.ndarray, normal) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return (sh9_basis(n) @ np.asarray(coeffs, dtype=np.float64)).astype(np.float32)
