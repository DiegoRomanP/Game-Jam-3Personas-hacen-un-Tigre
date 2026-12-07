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
