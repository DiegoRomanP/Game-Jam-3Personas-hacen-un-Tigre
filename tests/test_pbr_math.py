import numpy as np

from operacion_tigre.engine.pbr import RGBM_RANGE, decode_rgbm, encode_rgbm


def test_rgbm_round_trip_preserves_hdr_within_quantization():
    rng = np.random.default_rng(7)
    hdr = rng.uniform(0.0, RGBM_RANGE, size=(32, 32, 3)).astype(np.float32)
    back = decode_rgbm(encode_rgbm(hdr))
    peak = np.maximum(hdr.max(axis=-1, keepdims=True), 0.05)
    assert (np.abs(back - hdr) / peak).max() < 0.01


def test_rgbm_clamps_values_above_range():
    out = decode_rgbm(encode_rgbm(np.full((1, 1, 3), 100.0)))
    np.testing.assert_allclose(out, RGBM_RANGE, rtol=1e-3)


def test_rgbm_black_is_black():
    assert decode_rgbm(encode_rgbm(np.zeros((2, 2, 3)))).max() == 0.0
