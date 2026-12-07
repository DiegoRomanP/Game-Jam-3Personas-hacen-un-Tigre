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


def test_sh9_constant_environment_evaluates_to_its_radiance_for_any_normal():
    from operacion_tigre.engine.pbr import evaluate_sh9, project_sh9

    coeffs = project_sh9(np.ones((64, 128, 3), dtype=np.float32))
    assert coeffs.shape == (9, 3)
    for n in ((0, 1, 0), (0, -1, 0), (1, 0, 0), (0, 0, -1), (0.6, 0.0, 0.8)):
        np.testing.assert_allclose(evaluate_sh9(coeffs, n), 1.0, atol=0.01)


def test_sh9_upper_hemisphere_light_brightens_up_normal_only():
    from operacion_tigre.engine.pbr import evaluate_sh9, project_sh9

    env = np.zeros((64, 128, 3), dtype=np.float32)
    env[:32] = 1.0
    coeffs = project_sh9(env)
    up, down, side = (evaluate_sh9(coeffs, n)[0] for n in ((0, 1, 0), (0, -1, 0), (1, 0, 0)))
    assert up > 0.9 and down < 0.1
    np.testing.assert_allclose(side, 0.5, atol=0.02)


def test_sh9_equirect_center_column_faces_minus_z():
    from operacion_tigre.engine.pbr import evaluate_sh9, project_sh9

    env = np.zeros((64, 128, 3), dtype=np.float32)
    env[24:40, 56:72] = 1.0
    coeffs = project_sh9(env)
    assert evaluate_sh9(coeffs, (0, 0, -1))[0] > evaluate_sh9(coeffs, (0, 0, 1))[0] + 0.01
    assert evaluate_sh9(coeffs, (0, 0, -1))[0] > evaluate_sh9(coeffs, (1, 0, 0))[0]
