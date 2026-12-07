import numpy as np

from operacion_tigre.engine.math3d import light_space_matrix, look_at, perspective, translate
from operacion_tigre.engine.shader import FrameUniforms, pack_frame_block


def _project(m: np.ndarray, p) -> np.ndarray:
    v = m @ np.array([*p, 1.0], dtype=np.float32)
    return v[:3] / v[3]


def test_light_space_maps_center_to_ndc_origin_and_orders_depth_along_light():
    sun = (-0.35, -0.88, -0.28)
    m = light_space_matrix(sun, (0.0, 1.5, 0.3), 15.5)
    center = _project(m, (0.0, 1.5, 0.3))
    assert np.allclose(center[:2], 0.0, atol=1e-5)
    d = np.array(sun) / np.linalg.norm(sun)
    deeper = _project(m, np.array([0.0, 1.5, 0.3]) + d * 3.0)
    assert deeper[2] > center[2]
    assert np.all(np.abs(_project(m, (9.5, 0.0, 10.5))) <= 1.0)


def test_frame_block_matches_std140_layout():
    view = look_at((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    proj = perspective(60.0, 16 / 9, 0.1, 80.0)
    light = translate(4.0, 5.0, 6.0)
    data = pack_frame_block(view, proj, light, (1, 2, 3), (4, 5, 6), (7, 8, 9), (0.1, 0.2, 0.3), (0.5, 0.6, 0.7), 0.012)
    assert data.dtype == np.float32
    assert data.nbytes == FrameUniforms.SIZE
    assert np.allclose(data[:16].reshape(4, 4, order="F"), view)
    assert np.allclose(data[32 + 12:32 + 15], (4.0, 5.0, 6.0))
    assert np.allclose(data[48:51], (1, 2, 3))
    assert np.allclose(data[64:68], (0.5, 0.6, 0.7, 0.012))
    assert np.allclose(data[68:72], (1.0, 1.0, 1.0, 0.0))
    assert not data[72:].any()


def test_frame_block_packs_sun_color_and_sh9_as_vec4_array():
    eye = np.eye(4, dtype=np.float32)
    sh = np.arange(27, dtype=np.float32).reshape(9, 3)
    data = pack_frame_block(eye, eye, eye, (0, 0, 0), (0, -1, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0, (3.0, 2.0, 1.0), sh)
    assert data.nbytes == FrameUniforms.SIZE == 432
    assert np.allclose(data[68:71], (3.0, 2.0, 1.0))
    sh_block = data[72:].reshape(9, 4)
    assert np.allclose(sh_block[:, :3], sh)
    assert not sh_block[:, 3].any()
