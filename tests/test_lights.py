import json

import numpy as np

from operacion_tigre.engine.lights import MAX_POINT_LIGHTS, PointLight, load_scene_lights, pack_point_lights


def test_pack_point_lights_writes_count_header_and_std430_structs():
    data = pack_point_lights([PointLight((1.0, 2.0, 3.0), (0.5, 0.6, 0.7), 40.0, 6.0)])
    assert data.nbytes == 16 + MAX_POINT_LIGHTS * 32
    assert data[:4].view(np.uint32)[0] == 1
    np.testing.assert_allclose(data[4:12], (1, 2, 3, 6, 0.5, 0.6, 0.7, 40))


def test_pack_point_lights_clamps_to_max():
    lights = [PointLight((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1.0, 1.0)] * (MAX_POINT_LIGHTS + 4)
    assert pack_point_lights(lights)[:4].view(np.uint32)[0] == MAX_POINT_LIGHTS


def test_load_scene_lights_reads_sun_and_points(tmp_path):
    path = tmp_path / "lights.json"
    path.write_text(json.dumps({
        "sun": {"sun_dir": [0.0, -1.0, 0.0], "sun_color": [3.0, 2.9, 2.7]},
        "points": [{"pos": [1, 2, 3], "color": [1, 0.9, 0.8], "intensity": 25, "radius": 5}],
    }))
    sun_dir, sun_color, points = load_scene_lights(path)
    assert sun_dir == (0.0, -1.0, 0.0) and sun_color == (3.0, 2.9, 2.7)
    assert points == [PointLight((1.0, 2.0, 3.0), (1.0, 0.9, 0.8), 25.0, 5.0)]
