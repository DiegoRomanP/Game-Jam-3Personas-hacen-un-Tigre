"""Tests for 3D matrix math (MVP, LookAt, Normal Matrix = (M^-1)^T)."""

import math
import numpy as np
import pytest

from operacion_tigre.engine.math3d import (
    identity,
    look_at,
    normal_matrix,
    ortho,
    perspective,
    rotate_y,
    scale,
    translate,
)


def test_translate_and_scale_transform_point():
    m = translate(3.0, -2.0, 5.0) @ scale(2.0, 4.0, 0.5)
    p = np.array([1.0, 1.0, 2.0, 1.0], dtype=np.float32)
    out = m @ p
    np.testing.assert_allclose(out, [5.0, 2.0, 6.0, 1.0], atol=1e-5)


def test_rotate_y_ninety_degrees():
    r = rotate_y(math.radians(90.0))
    p = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    out = r @ p
    np.testing.assert_allclose(out, [0.0, 0.0, -1.0, 1.0], atol=1e-5)


def test_normal_matrix_preserves_perpendicularity_under_non_uniform_scale():
    # Surface tangent along (1, 1, 0), original normal (-1, 1, 0) / sqrt(2)
    model = scale(4.0, 1.0, 1.0)
    tangent = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    normal = np.array([-1.0, 1.0, 0.0], dtype=np.float32)
    assert abs(float(np.dot(tangent, normal))) < 1e-6

    t_world = model[:3, :3] @ tangent
    n_world = normal_matrix(model) @ normal
    assert abs(float(np.dot(t_world, n_world))) < 1e-5


def test_look_at_places_target_on_negative_z_axis():
    v = look_at(eye=[0.0, 0.0, 5.0], target=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0])
    origin_cam = v @ np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(origin_cam, [0.0, 0.0, -5.0, 1.0], atol=1e-5)


def test_perspective_projects_near_and_far_into_ndc():
    proj = perspective(60.0, 16.0 / 9.0, 0.1, 100.0)
    p_near = proj @ np.array([0.0, 0.0, -0.1, 1.0], dtype=np.float32)
    p_far = proj @ np.array([0.0, 0.0, -100.0, 1.0], dtype=np.float32)
    assert pytest.approx(p_near[2] / p_near[3], abs=1e-4) == -1.0
    assert pytest.approx(p_far[2] / p_far[3], abs=1e-4) == 1.0


def test_ortho_and_identity_shapes():
    assert identity().shape == (4, 4)
    o = ortho(0.0, 1280.0, 720.0, 0.0, -1.0, 1.0)
    center = o @ np.array([640.0, 360.0, 0.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(center[:2], [0.0, 0.0], atol=1e-5)
