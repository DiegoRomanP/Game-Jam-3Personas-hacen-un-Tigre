"""Right-handed 3D transformation, camera, projection, and normal matrices.

All matrices are row-major float32 numpy arrays; upload to OpenGL with
glUniformMatrix4fv(..., GL_TRUE, mat) or glUniformMatrix3fv(..., GL_TRUE, mat).
Implements the exact math from Computación Gráfica Weeks 9-10 (Model, View,
Perspective/Orthographic Projection, and Normal Matrix (M^-1)^T).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def translate(tx: float, ty: float, tz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = tx
    m[1, 3] = ty
    m[2, 3] = tz
    return m


def scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def rotate_x(radians: float) -> np.ndarray:
    c, s = math.cos(radians), math.sin(radians)
    m = np.eye(4, dtype=np.float32)
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def rotate_y(radians: float) -> np.ndarray:
    c, s = math.cos(radians), math.sin(radians)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def rotate_z(radians: float) -> np.ndarray:
    c, s = math.cos(radians), math.sin(radians)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 1] = -s
    m[1, 0] = s
    m[1, 1] = c
    return m


def normal_matrix(model: np.ndarray) -> np.ndarray:
    """Return the 3x3 normal matrix (M^-1)^T to handle non-uniform scaling."""
    upper = np.asarray(model[:3, :3], dtype=np.float32)
    return np.linalg.inv(upper).T.astype(np.float32)


def look_at(
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Construct right-handed camera View matrix from EYE, AT, and UP."""
    e = np.asarray(eye, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)

    f = t - e
    f = f / np.linalg.norm(f)
    s = np.cross(f, u)
    s = s / np.linalg.norm(s)
    u_ortho = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u_ortho
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, e))
    m[1, 3] = -float(np.dot(u_ortho, e))
    m[2, 3] = float(np.dot(f, e))
    return m


def perspective(fovy_deg: float, aspect: float, z_near: float, z_far: float) -> np.ndarray:
    """Standard OpenGL perspective projection mapping frustum to NDC [-1, 1]^3."""
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (z_far + z_near) / (z_near - z_far)
    m[2, 3] = (2.0 * z_far * z_near) / (z_near - z_far)
    m[3, 2] = -1.0
    return m


def ortho(
    left: float,
    right: float,
    bottom: float,
    top: float,
    z_near: float,
    z_far: float,
) -> np.ndarray:
    """Orthographic projection matrix mapping paralelepiped to NDC [-1, 1]^3."""
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (z_far - z_near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(z_far + z_near) / (z_far - z_near)
    return m


def light_space_matrix(
    light_dir: Sequence[float],
    center: Sequence[float],
    radius: float,
) -> np.ndarray:
    """Directional-light View-Projection covering a sphere of RADIUS around CENTER (shadow mapping)."""
    d = np.asarray(light_dir, dtype=np.float32)
    d = d / np.linalg.norm(d)
    c = np.asarray(center, dtype=np.float32)
    up = (0.0, 0.0, -1.0) if abs(float(d[1])) > 0.99 else (0.0, 1.0, 0.0)
    view = look_at(c - d * radius * 2.0, c, up)
    return ortho(-radius, radius, -radius, radius, 0.1, radius * 4.0) @ view
