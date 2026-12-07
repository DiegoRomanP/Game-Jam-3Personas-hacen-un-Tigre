"""Indexed VAO/VBO/EBO meshes, procedural primitives, and Wavefront .obj loader.

Vertex buffer layout (stride = 11 float32 = 44 bytes):
    [px, py, pz,  nx, ny, nz,  u, v,  r, g, b]
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np

STRIDE_FLOATS = 11
STRIDE_BYTES = STRIDE_FLOATS * 4
EXT_STRIDE_FLOATS = 17


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return (v / n).astype(np.float32)


def build_box_data(
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0,
    color: tuple[float, float, float] = (0.85, 0.85, 0.85),
) -> tuple[np.ndarray, np.ndarray]:
    """Build an indexed 24-vertex box with outward face normals and UVs."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    r, g, b = color
    faces = [
        # +Z front
        ((0, 0, 1), [(-hx, -hy, hz, 0, 0), (hx, -hy, hz, 1, 0), (hx, hy, hz, 1, 1), (-hx, hy, hz, 0, 1)]),
        # -Z back
        ((0, 0, -1), [(hx, -hy, -hz, 0, 0), (-hx, -hy, -hz, 1, 0), (-hx, hy, -hz, 1, 1), (hx, hy, -hz, 0, 1)]),
        # +X right
        ((1, 0, 0), [(hx, -hy, hz, 0, 0), (hx, -hy, -hz, 1, 0), (hx, hy, -hz, 1, 1), (hx, hy, hz, 0, 1)]),
        # -X left
        ((-1, 0, 0), [(-hx, -hy, -hz, 0, 0), (-hx, -hy, hz, 1, 0), (-hx, hy, hz, 1, 1), (-hx, hy, -hz, 0, 1)]),
        # +Y top
        ((0, 1, 0), [(-hx, hy, hz, 0, 0), (hx, hy, hz, 1, 0), (hx, hy, -hz, 1, 1), (-hx, hy, -hz, 0, 1)]),
        # -Y bottom
        ((0, -1, 0), [(-hx, -hy, -hz, 0, 0), (hx, -hy, -hz, 1, 0), (hx, -hy, hz, 1, 1), (-hx, -hy, hz, 0, 1)]),
    ]
    verts: list[list[float]] = []
    indices: list[int] = []
    for (nx, ny, nz), corners in faces:
        base = len(verts)
        for px, py, pz, u, v in corners:
            verts.append([px, py, pz, nx, ny, nz, u, v, r, g, b])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


def build_plane_data(
    width: float,
    depth: float,
    color: tuple[float, float, float] = (0.75, 0.72, 0.66),
    uv_repeat: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    hw, hd = width * 0.5, depth * 0.5
    r, g, b = color
    verts = np.array(
        [
            [-hw, 0.0, hd, 0.0, 1.0, 0.0, 0.0, 0.0, r, g, b],
            [hw, 0.0, hd, 0.0, 1.0, 0.0, uv_repeat, 0.0, r, g, b],
            [hw, 0.0, -hd, 0.0, 1.0, 0.0, uv_repeat, uv_repeat, r, g, b],
            [-hw, 0.0, -hd, 0.0, 1.0, 0.0, 0.0, uv_repeat, r, g, b],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return verts, indices


def build_octahedron_data(
    radius: float = 0.45,
    color: tuple[float, float, float] = (1.0, 0.84, 0.18),
) -> tuple[np.ndarray, np.ndarray]:
    """Build a crisp faceted diamond beacon."""
    top = np.array([0.0, radius * 1.45, 0.0], dtype=np.float32)
    bot = np.array([0.0, -radius * 1.45, 0.0], dtype=np.float32)
    ring = [
        np.array([radius, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, -radius], dtype=np.float32),
        np.array([-radius, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, radius], dtype=np.float32),
    ]
    tris = []
    for i in range(4):
        a, b = ring[i], ring[(i + 1) % 4]
        tris.append((a, b, top))
        tris.append((b, a, bot))

    r, g, bl = color
    verts: list[list[float]] = []
    indices: list[int] = []
    for p0, p1, p2 in tris:
        n = _normalize(np.cross(p1 - p0, p2 - p0))
        base = len(verts)
        for p in (p0, p1, p2):
            verts.append([p[0], p[1], p[2], n[0], n[1], n[2], 0.0, 0.0, r, g, bl])
        indices.extend([base, base + 1, base + 2])
    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


def build_cylinder_data(
    radius: float = 0.4,
    height: float = 1.0,
    segments: int = 12,
    color: tuple[float, float, float] = (0.7, 0.7, 0.7),
) -> tuple[np.ndarray, np.ndarray]:
    hh = height * 0.5
    r, g, b = color
    verts: list[list[float]] = []
    indices: list[int] = []
    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * (i + 1) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        base = len(verts)
        verts.append([radius * c0, -hh, radius * s0, c0, 0.0, s0, i / segments, 0.0, r, g, b])
        verts.append([radius * c1, -hh, radius * s1, c1, 0.0, s1, (i + 1) / segments, 0.0, r, g, b])
        verts.append([radius * c1, hh, radius * s1, c1, 0.0, s1, (i + 1) / segments, 1.0, r, g, b])
        verts.append([radius * c0, hh, radius * s0, c0, 0.0, s0, i / segments, 1.0, r, g, b])
        indices.extend([base, base + 2, base + 1, base, base + 3, base + 2])
    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


def parse_mtl_text(text: str) -> dict[str, tuple[float, float, float]]:
    """Parse Wavefront .mtl diffuse colors (newmtl + Kd)."""
    materials: dict[str, tuple[float, float, float]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "newmtl" and len(parts) >= 2:
            current = parts[1]
        elif tag == "Kd" and current is not None and len(parts) >= 4:
            materials[current] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return materials


def parse_obj_text(
    text: str,
    default_color: tuple[float, float, float] = (0.95, 0.76, 0.24),
    materials: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse Wavefront .obj text (v with optional baked RGB shade, vt, vn, usemtl, f with triangles or n-gons)."""
    positions: list[tuple[float, float, float]] = []
    shades: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    normals: list[tuple[float, float, float]] = []
    verts: list[list[float]] = []
    indices: list[int] = []
    mat_map = materials or {}
    r, g, b = default_color

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
            shades.append(tuple(float(c) for c in parts[4:7]) if len(parts) >= 7 else (1.0, 1.0, 1.0))
        elif tag == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif tag == "vn" and len(parts) >= 4:
            normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "usemtl" and len(parts) >= 2:
            r, g, b = mat_map.get(parts[1], default_color)
        elif tag == "f" and len(parts) >= 4:
            face_tokens = parts[1:]
            parsed_face: list[tuple[int, int | None, int | None]] = []
            for tok in face_tokens:
                subs = tok.split("/")
                vi = int(subs[0])
                vi = vi - 1 if vi > 0 else len(positions) + vi
                ti = None
                ni = None
                if len(subs) >= 2 and subs[1]:
                    ti_raw = int(subs[1])
                    ti = ti_raw - 1 if ti_raw > 0 else len(uvs) + ti_raw
                if len(subs) >= 3 and subs[2]:
                    ni_raw = int(subs[2])
                    ni = ni_raw - 1 if ni_raw > 0 else len(normals) + ni_raw
                parsed_face.append((vi, ti, ni))

            # Fan triangulation for quads / n-gons
            for i in range(1, len(parsed_face) - 1):
                tri = (parsed_face[0], parsed_face[i], parsed_face[i + 1])
                p0 = np.array(positions[tri[0][0]], dtype=np.float32)
                p1 = np.array(positions[tri[1][0]], dtype=np.float32)
                p2 = np.array(positions[tri[2][0]], dtype=np.float32)
                face_n = _normalize(np.cross(p1 - p0, p2 - p0))

                base = len(verts)
                for vi, ti, ni in tri:
                    px, py, pz = positions[vi]
                    if ni is not None and 0 <= ni < len(normals):
                        nx, ny, nz = normals[ni]
                    else:
                        nx, ny, nz = float(face_n[0]), float(face_n[1]), float(face_n[2])
                    if ti is not None and 0 <= ti < len(uvs):
                        u, v = uvs[ti]
                    else:
                        u, v = 0.0, 0.0
                    sr, sg, sb = shades[vi]
                    verts.append([px, py, pz, nx, ny, nz, u, v, r * sr, g * sg, b * sb])
                indices.extend([base, base + 1, base + 2])

    if not indices:
        raise ValueError("OBJ contains no renderable faces.")
    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


def load_obj_file(
    path: str | Path,
    default_color: tuple[float, float, float] = (0.95, 0.76, 0.24),
    material_overrides: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load Wavefront .obj file, auto-loading any sibling mtllib .mtl with optional color overrides."""
    obj_path = Path(path)
    text = obj_path.read_text(encoding="utf-8")
    materials: dict[str, tuple[float, float, float]] = {}

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("mtllib "):
            mtl_name = line.split(maxsplit=1)[1].strip()
            mtl_path = obj_path.parent / mtl_name
            if mtl_path.exists():
                materials.update(parse_mtl_text(mtl_path.read_text(encoding="utf-8")))

    if material_overrides:
        materials.update(material_overrides)

    return parse_obj_text(text, default_color=default_color, materials=materials)


def _append_obj_box(
    lines: list[str],
    v_offset: int,
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
) -> int:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    corners = [
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz),
        (cx - hx, cy + hy, cz - hz),
    ]
    for x, y, z in corners:
        lines.append(f"v {x:.4f} {y:.4f} {z:.4f}")
    o = v_offset
    quads = [
        (o + 1, o + 2, o + 3, o + 4),  # front
        (o + 6, o + 5, o + 8, o + 7),  # back
        (o + 2, o + 6, o + 7, o + 3),  # right
        (o + 5, o + 1, o + 4, o + 8),  # left
        (o + 4, o + 3, o + 7, o + 8),  # top
        (o + 5, o + 6, o + 2, o + 1),  # bottom
    ]
    for a, b, c, d in quads:
        lines.append(f"f {a} {b} {c} {d}")
    return v_offset + 8


def build_uni_tiger_obj_text() -> str:
    """Generate a compact (<10 KB) stylized low-poly Golden Tiger trophy .obj."""
    lines = [
        "# Operacion Tigre - Stylized Low-Poly Golden UNI Tiger Trophy (<1MB)",
        "o UNI_Golden_Tiger",
    ]
    v = 0
    # Stepped trophy pedestal
    v = _append_obj_box(lines, v, 0.0, 0.15, 0.0, 1.20, 0.30, 1.20)
    v = _append_obj_box(lines, v, 0.0, 0.42, 0.0, 0.85, 0.24, 0.85)
    # Tiger chest / mane collar
    v = _append_obj_box(lines, v, 0.0, 0.80, 0.0, 0.74, 0.54, 0.56)
    # Tiger head
    v = _append_obj_box(lines, v, 0.0, 1.32, 0.06, 0.72, 0.60, 0.62)
    # Cheek fur flares (anime low-poly silhouette)
    v = _append_obj_box(lines, v, -0.44, 1.26, 0.02, 0.20, 0.28, 0.38)
    v = _append_obj_box(lines, v, 0.44, 1.26, 0.02, 0.20, 0.28, 0.38)
    # Snout & jaw
    v = _append_obj_box(lines, v, 0.0, 1.22, 0.44, 0.36, 0.24, 0.28)
    v = _append_obj_box(lines, v, 0.0, 1.07, 0.40, 0.28, 0.12, 0.22)
    # Pointed tiger ears
    v = _append_obj_box(lines, v, -0.28, 1.72, 0.04, 0.18, 0.24, 0.18)
    v = _append_obj_box(lines, v, 0.28, 1.72, 0.04, 0.18, 0.24, 0.18)
    # Forehead stripes / crown crest ("王" tiger mark)
    v = _append_obj_box(lines, v, 0.0, 1.66, 0.22, 0.14, 0.14, 0.22)
    return "\n".join(lines) + "\n"


def merge_mesh_parts(
    parts: Iterable[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Merge multiple (verts, indices, offset_xyz) into one static VBO/EBO."""
    all_v: list[np.ndarray] = []
    all_i: list[np.ndarray] = []
    offset_v = 0
    for verts, indices, (ox, oy, oz) in parts:
        v_copy = verts.copy()
        v_copy[:, 0] += ox
        v_copy[:, 1] += oy
        v_copy[:, 2] += oz
        all_v.append(v_copy)
        all_i.append(indices + offset_v)
        offset_v += len(v_copy)
    return np.vstack(all_v).astype(np.float32), np.concatenate(all_i).astype(np.uint32)


class GLMesh:
    """OpenGL 4.6 DSA VAO/VBO/EBO wrapper for indexed meshes."""

    def __init__(self, vertices: np.ndarray, indices: np.ndarray) -> None:
        from OpenGL.GL import (
            GL_FALSE,
            GL_FLOAT,
            glCreateBuffers,
            glCreateVertexArrays,
            glEnableVertexArrayAttrib,
            glNamedBufferStorage,
            glVertexArrayAttribBinding,
            glVertexArrayAttribFormat,
            glVertexArrayElementBuffer,
            glVertexArrayVertexBuffer,
        )

        from operacion_tigre.engine.shader import gl_create

        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        indices = np.ascontiguousarray(indices, dtype=np.uint32)
        self.index_count = int(len(indices))
        self.vao = gl_create(glCreateVertexArrays)
        self.vbo = gl_create(glCreateBuffers)
        self.ebo = gl_create(glCreateBuffers)
        glNamedBufferStorage(self.vbo, vertices.nbytes, vertices, 0)
        glNamedBufferStorage(self.ebo, indices.nbytes, indices, 0)

        layout = [(3, 0), (3, 12), (2, 24), (3, 32)]
        if vertices.shape[1] == EXT_STRIDE_FLOATS:
            layout += [(4, 44), (2, 60)]
        elif vertices.shape[1] != STRIDE_FLOATS:
            raise ValueError(f"Unsupported vertex width {vertices.shape[1]}.")
        glVertexArrayVertexBuffer(self.vao, 0, self.vbo, 0, vertices.shape[1] * 4)
        glVertexArrayElementBuffer(self.vao, self.ebo)
        for location, (size, offset) in enumerate(layout):
            glEnableVertexArrayAttrib(self.vao, location)
            glVertexArrayAttribFormat(self.vao, location, size, GL_FLOAT, GL_FALSE, offset)
            glVertexArrayAttribBinding(self.vao, location, 0)

    def draw(self) -> None:
        from OpenGL.GL import GL_TRIANGLES, GL_UNSIGNED_INT, glBindVertexArray, glDrawElements

        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def delete(self) -> None:
        from OpenGL.GL import glDeleteBuffers, glDeleteVertexArrays

        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            glDeleteBuffers(2, [self.vbo, self.ebo])
            self.vao = 0
