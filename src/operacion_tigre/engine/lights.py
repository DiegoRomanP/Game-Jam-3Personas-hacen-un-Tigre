from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from OpenGL.GL import (
    GL_DYNAMIC_STORAGE_BIT,
    GL_SHADER_STORAGE_BUFFER,
    glBindBufferBase,
    glCreateBuffers,
    glDeleteBuffers,
    glNamedBufferStorage,
    glNamedBufferSubData,
)

from operacion_tigre.engine.shader import gl_create

MAX_POINT_LIGHTS = 32
POINT_LIGHTS_BINDING = 2


@dataclass(frozen=True)
class PointLight:
    pos: tuple[float, float, float]
    color: tuple[float, float, float]
    intensity: float
    radius: float


def pack_point_lights(lights: list[PointLight]) -> np.ndarray:
    data = np.zeros(4 + MAX_POINT_LIGHTS * 8, dtype=np.float32)
    used = lights[:MAX_POINT_LIGHTS]
    data[:1].view(np.uint32)[0] = len(used)
    for i, light in enumerate(used):
        data[4 + i * 8 : 12 + i * 8] = (*light.pos, light.radius, *light.color, light.intensity)
    return data


def load_scene_lights(path: str | Path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    sun = raw["sun"]
    points = [
        PointLight(tuple(map(float, p["pos"])), tuple(map(float, p["color"])), float(p["intensity"]), float(p["radius"]))
        for p in raw.get("points", [])
    ]
    return tuple(map(float, sun["sun_dir"])), tuple(map(float, sun["sun_color"])), points


class PointLights:
    SIZE = (4 + MAX_POINT_LIGHTS * 8) * 4

    def __init__(self) -> None:
        self.ssbo = gl_create(glCreateBuffers)
        glNamedBufferStorage(self.ssbo, self.SIZE, pack_point_lights([]), GL_DYNAMIC_STORAGE_BIT)

    def update(self, lights: list[PointLight]) -> None:
        data = pack_point_lights(lights)
        glNamedBufferSubData(self.ssbo, 0, data.nbytes, data)

    def bind(self) -> None:
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, POINT_LIGHTS_BINDING, self.ssbo)

    def delete(self) -> None:
        if self.ssbo:
            glDeleteBuffers(1, [self.ssbo])
            self.ssbo = 0
