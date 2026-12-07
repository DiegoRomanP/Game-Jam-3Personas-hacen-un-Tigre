from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
from OpenGL.GL import glBindTextureUnit, glDeleteTextures

from operacion_tigre.engine.gltf import GltfMaterial, load_glb
from operacion_tigre.engine.lights import PointLight, load_scene_lights
from operacion_tigre.engine.mesh import GLMesh
from operacion_tigre.engine.shader import ShaderProgram
from operacion_tigre.engine.textures import load_texture

IDENTITY = np.eye(4, dtype=np.float32)
EMISSIVE_MIX = 0.92
GLASS_MIX = 0.55


@dataclass
class _Batch:
    mesh: GLMesh
    material: GltfMaterial
    lightmap: int
    maps: tuple[int, int, int] | None
    toon_tint: tuple[float, float, float]
    casts_shadow: bool
    emissive: float


class BakedScene:
    def __init__(self, scene_dir: Path, textures_dir: Path, name: str = "classroom") -> None:
        lights_path = scene_dir / f"{name}_lights.json"
        meta = json.loads(lights_path.read_text(encoding="utf-8"))
        sun_dir, sun_color, points = load_scene_lights(lights_path)
        self.sun_dir = sun_dir
        self.sun_color = tuple(c * math.pi for c in sun_color)
        self.points = [PointLight(p.pos, p.color, p.intensity * math.pi, p.radius) for p in points]
        self.lightmaps = [load_texture(scene_dir / f, srgb=False, repeat=False) for f in meta["lightmaps"]]
        self.pbr_sets: dict[str, tuple[int, int, int]] = {}
        self.toon_tints: dict[str, tuple[float, float, float]] = {}
        self.batches = [self._batch(p, textures_dir) for p in load_glb(scene_dir / f"{name}.glb")]

    def _maps(self, pbr_set: str, textures_dir: Path) -> tuple[int, int, int]:
        if pbr_set not in self.pbr_sets:
            diff = textures_dir / f"{pbr_set}_diff_1k.jpg"
            self.toon_tints[pbr_set] = tuple(c / 255.0 for c in pygame.transform.average_color(pygame.image.load(str(diff)))[:3])
            self.pbr_sets[pbr_set] = (
                load_texture(diff, srgb=True),
                load_texture(textures_dir / f"{pbr_set}_nor_gl_1k.jpg", srgb=False),
                load_texture(textures_dir / f"{pbr_set}_arm_1k.jpg", srgb=False),
            )
        return self.pbr_sets[pbr_set]

    def _batch(self, prim, textures_dir: Path) -> _Batch:
        mat = prim.material
        translucent = mat.base_color[3] < 1.0
        emissive = EMISSIVE_MIX if mat.extras.get("emissive_strength") else GLASS_MIX if translucent else 0.0
        pbr_set = mat.extras.get("pbr_set")
        return _Batch(
            GLMesh(prim.vertices, prim.indices),
            mat,
            self.lightmaps[int(mat.extras.get("lightmap_atlas", 0))],
            self._maps(pbr_set, textures_dir) if pbr_set else None,
            self.toon_tints.get(pbr_set, (1.0, 1.0, 1.0)),
            bool(prim.extras.get("casts_shadow", 1)) and not translucent,
            emissive,
        )

    def draw(self, prog: ShaderProgram, shadow_pass: bool, toon: bool = False) -> None:
        prog.set_mat4("u_model", IDENTITY)
        prog.set_mat3("u_normal_mat", IDENTITY[:3, :3])
        prog.set_int("u_use_tex", 0)
        prog.set_int("u_use_lightmap", 1)
        for b in self.batches:
            if shadow_pass:
                if b.casts_shadow:
                    b.mesh.draw()
                continue
            prog.set_vec3("u_tint", *(b.toon_tint if toon else (1.0, 1.0, 1.0)))
            prog.set_float("u_emissive", b.emissive)
            prog.set_float("u_roughness", b.material.roughness)
            prog.set_float("u_metallic", b.material.metallic)
            prog.set_int("u_use_pbr_maps", 1 if b.maps else 0)
            if b.maps:
                for unit, tex in zip((2, 3, 4), b.maps):
                    glBindTextureUnit(unit, tex)
            glBindTextureUnit(5, b.lightmap)
            b.mesh.draw()
        prog.set_int("u_use_lightmap", 0)
        prog.set_int("u_use_pbr_maps", 0)
        prog.set_float("u_metallic", 0.0)

    def delete(self) -> None:
        for b in self.batches:
            b.mesh.delete()
        textures = self.lightmaps + [t for maps in self.pbr_sets.values() for t in maps]
        if textures:
            glDeleteTextures(len(textures), textures)
        self.batches, self.lightmaps, self.pbr_sets = [], [], {}
