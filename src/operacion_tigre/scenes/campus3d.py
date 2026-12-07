"""3D UNI Classroom Hub Scene rendered with OpenGL 4.6 Core (Toon + Blinn-Phong + shadows + HDR bloom).

Showcases Weeks 9-12 graphics concepts:
- Model, View (look_at), Perspective Projection, and Normal Matrix (M^-1)^T
- Hybrid Blinn-Phong + anime stepped cel-shading + rim light + subtle interior fog
- Procedural 2D classroom tile texture uploaded to GL_TEXTURE_2D
- Wavefront .obj mesh loading (assets/models/uni_tiger.obj, < 1 MB)
- Complete enclosed UNI classroom: ceiling with beams & fluorescent lights, front stage,
  chalkboard, projector + screen, wall clock, windows, 6 double-desk rows with laptops
  & notebooks, 12 animated student NPCs that react dynamically as the 3 Tigers spread,
  plus Keiko, El Delegado, UNIBOT workstation, and victory celebration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
from OpenGL.GL import (
    GL_CULL_FACE,
    GL_DEPTH_TEST,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_MAX_TEXTURE_MAX_ANISOTROPY,
    GL_REPEAT,
    GL_RGBA,
    GL_RGBA8,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MAX_ANISOTROPY,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glBindTextureUnit,
    glCreateTextures,
    glDeleteTextures,
    glEnable,
    glGenerateTextureMipmap,
    glGetFloatv,
    glTextureParameterf,
    glTextureParameteri,
    glTextureStorage2D,
    glTextureSubImage2D,
)

from operacion_tigre.engine.ibl import EnvironmentLighting
from operacion_tigre.engine.lights import PointLight, PointLights
from operacion_tigre.engine.math3d import (
    light_space_matrix,
    look_at,
    normal_matrix,
    perspective,
    rotate_y,
    scale,
    translate,
)
from operacion_tigre.engine.mesh import (
    GLMesh,
    build_box_data,
    build_cylinder_data,
    build_octahedron_data,
    build_plane_data,
    build_uni_tiger_obj_text,
    load_obj_file,
    merge_mesh_parts,
    parse_obj_text,
)
from operacion_tigre.engine.particles import MODE_CONFETTI, MODE_OFF, MODE_SPARKS, GpuParticles
from operacion_tigre.engine.postfx import HdrPipeline
from operacion_tigre.engine.shader import (
    TOON_3D_FRAG,
    TOON_3D_VERT,
    FrameUniforms,
    ShaderProgram,
    gl_create,
    pack_frame_block,
)
from operacion_tigre.engine.shadow import ShadowMap
from operacion_tigre.game_state import GameState, GameStatus


@dataclass(frozen=True)
class Station:
    act_index: int
    name: str
    prompt: str
    x: float
    z: float
    radius: float = 3.4


@dataclass(frozen=True)
class StudentNPC:
    x: float
    z: float
    yaw: float
    mesh_idx: int
    phase: float
    seated: bool = True


STATIONS: tuple[Station, ...] = (
    Station(0, "Mural del Salón", "[E] Difundir feriado de Keiko", -7.5, 2.0),
    Station(1, "PC del Salón — UNIBOT", "[E] Abrir UNIBOT (generar foto viral)", 7.5, -1.4),
    Station(2, "Estrado — El Delegado", "[E] Hablar con el Delegado", 0.0, -7.2),
)


def _create_classroom_floor_texture() -> int:
    """Create a polished UNI classroom terrazzo/ceramic floor tile texture."""
    size = 128
    img = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            tile = ((x // 64) + (y // 64)) % 2
            border = (x % 64 < 2) or (y % 64 < 2)
            speckle = ((x * 19 + y * 37) % 13) - 6
            if border:
                img[y, x] = (145, 138, 128, 255)
            elif tile == 0:
                img[y, x] = (224 + speckle, 218 + speckle, 206 + speckle, 255)
            else:
                img[y, x] = (210 + speckle, 203 + speckle, 190 + speckle, 255)

    tex_id = gl_create(glCreateTextures, GL_TEXTURE_2D)
    glTextureStorage2D(tex_id, 8, GL_RGBA8, size, size)
    glTextureSubImage2D(tex_id, 0, 0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, img)
    glTextureParameteri(tex_id, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTextureParameteri(tex_id, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTextureParameteri(tex_id, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTextureParameteri(tex_id, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTextureParameterf(tex_id, GL_TEXTURE_MAX_ANISOTROPY, min(16.0, float(glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY))))
    glGenerateTextureMipmap(tex_id)
    return tex_id


class Campus3DScene:
    """Walkable 3D UNI Classroom hub filled with desks, laptops, and animated student NPCs."""

    def __init__(self, width: int, height: int, assets_root: Path | None = None, quality: str = "high") -> None:
        self.width = width
        self.height = height
        self.shader = ShaderProgram(TOON_3D_VERT, TOON_3D_FRAG)
        self.frame = FrameUniforms()
        self.shadow = ShadowMap()
        self.hdr = HdrPipeline(width, height, quality=quality)
        self.particles = GpuParticles()
        probe = (assets_root or Path("assets")) / "scenes" / "classroom_probe.png"
        self.env = EnvironmentLighting(probe) if probe.exists() else None
        self.shading_mode = 0 if self.env else 1
        self.point_lights = PointLights()
        self._program = self.shader
        self._shadow_pass = False
        self._particle_clock = 0.0
        self.floor_tex = _create_classroom_floor_texture()

        # Player spawns in the central classroom aisle looking straight toward the board & students
        self.player_x = 0.0
        self.player_z = 7.4
        self.player_yaw = 0.0  # 0 looks toward -Z (front of classroom)
        self.walk_phase = 0.0
        self.time_sec = 0.0

        # Clean walkable corridors: center aisle (x in [-2.3, 2.3]), outer aisles (x < -6.1 or x > 6.1), front & back
        self.colliders: list[tuple[float, float, float, float]] = [
            (-5.8, -2.5, -2.3, 5.2),     # Left bank of 3 classroom desk rows
            (2.5, 5.8, -2.3, 5.2),       # Right bank of 3 classroom desk rows
            (-1.05, 1.05, -5.2, -3.2),   # Central UNI Tiger showcase pedestal
            (7.5, 9.6, -2.7, -0.1),      # UNIBOT Lab computer workstation (East)
            (-9.6, -7.8, 0.8, 3.2),      # Mural & podium (West)
            (2.2, 5.4, -9.8, -8.3),      # Empty Professor's desk on front stage
        ]

        # Classroom geometry
        self.floor_mesh = GLMesh(*build_plane_data(20.6, 23.0, color=(1.0, 1.0, 1.0), uv_repeat=11.0))
        self.shell_mesh, self.static_world_mesh = self._build_classroom_architecture()
        self.lights_mesh = self._build_ceiling_lights_and_screens()
        self.unibot_screen_mesh = GLMesh(*build_box_data(0.10, 0.78, 1.24, color=(0.18, 0.95, 1.0)))
        self.beacon_mesh = GLMesh(*build_octahedron_data(0.42, color=(1.0, 0.88, 0.20)))
        self.station_ring_mesh = GLMesh(*build_cylinder_data(1.15, 0.06, 20, color=(1.0, 0.85, 0.22)))

        # Wavefront .obj Golden UNI Tiger statue (< 1 MB) displayed as Computación Gráfica centerpiece
        obj_path = (assets_root or Path("assets")) / "models" / "uni_tiger.obj"
        if obj_path.exists():
            t_verts, t_idx = load_obj_file(obj_path, default_color=(0.98, 0.76, 0.20))
        else:
            t_verts, t_idx = parse_obj_text(build_uni_tiger_obj_text(), default_color=(0.98, 0.76, 0.20))
        self.tiger_mesh = GLMesh(t_verts, t_idx)

        # Load real Wavefront .obj + .mtl smooth organic layered 3D character models (< 300 KB each)
        models_dir = (assets_root or Path("assets")) / "models"
        self.player_mesh = GLMesh(*load_obj_file(models_dir / "player_uni.obj"))
        self.keiko_mesh = GLMesh(*load_obj_file(models_dir / "keiko_npc.obj"))
        self.delegate_mesh = GLMesh(*load_obj_file(models_dir / "delegate_npc.obj"))

        # Diverse UNI Student NPCs sharing the smooth organic .obj geometry via .mtl layer overrides!
        student_palettes = [
            ((0.18, 0.44, 0.58), (0.14, 0.14, 0.18), (0.10, 0.08, 0.08), (0.94, 0.77, 0.64), True),   # teal + glasses
            ((0.68, 0.18, 0.24), (0.18, 0.22, 0.30), (0.18, 0.12, 0.08), (0.88, 0.68, 0.54), False),  # UNI crimson
            ((0.24, 0.50, 0.28), (0.16, 0.18, 0.24), (0.09, 0.08, 0.10), (0.95, 0.80, 0.68), False),  # olive green
            ((0.76, 0.56, 0.18), (0.18, 0.18, 0.24), (0.12, 0.09, 0.08), (0.84, 0.64, 0.50), True),   # mustard + glasses
            ((0.36, 0.24, 0.56), (0.14, 0.16, 0.22), (0.08, 0.07, 0.09), (0.92, 0.74, 0.60), False),  # purple hoodie
            ((0.26, 0.30, 0.38), (0.14, 0.14, 0.18), (0.22, 0.15, 0.10), (0.96, 0.82, 0.70), True),   # slate + glasses
        ]
        self.seated_student_meshes = [
            GLMesh(
                *load_obj_file(
                    models_dir / ("student_seated_glasses.obj" if gl else "student_seated.obj"),
                    material_overrides={"shirt": sh, "pants": pa, "hair": ha, "skin": sk},
                )
            )
            for sh, pa, ha, sk, gl in student_palettes
        ]
        self.standing_student_meshes = [
            GLMesh(
                *load_obj_file(
                    models_dir / "student_standing.obj",
                    material_overrides={
                        "shirt": (0.20, 0.48, 0.62),
                        "pants": (0.16, 0.18, 0.24),
                        "hair": (0.10, 0.08, 0.08),
                    },
                )
            ),
            GLMesh(
                *load_obj_file(
                    models_dir / "student_standing.obj",
                    material_overrides={
                        "shirt": (0.64, 0.24, 0.30),
                        "pants": (0.16, 0.18, 0.24),
                        "hair": (0.16, 0.11, 0.08),
                        "skin": (0.88, 0.69, 0.56),
                    },
                )
            ),
        ]

        # 12 Seated students filling all 6 double desks + 2 standing classmates chatting near back!
        # Note: seated humanoid faces +Z, so yaw = pi faces -Z (toward the chalkboard!)
        self.students: tuple[StudentNPC, ...] = (
            # Left desk rows (x = -4.9 and -3.4)
            StudentNPC(-4.9, -1.15, math.pi, 0, 0.0, seated=True),
            StudentNPC(-3.4, -1.15, math.pi, 1, 0.8, seated=True),
            StudentNPC(-4.9, 1.85, math.pi, 2, 1.6, seated=True),
            StudentNPC(-3.4, 1.85, math.pi, 3, 2.3, seated=True),
            StudentNPC(-4.9, 4.85, math.pi, 4, 3.1, seated=True),
            StudentNPC(-3.4, 4.85, math.pi, 5, 3.9, seated=True),
            # Right desk rows (x = +3.4 and +4.9)
            StudentNPC(3.4, -1.15, math.pi, 5, 0.5, seated=True),
            StudentNPC(4.9, -1.15, math.pi, 0, 1.2, seated=True),
            StudentNPC(3.4, 1.85, math.pi, 1, 2.0, seated=True),
            StudentNPC(4.9, 1.85, math.pi, 2, 2.8, seated=True),
            StudentNPC(3.4, 4.85, math.pi, 4, 3.4, seated=True),
            StudentNPC(4.9, 4.85, math.pi, 3, 4.1, seated=True),
            # 2 Standing classmates whispering at back-left & back-right of the classroom!
            StudentNPC(-6.8, 7.2, 0.6, 0, 1.1, seated=False),
            StudentNPC(6.8, 7.0, -0.7, 1, 2.4, seated=False),
        )

    def _build_classroom_architecture(self) -> tuple[GLMesh, GLMesh]:
        wall_cream = (0.91, 0.89, 0.84)
        ceiling_col = (0.86, 0.87, 0.90)
        maroon = (0.54, 0.11, 0.18)       # UNI burgundy trim
        maroon_hi = (0.64, 0.15, 0.22)
        trim = (0.78, 0.66, 0.46)
        wood = (0.52, 0.34, 0.20)
        dark_wood = (0.34, 0.21, 0.13)
        metal = (0.22, 0.25, 0.30)
        chair_blue = (0.18, 0.34, 0.56)
        board_green = (0.11, 0.29, 0.20)
        screen_white = (0.94, 0.95, 0.97)
        sky_glass = (0.52, 0.78, 0.96)
        paper = (0.96, 0.96, 0.92)
        laptop_body = (0.18, 0.20, 0.25)

        shell: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
        parts: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []

        # Central classroom walkway runner
        parts.append((*build_box_data(2.2, 0.02, 16.5, maroon_hi), (0.0, 0.01, -0.5)))
        parts.append((*build_box_data(2.45, 0.015, 16.7, trim), (0.0, 0.008, -0.5)))

        # Enclosed 4 Classroom Walls + Structural Ceiling Slab
        shell.append((*build_box_data(20.6, 5.4, 0.5, wall_cream), (0.0, 2.7, -10.8)))   # North (board wall)
        shell.append((*build_box_data(20.6, 5.4, 0.5, wall_cream), (0.0, 2.7, 11.4)))    # South (back wall)
        shell.append((*build_box_data(0.5, 5.4, 22.4, wall_cream), (-10.0, 2.7, 0.3)))   # West wall
        shell.append((*build_box_data(0.5, 5.4, 22.4, wall_cream), (10.0, 2.7, 0.3)))    # East wall
        shell.append((*build_box_data(20.6, 0.25, 22.4, ceiling_col), (0.0, 5.45, 0.3))) # Ceiling!

        # Ceiling Structural Beams (UNI burgundy transverse beams)
        for z in (-7.5, -2.5, 2.5, 7.5):
            shell.append((*build_box_data(19.8, 0.30, 0.34, maroon), (0.0, 5.20, z)))

        # UNI Lower Wainscoting & Wall Columns
        parts.append((*build_box_data(20.0, 0.90, 0.14, maroon), (0.0, 0.45, -10.50)))
        parts.append((*build_box_data(0.14, 0.90, 22.0, maroon), (-9.70, 0.45, 0.3)))
        parts.append((*build_box_data(0.14, 0.90, 22.0, maroon), (9.70, 0.45, 0.3)))
        for z in (-6.5, -1.5, 3.5, 8.5):
            for x in (-9.55, 9.55):
                parts.append((*build_box_data(0.42, 5.2, 0.42, (0.84, 0.82, 0.78)), (x, 2.6, z)))

        # Large Bright Classroom Windows on West & East Walls (with frames & mullions)
        for z in (-4.0, 1.0, 6.0):
            for x, dx in ((-9.68, 0.08), (9.68, -0.08)):
                parts.append((*build_box_data(0.14, 2.0, 3.4, metal), (x, 2.85, z)))
                parts.append((*build_box_data(0.10, 1.78, 3.16, sky_glass), (x + dx * 0.5, 2.85, z)))
                # Window mullion crossbars
                parts.append((*build_box_data(0.15, 0.08, 3.2, metal), (x + dx * 0.6, 2.85, z)))
                parts.append((*build_box_data(0.15, 1.85, 0.08, metal), (x + dx * 0.6, 2.85, z)))

        # Back Wall (South) UNI Poster Boards & Lockers so looking back feels complete
        for lx in (-6.0, -3.5, 3.5, 6.0):
            parts.append((*build_box_data(1.8, 2.2, 0.55, (0.28, 0.36, 0.48)), (lx, 1.1, 10.9)))
            parts.append((*build_box_data(1.6, 0.10, 0.58, trim), (lx, 2.22, 10.9)))

        # FRONT OF CLASSROOM (North): Raised Stage + Giant Green Chalkboard + Projector Screen + Clock
        parts.append((*build_box_data(12.4, 0.24, 2.6, dark_wood), (0.0, 0.12, -9.4)))
        # Giant Green Chalkboard
        parts.append((*build_box_data(9.4, 2.35, 0.16, trim), (-0.4, 2.60, -10.48)))
        parts.append((*build_box_data(9.0, 2.05, 0.18, board_green), (-0.4, 2.60, -10.45)))
        parts.append((*build_box_data(9.2, 0.12, 0.28, trim), (-0.4, 1.48, -10.38)))  # chalk tray
        # Pulled-down Projection Screen (right of chalkboard) with colorful OpenGL diagram bands
        parts.append((*build_box_data(2.8, 2.0, 0.12, screen_white), (6.0, 2.70, -10.42)))
        parts.append((*build_box_data(2.96, 0.16, 0.20, metal), (6.0, 3.74, -10.40)))
        parts.append((*build_box_data(0.95, 0.70, 0.14, (0.22, 0.62, 0.92)), (5.5, 2.85, -10.40)))
        parts.append((*build_box_data(0.95, 0.70, 0.14, (0.94, 0.44, 0.20)), (6.5, 2.55, -10.40)))
        # Ceiling-mounted Projector aimed at the screen
        parts.append((*build_cylinder_data(0.06, 0.85, 8, metal), (6.0, 4.95, -6.2)))
        parts.append((*build_box_data(0.70, 0.24, 0.55, (0.92, 0.92, 0.95)), (6.0, 4.48, -6.2)))
        # Wall Clock facing classroom above chalkboard (frame, white face, clock hands)
        parts.append((*build_box_data(0.68, 0.68, 0.12, metal), (-0.4, 4.35, -10.48)))
        parts.append((*build_box_data(0.56, 0.56, 0.14, screen_white), (-0.4, 4.35, -10.46)))
        parts.append((*build_box_data(0.05, 0.22, 0.16, metal), (-0.4, 4.44, -10.44)))
        parts.append((*build_box_data(0.18, 0.05, 0.16, maroon), (-0.32, 4.35, -10.44)))
        # Classroom Entrance Door (North-West corner)
        parts.append((*build_box_data(2.1, 3.0, 0.22, dark_wood), (-7.7, 1.50, -10.45)))
        parts.append((*build_box_data(2.4, 0.34, 0.28, maroon), (-7.7, 3.12, -10.42)))
        parts.append((*build_box_data(0.14, 0.34, 0.28, trim), (-6.9, 1.45, -10.36)))

        # Empty Professor's Desk on Stage (with open binder & laptop!)
        parts.append((*build_box_data(2.4, 0.12, 1.10, wood), (3.8, 1.08, -9.0)))
        parts.append((*build_box_data(2.2, 0.84, 0.95, dark_wood), (3.8, 0.64, -9.0)))
        parts.append((*build_box_data(0.54, 0.04, 0.38, laptop_body), (3.4, 1.16, -9.0)))
        parts.append((*build_box_data(0.54, 0.34, 0.04, laptop_body), (3.4, 1.32, -8.82)))
        parts.append((*build_box_data(0.44, 0.05, 0.34, paper), (4.3, 1.16, -9.0)))

        # Central Golden UNI Tiger Showcase Pedestal (front-center of classroom)
        parts.append((*build_box_data(2.0, 0.30, 2.0, maroon), (0.0, 0.15, -4.2)))
        parts.append((*build_box_data(1.6, 0.34, 1.6, wall_cream), (0.0, 0.46, -4.2)))
        parts.append((*build_box_data(1.3, 0.22, 1.3, trim), (0.0, 0.72, -4.2)))

        # 6 DOUBLE-SEATER UNI CLASSROOM DESKS + 12 CHAIRS + LAPTOPS + NOTEBOOKS!
        for bank_x in (-4.15, 4.15):
            for row_z in (-1.8, 1.2, 4.2):
                # Long 2-student desk top + front modesty panel + steel legs
                parts.append((*build_box_data(3.15, 0.10, 0.84, wood), (bank_x, 0.88, row_z)))
                parts.append((*build_box_data(3.00, 0.44, 0.08, dark_wood), (bank_x, 0.62, row_z - 0.36)))
                for lx in (-1.45, 1.45):
                    parts.append((*build_box_data(0.10, 0.86, 0.74, metal), (bank_x + lx, 0.43, row_z)))

                # 2 Chairs + 2 Open Laptops / Exam Notebooks per desk row!
                for seat_dx in (-0.75, 0.75):
                    sx = bank_x + seat_dx
                    cz = row_z + 0.68
                    # Chair seat, backrest & legs
                    parts.append((*build_box_data(0.52, 0.08, 0.50, chair_blue), (sx, 0.48, cz)))
                    parts.append((*build_box_data(0.52, 0.48, 0.08, chair_blue), (sx, 0.76, cz + 0.23)))
                    parts.append((*build_box_data(0.06, 0.48, 0.44, metal), (sx - 0.22, 0.24, cz)))
                    parts.append((*build_box_data(0.06, 0.48, 0.44, metal), (sx + 0.22, 0.24, cz)))
                    # Laptop & exam sheets on desk
                    parts.append((*build_box_data(0.46, 0.04, 0.34, laptop_body), (sx - 0.16, 0.95, row_z + 0.06)))
                    parts.append((*build_box_data(0.46, 0.30, 0.04, laptop_body), (sx - 0.16, 1.10, row_z - 0.11)))
                    parts.append((*build_box_data(0.32, 0.03, 0.38, paper), (sx + 0.34, 0.95, row_z + 0.04)))

        # Station 1 (West Wall): Classroom Noticeboard + Posters + Keiko's Podium
        parts.append((*build_box_data(0.24, 2.1, 2.3, dark_wood), (-9.45, 2.0, 2.0)))
        parts.append((*build_box_data(0.28, 1.55, 1.95, (0.95, 0.91, 0.82)), (-9.42, 2.05, 2.0)))
        parts.append((*build_box_data(0.31, 0.55, 0.55, (0.98, 0.46, 0.12)), (-9.40, 2.22, 1.55)))
        parts.append((*build_box_data(0.31, 0.55, 0.55, (0.20, 0.78, 0.95)), (-9.40, 1.92, 2.35)))
        parts.append((*build_box_data(0.85, 1.05, 0.95, maroon), (-8.55, 0.52, 2.0)))
        parts.append((*build_box_data(0.95, 0.10, 1.05, trim), (-8.55, 1.08, 2.0)))

        # Station 2 (East Wall): UNIBOT Lab Computer Desk + Monitor Frame + Keyboard + Tower
        parts.append((*build_box_data(1.35, 0.14, 2.4, dark_wood), (8.65, 0.92, -1.4)))
        parts.append((*build_box_data(1.25, 0.92, 0.14, metal), (8.65, 0.46, -2.5)))
        parts.append((*build_box_data(1.25, 0.92, 0.14, metal), (8.65, 0.46, -0.3)))
        parts.append((*build_box_data(0.18, 0.92, 1.40, metal), (9.00, 1.52, -1.4)))
        parts.append((*build_box_data(0.28, 0.06, 0.72, (0.16, 0.18, 0.22)), (8.38, 1.02, -1.4)))  # keyboard
        parts.append((*build_box_data(0.60, 0.68, 0.42, (0.16, 0.18, 0.24)), (8.70, 1.32, -2.25))) # PC tower

        return GLMesh(*merge_mesh_parts(shell)), GLMesh(*merge_mesh_parts(parts))

    def _build_ceiling_lights_and_screens(self) -> GLMesh:
        """Emissive fluorescent ceiling panels + glowing laptop displays on student desks."""
        lamp_white = (0.98, 0.98, 1.0)
        laptop_glow = (0.48, 0.86, 1.0)
        parts: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []

        # 6 Classroom Fluorescent Light Fixtures mounted on the ceiling
        for x in (-4.4, 4.4):
            for z in (-5.0, 0.0, 5.0):
                parts.append((*build_box_data(2.2, 0.08, 0.55, lamp_white), (x, 5.28, z)))

        # Glowing laptop screens across all 12 student workstations
        for bank_x in (-4.15, 4.15):
            for row_z in (-1.8, 1.2, 4.2):
                for seat_dx in (-0.75, 0.75):
                    sx = bank_x + seat_dx - 0.16
                    parts.append((*build_box_data(0.40, 0.24, 0.02, laptop_glow), (sx, 1.10, row_z - 0.08)))

        v, idx = merge_mesh_parts(parts)
        return GLMesh(v, idx)

    def reset_player(self) -> None:
        self.player_x = 0.0
        self.player_z = 7.4
        self.player_yaw = 0.0
        self.walk_phase = 0.0

    def active_station(self, game_state: GameState) -> Station | None:
        idx = game_state.active_act_index
        if 0 <= idx < len(STATIONS):
            return STATIONS[idx]
        return None

    def nearby_active_station(self, game_state: GameState) -> Station | None:
        st = self.active_station(game_state)
        if st is None:
            return None
        dist = math.hypot(self.player_x - st.x, self.player_z - st.z)
        return st if dist <= st.radius else None

    def objective_guidance(self, game_state: GameState) -> tuple[float, float] | None:
        st = self.active_station(game_state)
        if st is None:
            return None
        dx = st.x - self.player_x
        dz = st.z - self.player_z
        dist = math.hypot(dx, dz)
        fwd_x, fwd_z = -math.sin(self.player_yaw), -math.cos(self.player_yaw)
        right_x, right_z = math.cos(self.player_yaw), -math.sin(self.player_yaw)
        dot_f = dx * fwd_x + dz * fwd_z
        dot_r = dx * right_x + dz * right_z
        rel_angle = math.atan2(dot_r, dot_f)
        return rel_angle, dist

    def _blocked(self, x: float, z: float, margin: float = 0.42) -> bool:
        if x < -9.0 or x > 9.0 or z < -8.2 or z > 9.6:
            return True
        for min_x, max_x, min_z, max_z in self.colliders:
            if (min_x - margin) <= x <= (max_x + margin) and (min_z - margin) <= z <= (max_z + margin):
                return True
        return False

    def update(self, dt: float, keys: pygame.key.ScancodeWrapper, game_state: GameState) -> None:
        self.time_sec += dt
        if game_state.status != GameStatus.PLAYING:
            return

        turn_speed = 2.2
        if keys[pygame.K_LEFT]:
            self.player_yaw += turn_speed * dt
        if keys[pygame.K_RIGHT]:
            self.player_yaw -= turn_speed * dt

        move_fwd = 0.0
        move_right = 0.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            move_fwd += 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            move_fwd -= 1.0
        if keys[pygame.K_d]:
            move_right += 1.0
        if keys[pygame.K_a]:
            move_right -= 1.0

        mag = math.hypot(move_fwd, move_right)
        if mag > 0.01:
            move_fwd /= mag
            move_right /= mag
            speed = 6.2
            fwd_x, fwd_z = -math.sin(self.player_yaw), -math.cos(self.player_yaw)
            right_x, right_z = math.cos(self.player_yaw), -math.sin(self.player_yaw)
            dx = (fwd_x * move_fwd + right_x * move_right) * speed * dt
            dz = (fwd_z * move_fwd + right_z * move_right) * speed * dt

            nx = self.player_x + dx
            nz = self.player_z + dz
            if not self._blocked(nx, self.player_z):
                self.player_x = nx
            if not self._blocked(self.player_x, nz):
                self.player_z = nz
            self.walk_phase += dt * 10.5

    def apply_mouse_drag(self, rel_x: int) -> None:
        self.player_yaw -= rel_x * 0.0065

    def _draw_mesh(
        self,
        mesh: GLMesh,
        model: np.ndarray,
        *,
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        emissive: float = 0.0,
        use_tex: bool = False,
        casts_shadow: bool = True,
    ) -> None:
        if self._shadow_pass and not casts_shadow:
            return
        prog = self._program
        prog.set_mat4("u_model", model)
        prog.set_mat3("u_normal_mat", normal_matrix(model))
        prog.set_vec3("u_tint", *tint)
        prog.set_float("u_emissive", emissive)
        prog.set_int("u_use_tex", 1 if use_tex else 0)
        mesh.draw()

    def _camera(self, game_state: GameState) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if game_state.status in (GameStatus.TITLE, GameStatus.VICTORY):
            ang = self.time_sec * (0.65 if game_state.status == GameStatus.VICTORY else 0.30)
            radius = 5.4 if game_state.status == GameStatus.VICTORY else 7.6
            cx = max(-8.6, min(8.6, math.sin(ang) * radius))
            cz = max(-8.8, min(9.8, 0.6 + math.cos(ang) * radius))
            return (cx, 3.1, cz), (0.0, 1.5, -3.5)
        fwd_x, fwd_z = -math.sin(self.player_yaw), -math.cos(self.player_yaw)
        cx = max(-9.1, min(9.1, self.player_x - fwd_x * 3.5))
        cz = max(-9.6, min(10.5, self.player_z - fwd_z * 3.5))
        target = (self.player_x + fwd_x * 4.8, 1.48, self.player_z + fwd_z * 4.8)
        return (cx, 2.75, cz), target

    def render(self, game_state: GameState) -> None:
        victory = game_state.status == GameStatus.VICTORY
        clear_col = (0.14, 0.20, 0.36) if victory else (0.76, 0.80, 0.86)
        fog_col = (0.18, 0.24, 0.38) if victory else (0.78, 0.81, 0.85)
        if victory:
            point_pos, point_col = (0.0, 3.6, -3.5), (1.0, 0.85, 0.25)
        else:
            pulse = 0.86 + 0.14 * math.sin(self.time_sec * 4.0)
            point_pos, point_col = (8.2, 2.2, -1.4), (0.20 * pulse, 0.88 * pulse, 1.0 * pulse)

        sun_dir = (-0.35, -0.88, -0.28)
        cam_pos, cam_target = self._camera(game_state)
        self.frame.update(
            pack_frame_block(
                look_at(cam_pos, cam_target, (0.0, 1.0, 0.0)),
                perspective(60.0, self.width / float(self.height), 0.1, 80.0),
                light_space_matrix(sun_dir, (0.0, 1.5, 0.3), 15.5),
                cam_pos,
                sun_dir,
                point_pos,
                point_col,
                fog_col,
                0.012,
                (3.2, 3.1, 2.9),
                self.env.sh9 if self.env else None,
            )
        )
        self.point_lights.update([PointLight(point_pos, point_col, 14.0, 8.0)])
        self.point_lights.bind()

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)

        self._program = self.shadow.begin()
        self._shadow_pass = True
        self._draw_scene(game_state)
        self._shadow_pass = False
        self.shadow.end()

        self.hdr.begin(clear_col)
        self._program = self.shader
        self.shader.use()
        self.shader.set_int("u_shading_mode", self.shading_mode)
        self.shader.set_int("u_use_env", 1 if self.env else 0)
        self.shader.set_float("u_roughness", 0.6)
        if self.env:
            self.env.bind()
        glBindTextureUnit(0, self.floor_tex)
        self._draw_scene(game_state)

        st = self.active_station(game_state)
        if victory:
            mode, emitter = MODE_CONFETTI, (0.0, 5.0, 0.0)
        elif st is not None and game_state.status == GameStatus.PLAYING:
            mode, emitter = MODE_SPARKS, (st.x, 2.95, st.z)
        else:
            mode, emitter = MODE_OFF, (0.0, 0.0, 0.0)
        dt = min(max(self.time_sec - self._particle_clock, 0.0), 0.05)
        self._particle_clock = self.time_sec
        self.particles.update(dt, self.time_sec, mode, emitter)
        self.particles.draw()

        self.hdr.end(self.shadow.depth_tex, self.time_sec)

    def _draw_scene(self, game_state: GameState) -> None:
        # Textured classroom tile floor
        self._draw_mesh(self.floor_mesh, translate(0.0, 0.0, 0.3), use_tex=True, casts_shadow=False)

        # Static UNI Classroom architecture & furniture
        self._draw_mesh(self.shell_mesh, translate(0.0, 0.0, 0.0), casts_shadow=False)
        self._draw_mesh(self.static_world_mesh, translate(0.0, 0.0, 0.0))

        # Bright classroom fluorescent ceiling lights & glowing laptop screens
        self._draw_mesh(self.lights_mesh, translate(0.0, 0.0, 0.0), emissive=0.92, casts_shadow=False)

        # Glowing UNIBOT monitor screen (East Lab station)
        glow = 0.78 + 0.20 * math.sin(self.time_sec * 5.0)
        self._draw_mesh(
            self.unibot_screen_mesh,
            translate(8.88, 1.52, -1.4),
            tint=(0.35, glow, 1.0),
            emissive=0.90,
        )

        # Central Wavefront .obj Golden UNI Tiger statue on display pedestal
        tigers_n = game_state.tigers_collected
        tiger_spin = self.time_sec * (1.8 if game_state.status == GameStatus.VICTORY else 0.75)
        tiger_bob = 0.05 * math.sin(self.time_sec * 2.5)
        tiger_model = (
            translate(0.0, 0.88 + tiger_bob, -4.2)
            @ rotate_y(tiger_spin)
            @ scale(1.05, 1.05, 1.05)
        )
        self._draw_mesh(self.tiger_mesh, tiger_model, emissive=0.18 + 0.22 * tigers_n)

        # 12 ANIMATED UNI CLASSMATE NPCs — react dynamically to the 3 Tigers rumor!
        for st_npc in self.students:
            if game_state.status == GameStatus.VICTORY:
                # Everybody jumps and cheers because the final exam is cancelled!
                dy = abs(math.sin(self.time_sec * 6.5 + st_npc.phase)) * 0.42
                dyaw = math.sin(self.time_sec * 4.0 + st_npc.phase) * 0.55
            elif tigers_n == 2:
                # Excited buzz looking at viral UNIBOT photo!
                dy = abs(math.sin(self.time_sec * 4.2 + st_npc.phase)) * 0.10
                dyaw = math.sin(self.time_sec * 3.0 + st_npc.phase) * 0.38
            elif tigers_n == 1:
                # Whispering to seatmates about Keiko's holiday rumor!
                dy = 0.02 * math.sin(self.time_sec * 2.8 + st_npc.phase)
                dyaw = math.sin(self.time_sec * 1.9 + st_npc.phase) * 0.28
            else:
                # Calmly studying / typing before exam
                dy = 0.015 * math.sin(self.time_sec * 1.8 + st_npc.phase)
                dyaw = 0.06 * math.sin(self.time_sec * 1.1 + st_npc.phase)

            mesh = (
                self.seated_student_meshes[st_npc.mesh_idx]
                if st_npc.seated
                else self.standing_student_meshes[st_npc.mesh_idx]
            )
            m = translate(st_npc.x, dy, st_npc.z) @ rotate_y(st_npc.yaw + dyaw)
            self._draw_mesh(mesh, m)

        # Player avatar (Cachimbo UNI walking down the aisle)
        bob = abs(math.sin(self.walk_phase)) * 0.08
        player_model = translate(self.player_x, bob, self.player_z) @ rotate_y(self.player_yaw + math.pi)
        self._draw_mesh(self.player_mesh, player_model)

        # NPC 1: Keiko by the West Classroom Noticeboard
        if not game_state.tigers[0]:
            k_ang = math.atan2(self.player_x - (-7.5), self.player_z - 1.1)
            k_bob = 0.04 * math.sin(self.time_sec * 3.0)
            self._draw_mesh(self.keiko_mesh, translate(-7.5, k_bob, 1.1) @ rotate_y(k_ang))

        # NPC 3: El Delegado standing on the front stage by the chalkboard
        d_ang = math.atan2(self.player_x - 0.0, self.player_z - (-8.6))
        d_bob = 0.03 * math.sin(self.time_sec * 2.4 + 1.0)
        self._draw_mesh(self.delegate_mesh, translate(0.0, 0.24 + d_bob, -8.6) @ rotate_y(d_ang))

        # Spinning golden objective beacon + pulsing floor ring at active station
        st = self.active_station(game_state)
        if st is not None and game_state.status == GameStatus.PLAYING:
            b_y = 2.95 + 0.24 * math.sin(self.time_sec * 4.2)
            beacon_mat = translate(st.x, b_y, st.z) @ rotate_y(self.time_sec * 2.4)
            self._draw_mesh(self.beacon_mesh, beacon_mat, emissive=0.85, casts_shadow=False)
            ring_s = 1.0 + 0.12 * math.sin(self.time_sec * 5.0)
            ring_mat = translate(st.x, 0.04, st.z) @ scale(ring_s, 1.0, ring_s)
            self._draw_mesh(self.station_ring_mesh, ring_mat, emissive=0.72, casts_shadow=False)

    def delete(self) -> None:
        for m in (
            self.floor_mesh,
            self.static_world_mesh,
            self.lights_mesh,
            self.unibot_screen_mesh,
            self.beacon_mesh,
            self.station_ring_mesh,
            self.shell_mesh,
            self.tiger_mesh,
            self.player_mesh,
            self.keiko_mesh,
            self.delegate_mesh,
            *self.seated_student_meshes,
            *self.standing_student_meshes,
        ):
            m.delete()
        if self.floor_tex:
            glDeleteTextures(1, [self.floor_tex])
            self.floor_tex = 0
        self.shader.delete()
        self.frame.delete()
        self.point_lights.delete()
        if self.env:
            self.env.delete()
        self.shadow.delete()
        self.hdr.delete()
        self.particles.delete()
