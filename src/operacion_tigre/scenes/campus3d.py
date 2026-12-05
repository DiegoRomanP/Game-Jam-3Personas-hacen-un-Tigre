"""3D UNI Campus Hub Scene rendered with OpenGL 3.3 Core (Toon + Blinn-Phong).

Showcases Weeks 9-12 graphics concepts:
- Model, View (look_at), Perspective Projection, and Normal Matrix (M^-1)^T
- Hybrid Blinn-Phong + anime stepped cel-shading + rim light + exponential fog
- Procedural 2D checkerboard floor texture uploaded to GL_TEXTURE_2D
- Wavefront .obj mesh loading (assets/models/uni_tiger.obj, < 1 MB)
- Rich 3D UNI courtyard landmarks (windows, trees, benches, lanterns, station rings),
  wall-clamped third-person camera, articulated NPCs, objective beacon, and victory finale
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_REPEAT,
    GL_RGBA,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glActiveTexture,
    glBindTexture,
    glClear,
    glClearColor,
    glDeleteTextures,
    glEnable,
    glGenTextures,
    glGenerateMipmap,
    glTexImage2D,
    glTexParameteri,
)

from operacion_tigre.engine.math3d import (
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
from operacion_tigre.engine.shader import TOON_3D_FRAG, TOON_3D_VERT, ShaderProgram
from operacion_tigre.game_state import GameState, GameStatus


@dataclass(frozen=True)
class Station:
    act_index: int
    name: str
    prompt: str
    x: float
    z: float
    radius: float = 3.2


STATIONS: tuple[Station, ...] = (
    Station(0, "Patio del Rumor", "[E] Difundir feriado de Keiko", -4.6, 1.8),
    Station(1, "PC del Lab — UNIBOT", "[E] Abrir UNIBOT (generar foto viral)", 5.0, -1.8),
    Station(2, "Puerta del Aula — Delegado", "[E] Hablar con el Delegado", 0.0, -8.3),
)


def _create_checker_texture() -> int:
    """Create a detailed UNI courtyard stone tile texture with grout and subtle grain."""
    size = 128
    img = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            tile = ((x // 64) + (y // 64)) % 2
            border = (x % 64 < 3) or (y % 64 < 3)
            inner_bevel = (x % 64 == 3) or (y % 64 == 3)
            grain = ((x * 13 + y * 29) % 11) - 5
            if border:
                img[y, x] = (128, 118, 106, 255)
            elif inner_bevel:
                img[y, x] = (238, 230, 214, 255)
            elif tile == 0:
                img[y, x] = (224 + grain, 214 + grain, 196 + grain, 255)
            else:
                img[y, x] = (200 + grain, 188 + grain, 168 + grain, 255)

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, img)
    glGenerateMipmap(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def _build_humanoid_mesh(
    shirt_color: tuple[float, float, float],
    pants_color: tuple[float, float, float] = (0.16, 0.20, 0.30),
    hair_color: tuple[float, float, float] = (0.12, 0.10, 0.12),
    accent_color: tuple[float, float, float] | None = None,
    has_glasses: bool = False,
) -> GLMesh:
    skin = (0.94, 0.78, 0.65)
    shoe = (0.12, 0.12, 0.15)
    white = (0.96, 0.96, 0.98)
    parts = [
        # Shoes + legs
        (*build_box_data(0.24, 0.12, 0.30, shoe), (-0.15, 0.06, -0.04)),
        (*build_box_data(0.24, 0.12, 0.30, shoe), (0.15, 0.06, -0.04)),
        (*build_box_data(0.20, 0.56, 0.20, pants_color), (-0.15, 0.38, 0.0)),
        (*build_box_data(0.20, 0.56, 0.20, pants_color), (0.15, 0.38, 0.0)),
        # Torso + collar lapel
        (*build_box_data(0.60, 0.72, 0.34, shirt_color), (0.0, 1.00, 0.0)),
        (*build_box_data(0.24, 0.22, 0.36, white), (0.0, 1.24, -0.01)),
        # Arms + hands
        (*build_box_data(0.18, 0.54, 0.18, shirt_color), (-0.40, 1.00, 0.0)),
        (*build_box_data(0.18, 0.54, 0.18, shirt_color), (0.40, 1.00, 0.0)),
        (*build_box_data(0.15, 0.14, 0.15, skin), (-0.40, 0.68, 0.0)),
        (*build_box_data(0.15, 0.14, 0.15, skin), (0.40, 0.68, 0.0)),
        # Head + hair + eyes (front faces -Z for player, +Z rotated for NPCs)
        (*build_box_data(0.42, 0.42, 0.42, skin), (0.0, 1.58, 0.0)),
        (*build_box_data(0.46, 0.18, 0.46, hair_color), (0.0, 1.80, -0.01)),
        (*build_box_data(0.46, 0.28, 0.12, hair_color), (0.0, 1.64, -0.18)),
        (*build_box_data(0.08, 0.07, 0.04, (0.08, 0.08, 0.10)), (-0.11, 1.60, 0.21)),
        (*build_box_data(0.08, 0.07, 0.04, (0.08, 0.08, 0.10)), (0.11, 1.60, 0.21)),
    ]
    if has_glasses:
        parts.append((*build_box_data(0.15, 0.09, 0.05, (0.88, 0.96, 1.0)), (-0.11, 1.60, 0.22)))
        parts.append((*build_box_data(0.15, 0.09, 0.05, (0.88, 0.96, 1.0)), (0.11, 1.60, 0.22)))
    if accent_color is not None:
        parts.append((*build_box_data(0.42, 0.50, 0.18, accent_color), (0.0, 1.02, -0.24)))
    v, idx = merge_mesh_parts(parts)
    return GLMesh(v, idx)


class Campus3DScene:
    """Walkable 3D Pabellón UNI courtyard hub."""

    def __init__(self, width: int, height: int, assets_root: Path | None = None) -> None:
        self.width = width
        self.height = height
        self.shader = ShaderProgram(TOON_3D_VERT, TOON_3D_FRAG)
        self.floor_tex = _create_checker_texture()

        # Player spawns cleanly inside courtyard with full camera clearance from south wall!
        self.player_x = 0.0
        self.player_z = 5.0
        self.player_yaw = 0.0  # radians: 0 looks toward -Z (straight down campus)
        self.walk_phase = 0.0
        self.time_sec = 0.0

        # Static obstacle AABBs: (min_x, max_x, min_z, max_z)
        self.colliders: list[tuple[float, float, float, float]] = [
            (-1.25, 1.25, -2.75, -0.25),  # Central Golden Tiger pedestal
            (4.1, 7.0, -3.1, -0.5),       # UNIBOT Lab desk
            (-6.5, -4.2, 1.2, 3.0),       # Rumor noticeboard & podium
        ]

        # Build meshes
        self.floor_mesh = GLMesh(*build_plane_data(22.0, 25.0, color=(1.0, 1.0, 1.0), uv_repeat=11.0))
        self.static_world_mesh = self._build_campus_architecture()
        self.unibot_screen_mesh = GLMesh(*build_box_data(1.18, 0.74, 0.08, color=(0.18, 0.95, 1.0)))
        self.beacon_mesh = GLMesh(*build_octahedron_data(0.42, color=(1.0, 0.88, 0.20)))
        self.station_ring_mesh = GLMesh(*build_cylinder_data(1.15, 0.06, 20, color=(1.0, 0.85, 0.22)))
        self.lamp_globe_mesh = GLMesh(*build_octahedron_data(0.24, color=(1.0, 0.94, 0.72)))
        self.confetti_mesh = GLMesh(*build_box_data(0.18, 0.18, 0.18, color=(1.0, 0.85, 0.2)))

        # Load Wavefront .obj Golden UNI Tiger statue (< 1 MB)
        obj_path = (assets_root or Path("assets")) / "models" / "uni_tiger.obj"
        if obj_path.exists():
            t_verts, t_idx = load_obj_file(obj_path, default_color=(0.98, 0.76, 0.20))
        else:
            t_verts, t_idx = parse_obj_text(build_uni_tiger_obj_text(), default_color=(0.98, 0.76, 0.20))
        self.tiger_mesh = GLMesh(t_verts, t_idx)

        # Detailed low-poly characters
        self.player_mesh = _build_humanoid_mesh(
            shirt_color=(0.56, 0.10, 0.18),  # UNI burgundy hoodie
            pants_color=(0.14, 0.18, 0.28),
            hair_color=(0.10, 0.08, 0.09),
            accent_color=(0.20, 0.26, 0.36),  # backpack
        )
        self.keiko_mesh = _build_humanoid_mesh(
            shirt_color=(0.96, 0.44, 0.10),  # vibrant orange blazer
            pants_color=(0.14, 0.14, 0.20),
            hair_color=(0.08, 0.07, 0.08),
        )
        self.delegate_mesh = _build_humanoid_mesh(
            shirt_color=(0.14, 0.36, 0.68),  # class delegate blue jacket
            pants_color=(0.18, 0.20, 0.24),
            hair_color=(0.14, 0.10, 0.09),
            has_glasses=True,
        )

    def _build_campus_architecture(self) -> GLMesh:
        cream = (0.92, 0.88, 0.80)
        maroon = (0.54, 0.11, 0.18)    # UNI burgundy
        maroon_hi = (0.68, 0.16, 0.24)
        trim = (0.78, 0.65, 0.44)
        dark_wood = (0.36, 0.22, 0.14)
        slate = (0.13, 0.28, 0.20)     # blackboard green
        glass = (0.36, 0.66, 0.88)     # sunlit UNI classroom windows
        desk_gray = (0.26, 0.29, 0.35)
        leaf_dark = (0.16, 0.48, 0.22)
        leaf_light = (0.26, 0.64, 0.28)
        lamp_pole = (0.16, 0.18, 0.22)

        parts: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []

        # Central ceremonial UNI burgundy walkway leading from spawn -> Tiger -> Exam Classroom
        parts.append((*build_box_data(2.6, 0.03, 18.0, maroon_hi), (0.0, 0.015, -1.2)))
        parts.append((*build_box_data(2.9, 0.02, 18.2, trim), (0.0, 0.01, -1.2)))

        # Perimeter walls (South wall pushed back to z=11.6 so 3rd-person camera never clips!)
        parts.append((*build_box_data(21.0, 5.2, 0.6, cream), (0.0, 2.6, -10.8)))   # North classroom wall
        parts.append((*build_box_data(21.0, 3.6, 0.6, cream), (0.0, 1.8, 11.6)))    # South wall
        parts.append((*build_box_data(0.6, 4.8, 22.8, cream), (-9.8, 2.4, 0.4)))    # West wall
        parts.append((*build_box_data(0.6, 4.8, 22.8, cream), (9.8, 2.4, 0.4)))     # East wall

        # UNI Burgundy architectural cornice bands & lower wainscoting
        parts.append((*build_box_data(21.2, 0.50, 0.85, maroon), (0.0, 5.25, -10.8)))
        parts.append((*build_box_data(21.2, 0.65, 0.72, maroon), (0.0, 0.32, -10.75)))
        parts.append((*build_box_data(0.85, 0.48, 23.0, maroon), (-9.8, 4.85, 0.4)))
        parts.append((*build_box_data(0.85, 0.48, 23.0, maroon), (9.8, 4.85, 0.4)))

        # Sunlit UNI classroom windows along West & East walls
        for z in (-5.0, -1.0, 3.0, 7.0):
            for x, sx in ((-9.42, 0.14), (9.42, 0.14)):
                parts.append((*build_box_data(sx, 1.75, 2.3, trim), (x, 2.55, z)))
                parts.append((*build_box_data(sx + 0.05, 1.45, 2.0, glass), (x, 2.55, z)))

        # Colonnade pillars + wooden campus benches + wrought-iron street lamps
        for z in (-7.0, -3.0, 1.0, 5.0):
            for x in (-8.3, 8.3):
                parts.append((*build_cylinder_data(0.32, 4.4, 12, cream), (x, 2.2, z)))
                parts.append((*build_box_data(0.88, 0.38, 0.88, maroon), (x, 0.19, z)))
                parts.append((*build_box_data(0.88, 0.34, 0.88, maroon), (x, 4.35, z)))

        # Courtyard wooden benches
        for x, z in ((-7.0, -5.0), (7.0, 3.2), (-7.0, 5.8)):
            parts.append((*build_box_data(0.65, 0.12, 1.85, dark_wood), (x, 0.48, z)))
            parts.append((*build_box_data(0.12, 0.48, 1.85, dark_wood), (x - 0.28, 0.76, z)))
            parts.append((*build_box_data(0.55, 0.46, 0.14, lamp_pole), (x, 0.23, z - 0.72)))
            parts.append((*build_box_data(0.55, 0.46, 0.14, lamp_pole), (x, 0.23, z + 0.72)))

        # Lamp posts around the Tiger plaza
        for lx, lz in ((-3.4, -4.4), (3.4, -4.4), (-3.4, 2.4), (3.4, 2.4)):
            parts.append((*build_cylinder_data(0.08, 3.1, 8, lamp_pole), (lx, 1.55, lz)))
            parts.append((*build_box_data(0.36, 0.14, 0.36, maroon), (lx, 0.07, lz)))

        # North Classroom Doorway ("AULA FINAL") + Decorative Pediment + Blackboards
        parts.append((*build_box_data(2.5, 3.1, 0.28, dark_wood), (0.0, 1.55, -10.42)))
        parts.append((*build_box_data(0.16, 0.40, 0.34, trim), (0.88, 1.45, -10.34)))  # doorknob
        parts.append((*build_box_data(3.3, 0.48, 0.44, maroon), (0.0, 3.30, -10.35)))
        parts.append((*build_box_data(2.6, 0.32, 0.46, trim), (0.0, 3.74, -10.35)))
        parts.append((*build_box_data(3.4, 1.75, 0.14, slate), (-4.5, 2.25, -10.42)))
        parts.append((*build_box_data(3.6, 0.16, 0.22, trim), (-4.5, 1.34, -10.38)))
        parts.append((*build_box_data(3.4, 1.75, 0.14, slate), (4.5, 2.25, -10.42)))
        parts.append((*build_box_data(3.6, 0.16, 0.22, trim), (4.5, 1.34, -10.38)))

        # Central Tiger Pedestal (tiered marble + burgundy base)
        parts.append((*build_box_data(2.4, 0.32, 2.4, maroon), (0.0, 0.16, -1.5)))
        parts.append((*build_box_data(1.9, 0.34, 1.9, cream), (0.0, 0.48, -1.5)))
        parts.append((*build_box_data(1.5, 0.24, 1.5, trim), (0.0, 0.76, -1.5)))

        # Station 1 (West Patio): UNI Noticeboard + Posters + Megaphone Podium
        parts.append((*build_box_data(1.95, 2.2, 0.25, dark_wood), (-5.5, 1.45, 2.2)))
        parts.append((*build_box_data(1.65, 1.35, 0.30, (0.96, 0.92, 0.82)), (-5.5, 1.65, 2.22)))
        # Bright flyer accents on the noticeboard
        parts.append((*build_box_data(0.55, 0.55, 0.33, (0.98, 0.46, 0.12)), (-5.92, 1.78, 2.23)))
        parts.append((*build_box_data(0.55, 0.55, 0.33, (0.20, 0.78, 0.95)), (-5.12, 1.52, 2.23)))
        parts.append((*build_box_data(0.80, 1.08, 0.80, maroon), (-4.6, 0.54, 2.1)))
        parts.append((*build_box_data(0.92, 0.10, 0.92, trim), (-4.6, 1.12, 2.1)))

        # Station 2 (East Lab): UNIBOT Computer Desk, Dual Monitor Frame, Keyboard & Tower
        parts.append((*build_box_data(2.5, 0.14, 1.35, dark_wood), (5.5, 0.92, -1.8)))
        parts.append((*build_box_data(0.14, 0.92, 1.25, desk_gray), (4.35, 0.46, -1.8)))
        parts.append((*build_box_data(0.14, 0.92, 1.25, desk_gray), (6.65, 0.46, -1.8)))
        parts.append((*build_box_data(1.36, 0.88, 0.18, desk_gray), (5.5, 1.50, -2.05)))
        parts.append((*build_box_data(0.70, 0.06, 0.26, (0.16, 0.18, 0.22)), (5.45, 1.02, -1.50)))  # keyboard
        parts.append((*build_box_data(0.40, 0.68, 0.64, (0.16, 0.18, 0.24)), (6.38, 1.32, -1.85)))  # PC tower

        # Layered stylized UNI campus trees in planters
        for x, z in ((-7.2, 8.6), (7.2, 8.6), (-7.2, -8.8), (7.2, -8.8)):
            parts.append((*build_box_data(1.35, 0.65, 1.35, maroon), (x, 0.32, z)))
            parts.append((*build_cylinder_data(0.18, 1.5, 8, dark_wood), (x, 1.25, z)))
            parts.append((*build_box_data(1.45, 0.85, 1.45, leaf_dark), (x, 2.15, z)))
            parts.append((*build_box_data(1.05, 0.72, 1.05, leaf_light), (x, 2.75, z)))

        v, idx = merge_mesh_parts(parts)
        return GLMesh(v, idx)

    def reset_player(self) -> None:
        self.player_x = 0.0
        self.player_z = 5.0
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

    def _blocked(self, x: float, z: float, margin: float = 0.45) -> bool:
        if x < -8.8 or x > 8.8 or z < -9.6 or z > 9.4:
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
    ) -> None:
        self.shader.set_mat4("u_model", model)
        self.shader.set_mat3("u_normal_mat", normal_matrix(model))
        self.shader.set_vec3("u_tint", *tint)
        self.shader.set_float("u_emissive", emissive)
        self.shader.set_int("u_use_tex", 1 if use_tex else 0)
        mesh.draw()

    def render(self, game_state: GameState) -> None:
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)

        if game_state.status == GameStatus.VICTORY:
            glClearColor(0.14, 0.22, 0.42, 1.0)
            fog_col = (0.14, 0.22, 0.42)
        else:
            glClearColor(0.48, 0.72, 0.95, 1.0)
            fog_col = (0.58, 0.76, 0.92)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Camera setup (wall-clamped third-person camera during play; scenic orbit on Title/Victory)
        if game_state.status in (GameStatus.TITLE, GameStatus.VICTORY):
            ang = self.time_sec * (0.75 if game_state.status == GameStatus.VICTORY else 0.35)
            radius = 5.4 if game_state.status == GameStatus.VICTORY else 8.4
            cam_pos = (math.sin(ang) * radius, 3.2, -1.5 + math.cos(ang) * radius)
            cam_target = (0.0, 1.6, -1.5)
        else:
            fwd_x, fwd_z = -math.sin(self.player_yaw), -math.cos(self.player_yaw)
            cx = max(-9.0, min(9.0, self.player_x - fwd_x * 3.8))
            cz = max(-10.0, min(10.8, self.player_z - fwd_z * 3.8))
            cam_pos = (cx, 2.75, cz)
            cam_target = (
                self.player_x + fwd_x * 4.5,
                1.45,
                self.player_z + fwd_z * 4.5,
            )

        view = look_at(cam_pos, cam_target, (0.0, 1.0, 0.0))
        proj = perspective(58.0, self.width / float(self.height), 0.1, 80.0)

        self.shader.use()
        self.shader.set_mat4("u_view", view)
        self.shader.set_mat4("u_proj", proj)
        self.shader.set_vec3("u_cam_pos", *cam_pos)
        self.shader.set_vec3("u_sun_dir", -0.45, -0.82, -0.35)
        self.shader.set_vec3("u_fog_color", *fog_col)
        self.shader.set_float("u_fog_density", 0.018)

        if game_state.status == GameStatus.VICTORY:
            self.shader.set_vec3("u_point_pos", 0.0, 3.2, -1.5)
            self.shader.set_vec3("u_point_color", 1.0, 0.85, 0.25)
        else:
            pulse = 0.85 + 0.15 * math.sin(self.time_sec * 4.0)
            self.shader.set_vec3("u_point_pos", 5.4, 2.0, -1.6)
            self.shader.set_vec3("u_point_color", 0.18 * pulse, 0.88 * pulse, 1.0 * pulse)

        # Textured tiled courtyard floor
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.floor_tex)
        self.shader.set_int("u_tex", 0)
        self._draw_mesh(self.floor_mesh, translate(0.0, 0.0, 0.4), use_tex=True)

        # Static UNI architecture
        self._draw_mesh(self.static_world_mesh, translate(0.0, 0.0, 0.0))

        # Warm glowing courtyard lamp globes
        for lx, lz in ((-3.4, -4.4), (3.4, -4.4), (-3.4, 2.4), (3.4, 2.4)):
            self._draw_mesh(self.lamp_globe_mesh, translate(lx, 3.25, lz), emissive=0.88)

        # Glowing UNIBOT monitor screen
        glow = 0.78 + 0.20 * math.sin(self.time_sec * 5.0)
        self._draw_mesh(
            self.unibot_screen_mesh,
            translate(5.5, 1.50, -1.94),
            tint=(0.35, glow, 1.0),
            emissive=0.88,
        )

        # Central Wavefront .obj Golden UNI Tiger statue
        tigers_n = game_state.tigers_collected
        tiger_spin = self.time_sec * (1.8 if game_state.status == GameStatus.VICTORY else 0.75)
        tiger_bob = 0.06 * math.sin(self.time_sec * 2.5)
        tiger_model = (
            translate(0.0, 0.92 + tiger_bob, -1.5)
            @ rotate_y(tiger_spin)
            @ scale(1.12, 1.12, 1.12)
        )
        self._draw_mesh(self.tiger_mesh, tiger_model, emissive=0.18 + 0.22 * tigers_n)

        # Player avatar (Cachimbo UNI, faces -Z so rotate_y(yaw + pi) aligns eyes forward)
        bob = abs(math.sin(self.walk_phase)) * 0.08
        player_model = translate(self.player_x, bob, self.player_z) @ rotate_y(self.player_yaw + math.pi)
        self._draw_mesh(self.player_mesh, player_model)

        # NPC 1: Keiko (near Patio del Rumor, faces player)
        if not game_state.tigers[0]:
            k_ang = math.atan2(self.player_x - (-5.4), self.player_z - 0.6)
            k_bob = 0.04 * math.sin(self.time_sec * 3.0)
            self._draw_mesh(self.keiko_mesh, translate(-5.4, k_bob, 0.6) @ rotate_y(k_ang))

        # NPC 3: El Delegado guarding the exam room door
        d_ang = math.atan2(self.player_x - 0.0, self.player_z - (-9.1))
        d_bob = 0.03 * math.sin(self.time_sec * 2.4 + 1.0)
        self._draw_mesh(self.delegate_mesh, translate(0.0, d_bob, -9.1) @ rotate_y(d_ang))

        # Spinning golden objective beacon + pulsing ground ring at active station
        st = self.active_station(game_state)
        if st is not None and game_state.status == GameStatus.PLAYING:
            b_y = 2.95 + 0.25 * math.sin(self.time_sec * 4.2)
            beacon_mat = translate(st.x, b_y, st.z) @ rotate_y(self.time_sec * 2.4)
            self._draw_mesh(self.beacon_mesh, beacon_mat, emissive=0.85)
            ring_s = 1.0 + 0.12 * math.sin(self.time_sec * 5.0)
            ring_mat = translate(st.x, 0.04, st.z) @ scale(ring_s, 1.0, ring_s)
            self._draw_mesh(self.station_ring_mesh, ring_mat, emissive=0.72)

        # Victory celebration 3D floating confetti
        if game_state.status == GameStatus.VICTORY:
            colors = [(1.0, 0.85, 0.18), (0.95, 0.25, 0.30), (0.20, 0.90, 1.0), (0.35, 0.95, 0.45)]
            for i in range(24):
                a = self.time_sec * 1.4 + i * (2.0 * math.pi / 24.0)
                r = 1.8 + (i % 4) * 0.65
                y = ((self.time_sec * 1.1 + i * 0.45) % 4.4) + 0.4
                cm = translate(math.cos(a) * r, y, -1.5 + math.sin(a) * r) @ rotate_y(a * 2.0)
                self._draw_mesh(self.confetti_mesh, cm, tint=colors[i % len(colors)], emissive=0.85)

    def delete(self) -> None:
        for m in (
            self.floor_mesh,
            self.static_world_mesh,
            self.unibot_screen_mesh,
            self.beacon_mesh,
            self.station_ring_mesh,
            self.lamp_globe_mesh,
            self.confetti_mesh,
            self.tiger_mesh,
            self.player_mesh,
            self.keiko_mesh,
            self.delegate_mesh,
        ):
            m.delete()
        if self.floor_tex:
            glDeleteTextures(1, [self.floor_tex])
            self.floor_tex = 0
        self.shader.delete()
