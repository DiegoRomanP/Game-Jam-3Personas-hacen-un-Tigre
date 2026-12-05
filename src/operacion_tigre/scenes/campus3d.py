"""3D UNI Campus Hub Scene rendered with OpenGL 3.3 Core (Toon + Blinn-Phong).

Showcases Weeks 9-12 graphics concepts:
- Model, View (look_at), Perspective Projection, and Normal Matrix (M^-1)^T
- Hybrid Blinn-Phong + anime stepped cel-shading + rim light + exponential fog
- Procedural 2D checkerboard floor texture uploaded to GL_TEXTURE_2D
- Wavefront .obj mesh loading (assets/models/uni_tiger.obj, < 1 MB)
- Smooth AABB collisions, animated 3D avatar & NPCs, objective beacon, victory orbit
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
    radius: float = 3.1


STATIONS: tuple[Station, ...] = (
    Station(0, "Patio del Rumor", "[E] Difundir feriado de Keiko", -4.6, 1.8),
    Station(1, "PC del Lab — UNIBOT", "[E] Abrir UNIBOT (generar foto viral)", 5.0, -1.8),
    Station(2, "Puerta del Aula — Delegado", "[E] Hablar con el Delegado", 0.0, -8.5),
)


def _create_checker_texture() -> int:
    """Create a warm UNI courtyard stone tile texture with subtle border grout."""
    size = 128
    img = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            tile = ((x // 64) + (y // 64)) % 2
            border = (x % 64 < 3) or (y % 64 < 3)
            if border:
                img[y, x] = (145, 134, 120, 255)
            elif tile == 0:
                img[y, x] = (224, 214, 196, 255)
            else:
                img[y, x] = (202, 190, 170, 255)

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
) -> GLMesh:
    skin = (0.93, 0.77, 0.64)
    parts = [
        (*build_box_data(0.22, 0.62, 0.22, pants_color), (-0.15, 0.31, 0.0)),
        (*build_box_data(0.22, 0.62, 0.22, pants_color), (0.15, 0.31, 0.0)),
        (*build_box_data(0.58, 0.72, 0.34, shirt_color), (0.0, 0.98, 0.0)),
        (*build_box_data(0.18, 0.60, 0.18, shirt_color), (-0.40, 0.96, 0.0)),
        (*build_box_data(0.18, 0.60, 0.18, shirt_color), (0.40, 0.96, 0.0)),
        (*build_box_data(0.42, 0.42, 0.42, skin), (0.0, 1.56, 0.0)),
        (*build_box_data(0.46, 0.18, 0.46, hair_color), (0.0, 1.78, -0.02)),
    ]
    if accent_color is not None:
        # Backpack or sash
        parts.append((*build_box_data(0.42, 0.50, 0.18, accent_color), (0.0, 1.00, 0.24)))
    v, idx = merge_mesh_parts(parts)
    return GLMesh(v, idx)


class Campus3DScene:
    """Walkable 3D Pabellón UNI courtyard hub."""

    def __init__(self, width: int, height: int, assets_root: Path | None = None) -> None:
        self.width = width
        self.height = height
        self.shader = ShaderProgram(TOON_3D_VERT, TOON_3D_FRAG)
        self.floor_tex = _create_checker_texture()

        # Player state in world coordinates (Right-Handed: -Z is forward into courtyard)
        self.player_x = 0.0
        self.player_z = 6.2
        self.player_yaw = 0.0  # radians: 0 looks toward -Z
        self.walk_phase = 0.0
        self.time_sec = 0.0
        self.keiko_ambush_timer = 0.0

        # Static obstacle AABBs: (min_x, max_x, min_z, max_z)
        self.colliders: list[tuple[float, float, float, float]] = [
            (-1.2, 1.2, -2.7, -0.3),  # Central Golden Tiger pedestal
            (4.1, 7.0, -3.1, -0.5),   # UNIBOT Lab desk
            (-6.5, -4.3, 1.2, 3.0),   # Rumor noticeboard & podium
        ]

        # Build meshes
        self.floor_mesh = GLMesh(*build_plane_data(20.0, 22.0, color=(1.0, 1.0, 1.0), uv_repeat=10.0))
        self.static_world_mesh = self._build_campus_architecture()
        self.unibot_screen_mesh = GLMesh(*build_box_data(1.15, 0.72, 0.08, color=(0.15, 0.92, 1.0)))
        self.beacon_mesh = GLMesh(*build_octahedron_data(0.42, color=(1.0, 0.86, 0.18)))
        self.confetti_mesh = GLMesh(*build_box_data(0.18, 0.18, 0.18, color=(1.0, 0.85, 0.2)))

        # Load Wavefront .obj Golden UNI Tiger statue (< 1 MB)
        obj_path = (assets_root or Path("assets")) / "models" / "uni_tiger.obj"
        if obj_path.exists():
            t_verts, t_idx = load_obj_file(obj_path, default_color=(0.98, 0.76, 0.20))
        else:
            t_verts, t_idx = parse_obj_text(build_uni_tiger_obj_text(), default_color=(0.98, 0.76, 0.20))
        self.tiger_mesh = GLMesh(t_verts, t_idx)

        # Articulated low-poly characters
        self.player_mesh = _build_humanoid_mesh(
            shirt_color=(0.56, 0.10, 0.18),  # UNI burgundy hoodie
            pants_color=(0.14, 0.18, 0.28),
            hair_color=(0.10, 0.08, 0.09),
            accent_color=(0.20, 0.26, 0.36),  # backpack
        )
        self.keiko_mesh = _build_humanoid_mesh(
            shirt_color=(0.96, 0.44, 0.10),  # signature vibrant orange blazer
            pants_color=(0.15, 0.15, 0.20),
            hair_color=(0.08, 0.07, 0.08),
            accent_color=(0.98, 0.82, 0.25),
        )
        self.delegate_mesh = _build_humanoid_mesh(
            shirt_color=(0.16, 0.36, 0.66),  # class delegate blue jacket
            pants_color=(0.20, 0.22, 0.25),
            hair_color=(0.16, 0.12, 0.10),
            accent_color=(0.92, 0.90, 0.82),  # clipboard
        )

    def _build_campus_architecture(self) -> GLMesh:
        cream = (0.91, 0.87, 0.79)
        maroon = (0.54, 0.11, 0.18)  # UNI burgundy
        trim = (0.76, 0.62, 0.42)
        dark_wood = (0.34, 0.22, 0.14)
        slate = (0.14, 0.25, 0.18)   # blackboard green
        desk_gray = (0.28, 0.30, 0.35)

        parts: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []

        # Perimeter walls (open sky above)
        parts.append((*build_box_data(20.0, 4.6, 0.6, cream), (0.0, 2.3, -10.8)))   # North (classroom wall)
        parts.append((*build_box_data(20.0, 3.2, 0.6, cream), (0.0, 1.6, 9.8)))     # South wall
        parts.append((*build_box_data(0.6, 4.4, 21.0, cream), (-9.8, 2.2, -0.5)))   # West wall
        parts.append((*build_box_data(0.6, 4.4, 21.0, cream), (9.8, 2.2, -0.5)))    # East wall

        # UNI Burgundy architectural cornice bands
        parts.append((*build_box_data(20.2, 0.45, 0.8, maroon), (0.0, 4.65, -10.8)))
        parts.append((*build_box_data(0.8, 0.45, 21.2, maroon), (-9.8, 4.45, -0.5)))
        parts.append((*build_box_data(0.8, 0.45, 21.2, maroon), (9.8, 4.45, -0.5)))

        # Colonnade pillars along East & West sides
        for z in (-7.0, -3.0, 1.0, 5.0):
            for x in (-8.3, 8.3):
                parts.append((*build_cylinder_data(0.32, 4.2, 10, cream), (x, 2.1, z)))
                parts.append((*build_box_data(0.85, 0.35, 0.85, maroon), (x, 0.18, z)))
                parts.append((*build_box_data(0.85, 0.32, 0.85, maroon), (x, 4.15, z)))

        # North Classroom Doorway ("AULA FINAL COMP. GRÁFICA") + Blackboard
        parts.append((*build_box_data(2.4, 3.0, 0.25, dark_wood), (0.0, 1.5, -10.42)))
        parts.append((*build_box_data(2.8, 0.35, 0.38, maroon), (0.0, 3.15, -10.35)))
        parts.append((*build_box_data(3.4, 1.7, 0.14, slate), (-4.4, 2.2, -10.42)))
        parts.append((*build_box_data(3.6, 0.14, 0.20, trim), (-4.4, 1.32, -10.38)))
        parts.append((*build_box_data(3.4, 1.7, 0.14, slate), (4.4, 2.2, -10.42)))
        parts.append((*build_box_data(3.6, 0.14, 0.20, trim), (4.4, 1.32, -10.38)))

        # Central Tiger Pedestal base
        parts.append((*build_box_data(2.2, 0.45, 2.2, maroon), (0.0, 0.225, -1.5)))
        parts.append((*build_box_data(1.6, 0.35, 1.6, trim), (0.0, 0.62, -1.5)))

        # Station 1 (West Patio): UNI Noticeboard & Megaphone Podium
        parts.append((*build_box_data(1.8, 2.1, 0.25, dark_wood), (-5.5, 1.4, 2.2)))
        parts.append((*build_box_data(1.5, 1.2, 0.30, (0.96, 0.92, 0.82)), (-5.5, 1.6, 2.22)))
        parts.append((*build_box_data(0.75, 1.05, 0.75, maroon), (-4.6, 0.52, 2.1)))

        # Station 2 (East Lab): UNIBOT Computer Desk & Tower
        parts.append((*build_box_data(2.4, 0.14, 1.3, dark_wood), (5.5, 0.92, -1.8)))
        parts.append((*build_box_data(0.14, 0.92, 1.2, desk_gray), (4.4, 0.46, -1.8)))
        parts.append((*build_box_data(0.14, 0.92, 1.2, desk_gray), (6.6, 0.46, -1.8)))
        parts.append((*build_box_data(1.30, 0.86, 0.18, desk_gray), (5.5, 1.48, -2.05)))
        parts.append((*build_box_data(0.38, 0.62, 0.62, (0.18, 0.20, 0.26)), (6.35, 1.30, -1.85)))

        # Decorative UNI planters with greenery
        for x, z in ((-7.2, 7.4), (7.2, 7.4), (-7.2, -8.8), (7.2, -8.8)):
            parts.append((*build_box_data(1.2, 0.65, 1.2, maroon), (x, 0.32, z)))
            parts.append((*build_box_data(0.95, 0.75, 0.95, (0.20, 0.56, 0.26)), (x, 0.95, z)))

        v, idx = merge_mesh_parts(parts)
        return GLMesh(v, idx)

    def reset_player(self) -> None:
        self.player_x = 0.0
        self.player_z = 6.2
        self.player_yaw = 0.0
        self.walk_phase = 0.0
        self.keiko_ambush_timer = 0.0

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
        """Return (relative_angle_rad, distance_m) toward active station for HUD compass."""
        st = self.active_station(game_state)
        if st is None:
            return None
        dx = st.x - self.player_x
        dz = st.z - self.player_z
        dist = math.hypot(dx, dz)
        # Forward vector is (-sin(yaw), -cos(yaw)); right is (cos(yaw), -sin(yaw))
        fwd_x, fwd_z = -math.sin(self.player_yaw), -math.cos(self.player_yaw)
        right_x, right_z = math.cos(self.player_yaw), -math.sin(self.player_yaw)
        dot_f = dx * fwd_x + dz * fwd_z
        dot_r = dx * right_x + dz * right_z
        rel_angle = math.atan2(dot_r, dot_f)
        return rel_angle, dist

    def _blocked(self, x: float, z: float, margin: float = 0.45) -> bool:
        if x < -8.8 or x > 8.8 or z < -9.8 or z > 8.6:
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

        # Warm Lima sunset / campus daylight sky
        if game_state.status == GameStatus.VICTORY:
            glClearColor(0.16, 0.24, 0.42, 1.0)
            fog_col = (0.16, 0.24, 0.42)
        else:
            glClearColor(0.56, 0.76, 0.94, 1.0)
            fog_col = (0.64, 0.78, 0.90)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Camera setup (3rd-person over shoulder during play; epic orbit on Title/Victory)
        if game_state.status in (GameStatus.TITLE, GameStatus.VICTORY):
            ang = self.time_sec * (0.75 if game_state.status == GameStatus.VICTORY else 0.35)
            radius = 5.4 if game_state.status == GameStatus.VICTORY else 8.8
            cam_pos = (math.sin(ang) * radius, 3.2, -1.5 + math.cos(ang) * radius)
            cam_target = (0.0, 1.6, -1.5)
        else:
            fwd_x, fwd_z = -math.sin(self.player_yaw), -math.cos(self.player_yaw)
            cam_pos = (
                self.player_x - fwd_x * 4.2,
                2.85,
                self.player_z - fwd_z * 4.2,
            )
            cam_target = (
                self.player_x + fwd_x * 4.0,
                1.45,
                self.player_z + fwd_z * 4.0,
            )

        view = look_at(cam_pos, cam_target, (0.0, 1.0, 0.0))
        proj = perspective(58.0, self.width / float(self.height), 0.1, 80.0)

        self.shader.use()
        self.shader.set_mat4("u_view", view)
        self.shader.set_mat4("u_proj", proj)
        self.shader.set_vec3("u_cam_pos", *cam_pos)
        self.shader.set_vec3("u_sun_dir", -0.45, -0.82, -0.35)
        self.shader.set_vec3("u_fog_color", *fog_col)
        self.shader.set_float("u_fog_density", 0.022)

        # Dynamic point light: pulses cyan at UNIBOT PC or golden at Tiger statue on Victory
        if game_state.status == GameStatus.VICTORY:
            self.shader.set_vec3("u_point_pos", 0.0, 3.2, -1.5)
            self.shader.set_vec3("u_point_color", 1.0, 0.85, 0.25)
        else:
            pulse = 0.85 + 0.15 * math.sin(self.time_sec * 4.0)
            self.shader.set_vec3("u_point_pos", 5.4, 2.0, -1.6)
            self.shader.set_vec3("u_point_color", 0.15 * pulse, 0.85 * pulse, 1.0 * pulse)

        # Textured tiled courtyard floor
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.floor_tex)
        self.shader.set_int("u_tex", 0)
        self._draw_mesh(self.floor_mesh, translate(0.0, 0.0, -0.5), use_tex=True)

        # Static UNI architecture
        self._draw_mesh(self.static_world_mesh, translate(0.0, 0.0, 0.0))

        # Glowing UNIBOT monitor screen
        glow = 0.78 + 0.20 * math.sin(self.time_sec * 5.0)
        self._draw_mesh(
            self.unibot_screen_mesh,
            translate(5.5, 1.48, -1.94),
            tint=(0.35, glow, 1.0),
            emissive=0.85,
        )

        # Central Wavefront .obj Golden UNI Tiger statue (grows brighter per collected tiger!)
        tigers_n = game_state.tigers_collected
        tiger_spin = self.time_sec * (1.8 if game_state.status == GameStatus.VICTORY else 0.7)
        tiger_bob = 0.06 * math.sin(self.time_sec * 2.5)
        tiger_model = (
            translate(0.0, 0.82 + tiger_bob, -1.5)
            @ rotate_y(tiger_spin)
            @ scale(1.05, 1.05, 1.05)
        )
        emissive_tiger = 0.12 + 0.22 * tigers_n
        self._draw_mesh(self.tiger_mesh, tiger_model, emissive=emissive_tiger)

        # Player avatar (Cachimbo UNI)
        bob = abs(math.sin(self.walk_phase)) * 0.08
        player_model = translate(self.player_x, bob, self.player_z) @ rotate_y(self.player_yaw)
        self._draw_mesh(self.player_mesh, player_model)

        # NPC 1: Keiko (appears near Patio del Rumor; faces player)
        if not game_state.tigers[0]:
            k_ang = math.atan2(self.player_x - (-5.4), self.player_z - 0.6)
            k_bob = 0.04 * math.sin(self.time_sec * 3.0)
            self._draw_mesh(self.keiko_mesh, translate(-5.4, k_bob, 0.6) @ rotate_y(k_ang))

        # NPC 3: El Delegado guarding the exam room door
        d_ang = math.atan2(self.player_x - 0.0, self.player_z - (-9.1))
        d_bob = 0.03 * math.sin(self.time_sec * 2.4 + 1.0)
        self._draw_mesh(self.delegate_mesh, translate(0.0, d_bob, -9.1) @ rotate_y(d_ang))

        # Spinning golden objective beacon over the current active station
        st = self.active_station(game_state)
        if st is not None and game_state.status == GameStatus.PLAYING:
            b_y = 2.9 + 0.25 * math.sin(self.time_sec * 4.2)
            beacon_mat = translate(st.x, b_y, st.z) @ rotate_y(self.time_sec * 2.4)
            self._draw_mesh(self.beacon_mesh, beacon_mat, emissive=0.75)

        # Victory celebration 3D floating golden confetti around Tiger statue
        if game_state.status == GameStatus.VICTORY:
            colors = [(1.0, 0.85, 0.18), (0.95, 0.25, 0.30), (0.20, 0.90, 1.0), (0.35, 0.95, 0.45)]
            for i in range(20):
                a = self.time_sec * 1.4 + i * (2.0 * math.pi / 20.0)
                r = 1.8 + (i % 4) * 0.65
                y = ((self.time_sec * 1.1 + i * 0.45) % 4.4) + 0.4
                cm = translate(math.cos(a) * r, y, -1.5 + math.sin(a) * r) @ rotate_y(a * 2.0)
                self._draw_mesh(self.confetti_mesh, cm, tint=colors[i % len(colors)], emissive=0.8)

    def delete(self) -> None:
        for m in (
            self.floor_mesh,
            self.static_world_mesh,
            self.unibot_screen_mesh,
            self.beacon_mesh,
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
