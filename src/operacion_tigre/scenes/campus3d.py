"""3D UNI Classroom Hub Scene rendered with OpenGL 4.6 Core (PBR or toon + PCSS shadows + HDR post).

Showcases Weeks 9-12 graphics concepts:
- Model, View (look_at), Perspective Projection, and Normal Matrix (M^-1)^T
- Cook-Torrance PBR with baked Cycles lightmaps and IBL, or hybrid Blinn-Phong cel-shading (T key)
- Classroom loaded from a Blender-baked glTF binary (assets/scenes/classroom.glb)
- Wavefront .obj mesh loading (assets/models/uni_tiger.obj, < 1 MB)
- 12 animated student NPCs that react dynamically as the 3 Tigers spread,
  plus Keiko, El Delegado, UNIBOT workstation, and victory celebration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
from OpenGL.GL import GL_CULL_FACE, GL_DEPTH_TEST, glEnable

from operacion_tigre.engine.baked_scene import BakedScene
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
    build_uni_tiger_obj_text,
    load_obj_file,
    parse_obj_text,
)
from operacion_tigre.engine.particles import MODE_CONFETTI, MODE_OFF, MODE_SPARKS, GpuParticles
from operacion_tigre.engine.postfx import HdrPipeline
from operacion_tigre.engine.shader import (
    TOON_3D_FRAG,
    TOON_3D_VERT,
    FrameUniforms,
    ShaderProgram,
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
        root = assets_root or Path("assets")
        self.baked = BakedScene(root / "scenes", root / "textures")
        probe = root / "scenes" / "classroom_probe.png"
        self.env = EnvironmentLighting(probe) if probe.exists() else None
        self.shading_mode = 0 if self.env else 1
        self.point_lights = PointLights()
        self._program = self.shader
        self._shadow_pass = False
        self._particle_clock = 0.0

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

        sun_dir = self.baked.sun_dir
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
                self.baked.sun_color,
                self.env.sh9 if self.env else None,
            )
        )
        showcase = PointLight((0.6, 2.4, -3.1), (1.0, 0.84, 0.62), 3.0 + 2.0 * game_state.tigers_collected, 3.2)
        self.point_lights.update([*self.baked.points, PointLight(point_pos, point_col, 14.0, 8.0), showcase])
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

        self.hdr.end(self.shadow.depth_tex, self.time_sec, output_srgb=self.shading_mode == 0)

    def toggle_shading(self) -> None:
        self.shading_mode = 1 - self.shading_mode if self.env else 1

    def _draw_scene(self, game_state: GameState) -> None:
        self.baked.draw(self._program, self._shadow_pass, self.shading_mode == 1)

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
        tiger_spin = self.time_sec * (1.2 if game_state.status == GameStatus.VICTORY else 0.35)
        tiger_model = translate(0.0, 0.88, -4.2) @ rotate_y(tiger_spin) @ scale(1.2, 1.2, 1.2)
        self._program.set_float("u_metallic", 1.0)
        self._program.set_float("u_roughness", 0.42)
        self._draw_mesh(self.tiger_mesh, tiger_model, emissive=0.05 * tigers_n)
        self._program.set_float("u_metallic", 0.0)
        self._program.set_float("u_roughness", 0.6)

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
            self.unibot_screen_mesh,
            self.beacon_mesh,
            self.station_ring_mesh,
            self.tiger_mesh,
            self.player_mesh,
            self.keiko_mesh,
            self.delegate_mesh,
            *self.seated_student_meshes,
            *self.standing_student_meshes,
        ):
            m.delete()
        self.baked.delete()
        self.shader.delete()
        self.frame.delete()
        self.point_lights.delete()
        if self.env:
            self.env.delete()
        self.shadow.delete()
        self.hdr.delete()
        self.particles.delete()
