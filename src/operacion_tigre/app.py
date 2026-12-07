"""Main Unified OpenGL 4.6 Core Application for Operación Tigre: Final de Gráfica.

Single SDL/OpenGL window combining:
- 3D UNI Campus Hub (Toon + Blinn-Phong + .obj Golden Tiger + Procedural Texture)
- 2D Mini-Games rendered to pygame.Surface and composited through GLSL Post-FX shaders
  (Game Boy DMG LCD, UNIBOT Cyber CRT, Anime Menacing Vignette + shader transitions)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pygame
from OpenGL.GL import (
    GL_DEBUG_OUTPUT,
    GL_DEBUG_OUTPUT_SYNCHRONOUS,
    GL_DEBUG_SEVERITY_HIGH,
    GL_DEBUG_SEVERITY_MEDIUM,
    GL_MAJOR_VERSION,
    GL_MINOR_VERSION,
    GL_NO_ERROR,
    GL_RENDERER,
    GL_VERSION,
    GLDEBUGPROC,
    glDebugMessageCallback,
    glEnable,
    glFinish,
    glGetError,
    glGetIntegerv,
    glGetString,
    glViewport,
)

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.engine.overlay2d import (
    FX_ANIME_MENACING,
    FX_CLEAN,
    FX_GAMEBOY,
    FX_UNIBOT_CRT,
    TRANS_ANIME_FLASH,
    TRANS_NONE,
    TRANS_POKEMON_BLINDS,
    Overlay2D,
)
from operacion_tigre.game_state import GameState, GameStatus
from operacion_tigre.scenes.act1_pokemon import Act1PokemonScene
from operacion_tigre.scenes.act2_unibot import Act2UnibotScene
from operacion_tigre.scenes.act3_duel import Act3DuelScene
from operacion_tigre.scenes.campus3d import Campus3DScene
from operacion_tigre.scenes.hud_screens import HudAndScreens

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "Operación Tigre: Final de Gráfica (UNI — PC5)"


def _find_assets_root() -> Path:
    candidates = [
        Path.cwd() / "assets",
        Path(__file__).resolve().parents[2] / "assets",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def _init_opengl_window(width: int, height: int) -> pygame.Surface:
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 4)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 6)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_DEBUG_FLAG)
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
    try:
        screen = pygame.display.set_mode((width, height), pygame.DOUBLEBUF | pygame.OPENGL)
    except pygame.error as exc:
        raise RuntimeError(f"Se requiere OpenGL 4.6 Core: {exc}") from exc

    version = (glGetIntegerv(GL_MAJOR_VERSION), glGetIntegerv(GL_MINOR_VERSION))
    if version < (4, 6):
        raise RuntimeError(f"Se requiere OpenGL 4.6 Core, el driver ofrece {version[0]}.{version[1]}")

    pygame.display.set_caption(WINDOW_TITLE)
    glViewport(0, 0, width, height)
    return screen


def _install_debug_output() -> tuple[GLDEBUGPROC, list[str]]:
    errors: list[str] = []

    def on_message(source, msg_type, msg_id, severity, length, message, user_param) -> None:
        text = message[:length].decode("utf-8", errors="replace") if isinstance(message, bytes) else str(message)
        if severity in (GL_DEBUG_SEVERITY_HIGH, GL_DEBUG_SEVERITY_MEDIUM):
            errors.append(text)
            print(f"[GL DEBUG] {text}", file=sys.stderr)

    callback = GLDEBUGPROC(on_message)
    glEnable(GL_DEBUG_OUTPUT)
    glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS)
    glDebugMessageCallback(callback, None)
    return callback, errors


class OperacionTigreApp:
    """Top-level game controller coordinating 3D Campus, 2D Acts, shaders, and audio."""

    def __init__(self, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT, quality: str = "high") -> None:
        self.width = width
        self.height = height
        self.screen = _init_opengl_window(width, height)
        self._gl_debug_callback, self.gl_debug_errors = _install_debug_output()
        self.clock = pygame.time.Clock()
        self.audio = RetroAudio()
        self.game_state = GameState()

        self.campus = Campus3DScene(width, height, assets_root=_find_assets_root(), quality=quality)
        self.overlay = Overlay2D(width, height)
        self.hud = HudAndScreens(width, height)
        self.surface_2d = self.overlay.surface

        self.active_act: Act1PokemonScene | Act2UnibotScene | Act3DuelScene | None = None
        self.active_act_index: int | None = None
        self.paused = False
        self.running = True
        self.mouse_dragging = False
        self.time_sec = 0.0
        self.toast_text = ""
        self.toast_timer = 0.0

        # Shader transition state
        self.transition_mode = TRANS_NONE
        self.transition_timer = 0.0
        self.transition_duration = 0.55

    def _start_transition(self, mode: int, duration: float = 0.55) -> None:
        self.transition_mode = mode
        self.transition_duration = duration
        self.transition_timer = duration

    def _show_toast(self, text: str, duration: float = 4.2) -> None:
        self.toast_text = text
        self.toast_timer = duration

    def _restart_game(self) -> None:
        self.game_state.start_game()
        self.campus.reset_player()
        self.active_act = None
        self.active_act_index = None
        self.paused = False
        self.audio.play("confirm")
        self.audio.play_bgm("campus")
        self._show_toast("¡Misión iniciada! Sigue el rombo dorado al Mural del Salón (!).")

    def _launch_act(self, act_index: int) -> None:
        self.active_act_index = act_index
        if act_index == 0:
            self.active_act = Act1PokemonScene(self.width, self.height, self.game_state, self.audio)
            self._start_transition(TRANS_POKEMON_BLINDS, 0.65)
            self.audio.play("encounter")
            self.audio.play_bgm("pokemon")
        elif act_index == 1:
            self.active_act = Act2UnibotScene(self.width, self.height, self.game_state, self.audio)
            self._start_transition(TRANS_ANIME_FLASH, 0.45)
            self.audio.play("confirm")
            self.audio.play_bgm("unibot")
        elif act_index == 2:
            self.active_act = Act3DuelScene(self.width, self.height, self.game_state, self.audio)
            self._start_transition(TRANS_ANIME_FLASH, 0.50)
            self.audio.play("protesto")
            self.audio.play_bgm("duel")

    def _finish_active_act(self) -> None:
        if self.active_act is None or self.active_act_index is None:
            return
        idx = self.active_act_index
        won = self.active_act.logic.won
        self.active_act = None
        self.active_act_index = None
        self.audio.play_bgm("campus")

        if won:
            self.game_state.complete_tiger(idx)
            if idx == 0:
                self._show_toast("¡TIGRE 1/3! +25 HP. El rumor se enfría: corre a la PC (UNIBOT) →")
            elif idx == 1:
                self._show_toast("¡TIGRE 2/3! +25 HP. Sube al Estrado antes de que el rumor muera ↑")
            elif idx == 2:
                self._show_toast("¡TRES PERSONAS HACEN UN TIGRE! ¡EXAMEN CANCELADO!")
                self._start_transition(TRANS_ANIME_FLASH, 0.70)

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                self.audio.toggle_mute()
                continue

            if event.type == pygame.KEYDOWN and event.key == pygame.K_t:
                self.campus.toggle_shading()
                continue

            # Title screen
            if self.game_state.status == GameStatus.TITLE:
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_e):
                        self._restart_game()
                    elif event.key == pygame.K_ESCAPE:
                        self.running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._restart_game()
                continue

            # Victory / Defeat result screens
            if self.game_state.status in (GameStatus.VICTORY, GameStatus.DEFEAT):
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_r):
                        self._restart_game()
                    elif event.key in (pygame.K_ESCAPE, pygame.K_q):
                        self.running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._restart_game()
                continue

            # Pause menu handling
            if self.paused:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.paused = False
                    elif event.key == pygame.K_r:
                        self._restart_game()
                    elif event.key == pygame.K_q:
                        self.running = False
                continue

            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.paused = True
                self.mouse_dragging = False
                continue

            # Active 2D Act
            if self.active_act is not None:
                self.active_act.handle_event(event)
                continue

            # 3D Campus interaction & mouse drag camera rotation
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_e, pygame.K_SPACE, pygame.K_RETURN):
                st = self.campus.nearby_active_station(self.game_state)
                if st is not None:
                    self._launch_act(st.act_index)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                self.mouse_dragging = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button in (1, 3):
                self.mouse_dragging = False
            elif event.type == pygame.MOUSEMOTION and self.mouse_dragging:
                self.campus.apply_mouse_drag(event.rel[0])

    def update(self, dt: float) -> None:
        dt = min(dt, 0.05)
        self.time_sec += dt
        if self.transition_timer > 0.0:
            self.transition_timer = max(0.0, self.transition_timer - dt)
        if self.toast_timer > 0.0:
            self.toast_timer = max(0.0, self.toast_timer - dt)
            if self.toast_timer <= 0.0:
                self.toast_text = ""

        if self.paused:
            return

        if self.game_state.status == GameStatus.PLAYING:
            self.game_state.tick(dt)
            if self.active_act is None:
                self.game_state.cool_rumor(dt)
            if self.game_state.status == GameStatus.DEFEAT:
                self.active_act = None
                self.active_act_index = None
                self.audio.play("gameover")
                return

            if self.active_act is not None:
                self.active_act.update(dt)
                if self.active_act.ready_to_exit:
                    self._finish_active_act()
            else:
                self.campus.update(dt, pygame.key.get_pressed(), self.game_state)
        else:
            # Keep 3D camera orbiting on Title & Victory
            self.campus.time_sec += dt

    def render(self) -> None:
        t_prog = (
            self.transition_timer / self.transition_duration
            if self.transition_timer > 0.0
            else 0.0
        )
        t_mode = self.transition_mode if self.transition_timer > 0.0 else TRANS_NONE

        if self.active_act is not None and self.game_state.status == GameStatus.PLAYING:
            # Render active 2D Act into RGBA surface & present through its GLSL Post-FX shader
            self.active_act.render(self.surface_2d)
            if self.paused:
                self.hud.render_pause(self.surface_2d, self.audio.muted)
            fx_map = {0: FX_GAMEBOY, 1: FX_UNIBOT_CRT, 2: FX_ANIME_MENACING}
            fx_mode = fx_map.get(self.active_act_index or 0, FX_CLEAN)
            self.overlay.render(
                fx_mode=fx_mode,
                time_sec=self.time_sec,
                transition=t_prog,
                trans_type=t_mode,
            )
        else:
            # Render live 3D UNI Campus world first
            self.campus.render(self.game_state)

            # Compose crisp 2D HUD or screen overlay via alpha-blended OpenGL quad
            if self.game_state.status == GameStatus.TITLE:
                self.hud.render_title(self.surface_2d, self.time_sec)
            elif self.game_state.status in (GameStatus.VICTORY, GameStatus.DEFEAT):
                self.hud.render_result(self.surface_2d, self.game_state)
            else:
                self.hud.render_campus_hud(
                    self.surface_2d,
                    self.game_state,
                    self.campus.objective_guidance(self.game_state),
                    self.campus.nearby_active_station(self.game_state),
                    self.toast_text,
                    self.time_sec,
                )
                if self.paused:
                    self.hud.render_pause(self.surface_2d, self.audio.muted)

            self.overlay.render(
                fx_mode=FX_CLEAN,
                time_sec=self.time_sec,
                transition=t_prog,
                trans_type=t_mode,
            )

        pygame.display.flip()

    def run_smoke_test(self) -> int:
        """Render every scene in real OpenGL 4.6 Core and verify zero GL errors."""
        print(f"[SMOKE] {glGetString(GL_VERSION).decode()} | {glGetString(GL_RENDERER).decode()}")
        stages = [
            ("TITLE", lambda: None),
            ("CAMPUS_3D", lambda: self._restart_game()),
            ("ACT1_POKEMON", lambda: self._launch_act(0)),
            ("ACT2_UNIBOT", lambda: self._launch_act(1)),
            ("ACT3_DUEL", lambda: self._launch_act(2)),
            (
                "VICTORY_3D",
                lambda: (
                    setattr(self, "active_act", None),
                    setattr(self, "active_act_index", None),
                    self.game_state.complete_tiger(0),
                    self.game_state.complete_tiger(1),
                    self.game_state.complete_tiger(2),
                ),
            ),
        ]
        for name, setup in stages:
            setup()
            for _ in range(4):
                pygame.event.pump()
                self.update(1.0 / 60.0)
                self.render()
                err = glGetError()
                if err != GL_NO_ERROR or self.gl_debug_errors:
                    print(f"[SMOKE FAIL] OpenGL error 0x{err:X} in stage {name}", file=sys.stderr)
                    return 1
            print(f"[SMOKE OK] {name}")

        for _ in range(2):
            self.campus.toggle_shading()
            for _ in range(4):
                self.campus.render(self.game_state)
            if glGetError() != GL_NO_ERROR or self.gl_debug_errors:
                print(f"[SMOKE FAIL] shading mode {self.campus.shading_mode}", file=sys.stderr)
                return 1
            print(f"[SMOKE OK] SHADING_MODE {self.campus.shading_mode}")

        frames = 120
        hdr = self.campus.hdr
        initial_quality = hdr.quality
        for quality in ("high", "low"):
            hdr.set_quality(quality)
            self.campus.render(self.game_state)
            glFinish()
            start = time.perf_counter()
            for _ in range(frames):
                self.campus.render(self.game_state)
            glFinish()
            ms = (time.perf_counter() - start) * 1000.0 / frames
            print(f"[SMOKE OK] HUB_3D[{quality}] {ms:.2f} ms/frame ({1000.0 / ms:.0f} FPS)")
            hdr.timings = dict.fromkeys(hdr.timings, 0.0)
            hdr.profiled_frames = 0
            hdr.profile = True
            for _ in range(30):
                self.campus.render(self.game_state)
            hdr.profile = False
            passes = " ".join(f"{k}={v / hdr.profiled_frames:.2f}ms" for k, v in hdr.timings.items())
            print(f"[SMOKE] post[{quality}]: {passes}")
        hdr.set_quality(initial_quality)
        if self.gl_debug_errors:
            print("[SMOKE FAIL] KHR_debug errors during HUB_3D benchmark", file=sys.stderr)
            return 1
        return 0

    def run(self) -> int:
        try:
            while self.running:
                dt = self.clock.tick(60) / 1000.0
                self.handle_events()
                self.update(dt)
                self.render()
            return 0
        finally:
            self.close()

    def close(self) -> None:
        self.campus.delete()
        self.overlay.delete()
        pygame.quit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=WINDOW_TITLE)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Render all 3D and 2D stages in OpenGL 4.6 Core and exit with GL error check.",
    )
    parser.add_argument("--quality", choices=("high", "low"), default="high")
    args = parser.parse_args(argv)

    app = OperacionTigreApp(quality=args.quality)
    if args.smoke_test:
        try:
            return app.run_smoke_test()
        finally:
            app.close()
    return app.run()
