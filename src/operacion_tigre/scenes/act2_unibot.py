"""Act 2: UNIBOT AI Studio — Prompt viral + Micro-Arcade Anti-Fact-Checker defense.

Phase 1 ("PROMPT"): Pick the 3 iconic Peruvian viral prompt pieces (Zancudo XXL +
Ola del Fenómeno del Niño en Av. Túpac Amaru + Banner EN VIVO PUERTA 3 UNI).
Phase 2 ("RENDER"): Defend the UNIBOT rendering progress bar from Anti-Fake drones
using Left/Right (or A/D) and Space to shoot pixel-packets until 100%!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.game_state import GameState, GameStatus


@dataclass
class Drone:
    x: float  # normalized 0.0 .. 1.0 inside arena
    y: float  # normalized 0.0 .. 1.0 (top to bottom)
    speed: float
    label: str


@dataclass
class Bullet:
    x: float
    y: float
    speed: float = 1.45


class UnibotLogic:
    """Deterministic logic for Act 2 (Prompt builder + Anti-Fake arcade)."""

    PROMPTS: tuple[dict, ...] = (
        {
            "question": "PASO 1/3 — ¿Qué le pasó al profe de Computación Gráfica antes del examen?",
            "options": (
                "Le picó un zancudo gigante XXL en plena clase y fue al hospital",
                "Se quedó dormido viendo películas en su casa",
                "Se le acabó la tinta del plumón de pizarra",
            ),
            "correct_index": 0,
        },
        {
            "question": "PASO 2/3 — ¿Qué pasó cuando el profe llegó al hospital?",
            "options": (
                "Lo atendieron en 5 minutos y regresó corriendo",
                "¡El Fenómeno del Niño generó una ola gigante y se lo llevó!",
                "Le recetaron una pastilla y ya está en la puerta",
            ),
            "correct_index": 1,
        },
        {
            "question": "PASO 3/3 — ¿Qué sello vuelve la foto de UNIBOT 100% creíble en WhatsApp?",
            "options": (
                "Marca de agua 'Hecho en Paint 98'",
                "Texto pequeño 'Imagen ilustrativa'",
                "Banner rojo: 'URGENTE EN VIVO — OLA DEL NIÑO EN HOSPITAL (4K REAL)'",
            ),
            "correct_index": 2,
        },
    )

    DRONE_LABELS: tuple[str, ...] = ("FAKE!", "ES IA!", "SIN OLA", "VERIFICAR")

    def __init__(self, game_state: GameState) -> None:
        self.game_state = game_state
        self.phase = "PROMPT"  # "PROMPT" -> "RENDER" -> done
        self.prompt_step = 0
        self.progress = 0.0  # 0 .. 100
        self.turret_x = 0.5
        self.drones: list[Drone] = []
        self.bullets: list[Bullet] = []
        self.spawn_timer = 0.7
        self.fire_cooldown = 0.0
        self.spawn_seq = 0
        self.finished = False
        self.won = False
        self.status_msg = "Construye el prompt viral perfecto en UNIBOT."
        self.last_hit_flag = False
        self.last_kill_flag = False

    def choose_prompt_option(self, index: int) -> dict:
        if self.phase != "PROMPT" or self.finished:
            return {"correct": False}
        spec = self.PROMPTS[self.prompt_step]
        if index == spec["correct_index"]:
            self.prompt_step += 1
            if self.prompt_step >= len(self.PROMPTS):
                self.phase = "RENDER"
                self.status_msg = "¡RENDERIZANDO! Mueve [A/D] y dispara [ESPACIO] a los Anti-Fake."
            else:
                self.status_msg = "¡Buenazo! Siguiente parámetro del prompt viral..."
            return {"correct": True}

        self.game_state.apply_damage(12)
        self.status_msg = "¡Eso no convence a nadie! (-12 HP Chamuyo). Intenta de nuevo."
        if self.game_state.status == GameStatus.DEFEAT:
            self.finished = True
            self.won = False
        return {"correct": False}

    def update(self, dt: float, move_dir: float = 0.0, fire: bool = False) -> None:
        self.last_hit_flag = False
        self.last_kill_flag = False
        if self.finished or self.phase != "RENDER":
            return

        # Move firewall turret
        self.turret_x = max(0.08, min(0.92, self.turret_x + move_dir * 0.85 * dt))

        # Fire bullets
        self.fire_cooldown = max(0.0, self.fire_cooldown - dt)
        if fire and self.fire_cooldown <= 0.0:
            self.bullets.append(Bullet(x=self.turret_x, y=0.84))
            self.fire_cooldown = 0.18

        # Base render progress (~6.2% / sec -> ~16s max, faster with drone kills)
        self.progress = min(100.0, self.progress + 6.4 * dt)

        # Spawn Anti-Fake drones deterministically across lanes
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0:
            lanes = (0.50, 0.22, 0.78, 0.36, 0.64)
            lx = lanes[self.spawn_seq % len(lanes)]
            lbl = self.DRONE_LABELS[self.spawn_seq % len(self.DRONE_LABELS)]
            self.drones.append(Drone(x=lx, y=0.06, speed=0.28 + (self.spawn_seq % 3) * 0.04, label=lbl))
            self.spawn_seq += 1
            self.spawn_timer = 1.05

        # Update bullets
        for b in self.bullets:
            b.y -= b.speed * dt
        self.bullets = [b for b in self.bullets if b.y > -0.05]

        # Update drones & bullet collisions
        remaining_drones: list[Drone] = []
        for d in self.drones:
            d.y += d.speed * dt
            hit_bullet = None
            for b in self.bullets:
                if abs(b.x - d.x) < 0.09 and abs(b.y - d.y) < 0.08:
                    hit_bullet = b
                    break
            if hit_bullet is not None:
                self.bullets.remove(hit_bullet)
                self.progress = min(100.0, self.progress + 4.5)
                self.last_kill_flag = True
                continue

            if d.y >= 0.86:
                # Reached firewall bottom: damage player if near turret or leaked!
                self.game_state.apply_damage(10)
                self.last_hit_flag = True
                self.status_msg = "¡Un verificador Anti-Fake filtró el render! (-10 HP)"
                if self.game_state.status == GameStatus.DEFEAT:
                    self.finished = True
                    self.won = False
                continue

            remaining_drones.append(d)
        self.drones = remaining_drones

        if self.progress >= 100.0 and not self.finished:
            self.finished = True
            self.won = True
            self.status_msg = "¡FOTO VIRAL 100% EXPORTADA! ¡2do TIGRE CONSEGUIDO!"


class Act2UnibotScene:
    """UNIBOT Cyber-Terminal visual & input controller."""

    def __init__(self, width: int, height: int, game_state: GameState, audio: RetroAudio) -> None:
        self.width = width
        self.height = height
        self.logic = UnibotLogic(game_state)
        self.audio = audio
        self.time_sec = 0.0
        self.shake_timer = 0.0
        self.selected_opt = 0
        self.option_rects: list[pygame.Rect] = []
        self.exit_delay = 0.0
        self.ready_to_exit = False

        self.font_xl = pygame.font.SysFont("monospace", 30, bold=True)
        self.font_md = pygame.font.SysFont("monospace", 21, bold=True)
        self.font_sm = pygame.font.SysFont("monospace", 17, bold=True)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.logic.finished:
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                self.ready_to_exit = True
            return

        if self.logic.phase == "PROMPT":
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_1, pygame.K_KP1):
                    self._pick_prompt(0)
                elif event.key in (pygame.K_2, pygame.K_KP2):
                    self._pick_prompt(1)
                elif event.key in (pygame.K_3, pygame.K_KP3):
                    self._pick_prompt(2)
                elif event.key in (pygame.K_UP, pygame.K_w):
                    self.selected_opt = (self.selected_opt - 1) % 3
                    self.audio.play("blip")
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    self.selected_opt = (self.selected_opt + 1) % 3
                    self.audio.play("blip")
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_e):
                    self._pick_prompt(self.selected_opt)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for i, r in enumerate(self.option_rects):
                    if r.collidepoint(event.pos):
                        self.selected_opt = i
                        self._pick_prompt(i)
                        break

    def _pick_prompt(self, idx: int) -> None:
        res = self.logic.choose_prompt_option(idx)
        if res["correct"]:
            self.audio.play("confirm")
            self.selected_opt = 0
        else:
            self.audio.play("hurt")
            self.shake_timer = 0.25
        if self.logic.finished and not self.logic.won:
            self.audio.play("gameover")
            self.exit_delay = 1.5

    def update(self, dt: float) -> None:
        self.time_sec += dt
        self.shake_timer = max(0.0, self.shake_timer - dt)

        if self.logic.finished:
            self.exit_delay -= dt
            if self.exit_delay <= 0.0:
                self.ready_to_exit = True
            return

        if self.logic.phase == "RENDER":
            keys = pygame.key.get_pressed()
            move_dir = 0.0
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                move_dir -= 1.0
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                move_dir += 1.0
            fire = bool(keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w] or pygame.mouse.get_pressed()[0])
            prev_bullets = len(self.logic.bullets)
            self.logic.update(dt, move_dir=move_dir, fire=fire)
            if len(self.logic.bullets) > prev_bullets:
                self.audio.play("shoot")
            if self.logic.last_kill_flag:
                self.audio.play("hit")
            if self.logic.last_hit_flag:
                self.audio.play("hurt")
                self.shake_timer = 0.22
            if self.logic.finished:
                self.exit_delay = 1.6
                self.audio.play("tiger" if self.logic.won else "gameover")

    def _draw_viral_preview(self, surf: pygame.Surface, rect: pygame.Rect) -> None:
        """Draws the live procedural UNIBOT viral image as the user unlocks each prompt part."""
        pygame.draw.rect(surf, (10, 20, 36), rect)
        pygame.draw.rect(surf, (45, 220, 255), rect, 3)

        # Sky & UNI entrance arch silhouette
        pygame.draw.rect(surf, (24, 42, 74), (rect.x + 6, rect.y + 6, rect.w - 12, rect.h - 12))
        arch_x = rect.x + rect.w // 2
        arch_y = rect.y + rect.h - 46
        pygame.draw.rect(surf, (135, 34, 48), (arch_x - 110, arch_y - 95, 24, 95))
        pygame.draw.rect(surf, (135, 34, 48), (arch_x + 86, arch_y - 95, 24, 95))
        pygame.draw.rect(surf, (150, 38, 54), (arch_x - 124, arch_y - 122, 248, 30))
        uni_t = self.font_sm.render("HOSPITAL UNI (+)", True, (250, 236, 195))
        surf.blit(uni_t, (arch_x - uni_t.get_width() // 2, arch_y - 116))

        # Step 2 unlocked: Giant Fenómeno del Niño Wave!
        if self.logic.prompt_step >= 2 or self.logic.phase == "RENDER":
            wave_y = rect.y + rect.h - 115 + int(math.sin(self.time_sec * 5.0) * 8)
            pts = [(rect.x + 8, rect.bottom - 8)]
            for i in range(13):
                px = rect.x + 8 + int((rect.w - 16) * i / 12.0)
                py = wave_y + int(math.sin(self.time_sec * 6.0 + i * 0.9) * 16) - (26 if i in (4, 5, 6) else 0)
                pts.append((px, py))
            pts.append((rect.right - 8, rect.bottom - 8))
            pygame.draw.polygon(surf, (28, 145, 220), pts)
            pygame.draw.lines(surf, (215, 248, 255), False, pts[1:-1], 4)

        # Step 1 unlocked: Giant UNI Mosquito XXL!
        if self.logic.prompt_step >= 1 or self.logic.phase == "RENDER":
            mx = rect.x + rect.w // 2 + int(math.sin(self.time_sec * 4.5) * 18)
            my = rect.y + 112 + int(math.cos(self.time_sec * 7.0) * 10)
            # Buzzing wings
            flap = int(math.sin(self.time_sec * 35.0) * 18)
            pygame.draw.ellipse(surf, (210, 245, 255), (mx - 65, my - 46 + flap, 70, 24))
            pygame.draw.ellipse(surf, (210, 245, 255), (mx - 5, my - 46 - flap, 70, 24))
            # Body + striped abdomen + tiny UNI vest
            pygame.draw.ellipse(surf, (45, 45, 55), (mx - 44, my - 10, 88, 30))
            pygame.draw.rect(surf, (185, 38, 52), (mx - 16, my - 10, 32, 28))  # UNI vest!
            pygame.draw.circle(surf, (255, 60, 60), (mx + 42, my + 2), 10)     # glowing red eye
            pygame.draw.line(surf, (230, 230, 230), (mx + 50, my + 6), (mx + 86, my + 16), 3)  # proboscis

        # Step 3 unlocked: Red URGENTE EN VIVO news banner!
        if self.logic.prompt_step >= 3 or self.logic.phase == "RENDER":
            blink = int(self.time_sec * 4) % 2 == 0
            pygame.draw.rect(surf, (210, 24, 34), (rect.x + 8, rect.bottom - 44, rect.w - 16, 36))
            dot_col = (255, 255, 255) if blink else (255, 110, 110)
            pygame.draw.circle(surf, dot_col, (rect.x + 26, rect.bottom - 26), 6)
            banner = self.font_sm.render("EN VIVO • OLA DEL NIÑO SE LLEVÓ AL PROFE", True, (255, 255, 255))
            surf.blit(banner, (rect.x + 40, rect.bottom - 35))

        # Caption
        cap = self.font_sm.render("VISTA PREVIA — UNIBOT DIFFUSION 4K", True, (110, 235, 255))
        surf.blit(cap, (rect.x + 12, rect.y + 10))

    def render(self, surf: pygame.Surface) -> None:
        surf.fill((10, 18, 30))
        ox = int(math.sin(self.time_sec * 50) * 7) if self.shake_timer > 0 else 0
        oy = int(math.cos(self.time_sec * 44) * 5) if self.shake_timer > 0 else 0

        # Window Chrome
        win = pygame.Rect(28 + ox, 22 + oy, self.width - 56, self.height - 44)
        pygame.draw.rect(surf, (16, 28, 46), win)
        pygame.draw.rect(surf, (45, 225, 255), win, 4)
        pygame.draw.rect(surf, (22, 68, 98), (win.x, win.y, win.w, 46))
        title = self.font_md.render(
            "ACTO 2/3 • UNIBOT AI STUDIO v4.20 — LABORATORIO DE CÓMPUTO UNI",
            True,
            (225, 252, 255),
        )
        surf.blit(title, (win.x + 18, win.y + 11))

        # Status & HP strip
        hp_txt = self.font_md.render(
            f"CHAMUYO HP: {self.logic.game_state.chamuyo_hp}/100  |  {self.logic.status_msg}",
            True,
            (255, 224, 110),
        )
        surf.blit(hp_txt, (win.x + 20, win.y + 60))

        # Right side: Live viral photo preview
        preview_rect = pygame.Rect(win.right - 470, win.y + 102, 444, 340)
        self._draw_viral_preview(surf, preview_rect)

        # Progress bar below preview
        pbar = pygame.Rect(preview_rect.x, preview_rect.bottom + 24, preview_rect.w, 34)
        pygame.draw.rect(surf, (12, 22, 36), pbar)
        pygame.draw.rect(surf, (65, 235, 255), pbar, 3)
        fill_w = int((pbar.w - 8) * (self.logic.progress / 100.0))
        if fill_w > 0:
            pygame.draw.rect(surf, (40, 235, 165), (pbar.x + 4, pbar.y + 4, fill_w, pbar.h - 8))
        ptxt = self.font_md.render(f"EXPORTACIÓN VIRAL: {int(self.logic.progress)}%", True, (240, 255, 255))
        surf.blit(ptxt, (pbar.x + 95, pbar.y + 6))

        # Left side: PROMPT builder OR RENDER arcade arena
        left_rect = pygame.Rect(win.x + 24, win.y + 102, win.w - 524, 526)
        pygame.draw.rect(surf, (12, 22, 38), left_rect)
        pygame.draw.rect(surf, (45, 200, 240), left_rect, 3)

        if self.logic.phase == "PROMPT":
            spec = self.logic.PROMPTS[self.logic.prompt_step]
            q_surf = self.font_md.render(spec["question"], True, (140, 245, 255))
            surf.blit(q_surf, (left_rect.x + 18, left_rect.y + 24))

            hint = self.font_sm.render(
                "Elige con [1] [2] [3], flechas + ENTER o clic:", True, (180, 210, 230)
            )
            surf.blit(hint, (left_rect.x + 18, left_rect.y + 64))

            self.option_rects = []
            for i, opt in enumerate(spec["options"]):
                orect = pygame.Rect(left_rect.x + 20, left_rect.y + 115 + i * 110, left_rect.w - 40, 86)
                self.option_rects.append(orect)
                sel = i == self.selected_opt
                pygame.draw.rect(surf, (30, 95, 130) if sel else (20, 42, 68), orect)
                pygame.draw.rect(surf, (110, 255, 255) if sel else (55, 145, 185), orect, 3)
                txt = self.font_md.render(f"[{i + 1}] {opt}", True, (245, 255, 255))
                surf.blit(txt, (orect.x + 16, orect.y + 30))
        else:
            # RENDER Arcade Defense Arena
            hdr = self.font_sm.render(
                "FIREWALL ANTI-VERIFICADORES • Mueve [A/D] o [←/→] • Dispara [ESPACIO]",
                True,
                (120, 250, 210),
            )
            surf.blit(hdr, (left_rect.x + 16, left_rect.y + 12))

            # Draw grid lines
            for gy in range(left_rect.y + 52, left_rect.bottom - 10, 48):
                pygame.draw.line(surf, (20, 44, 68), (left_rect.x + 4, gy), (left_rect.right - 4, gy), 1)

            # Draw Anti-Fake drones
            for d in self.logic.drones:
                dx = int(left_rect.x + 20 + d.x * (left_rect.w - 40))
                dy = int(left_rect.y + 44 + d.y * (left_rect.h - 70))
                drect = pygame.Rect(dx - 46, dy - 18, 92, 36)
                pygame.draw.rect(surf, (215, 48, 62), drect, border_radius=6)
                pygame.draw.rect(surf, (255, 210, 210), drect, 2, border_radius=6)
                lbl = self.font_sm.render(d.label, True, (255, 255, 255))
                surf.blit(lbl, (dx - lbl.get_width() // 2, dy - 9))

            # Draw cyan pixel-packets (bullets)
            for b in self.logic.bullets:
                bx = int(left_rect.x + 20 + b.x * (left_rect.w - 40))
                by = int(left_rect.y + 44 + b.y * (left_rect.h - 70))
                pygame.draw.rect(surf, (95, 255, 240), (bx - 5, by - 14, 10, 24))

            # Draw UNIBOT Firewall Turret
            tx = int(left_rect.x + 20 + self.logic.turret_x * (left_rect.w - 40))
            ty = left_rect.bottom - 38
            pygame.draw.polygon(
                surf, (60, 240, 255), [(tx, ty - 26), (tx - 34, ty + 16), (tx + 34, ty + 16)]
            )
            pygame.draw.rect(surf, (240, 255, 255), (tx - 16, ty + 4, 32, 10))
