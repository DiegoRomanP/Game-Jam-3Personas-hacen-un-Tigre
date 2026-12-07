"""Act 2: UNIBOT AI Studio — Viral prompt builder + Micro-Arcade Anti-Fake defense.

Features:
- Auto-wrapped & fitted prompt cards (zero overlap with live preview panel)
- Detailed animated procedural preview of Hospital UNI (+), storm rain, giant UNI mosquito
  with jointed legs, multi-layer Fenómeno del Niño wave, and startled flying professor
- Particle explosions, glowing cyber turret shield, and crisp HUD during Render phase
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.game_state import shuffled_round, MAX_HP, GameState, GameStatus
from operacion_tigre.scenes.ui_text import draw_wrapped_text, render_fitted_text


@dataclass
class Drone:
    x: float  # normalized 0.0 .. 1.0 inside arena
    y: float  # normalized 0.0 .. 1.0 (top to bottom)
    speed: float
    label: str
    hp: int = 1


@dataclass
class Bullet:
    x: float
    y: float
    speed: float = 1.45


class UnibotLogic:
    """Deterministic logic for Act 2 (Prompt builder + Anti-Fake arcade)."""

    PROMPTS: tuple[dict, ...] = (
        {
            "question": "PASO 1/3 — ¿Qué le pasó al profe antes del examen?",
            "options": (
                "Le picó un zancudo gigante XXL en clase y fue al hospital",
                "Se quedó dormido viendo series en su casa",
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
            "question": "PASO 3/3 — ¿Qué sello hace 100% creíble la foto en WhatsApp?",
            "options": (
                "Marca de agua 'Hecho en Paint 98'",
                "Texto pequeño 'Imagen ilustrativa'",
                "Banner rojo: 'URGENTE EN VIVO — OLA DEL NIÑO EN HOSPITAL 4K'",
            ),
            "correct_index": 2,
        },
    )

    DRONE_LABELS: tuple[str, ...] = ("FAKE!", "ES IA!", "SIN OLA", "VERIFICAR")

    def __init__(self, game_state: GameState) -> None:
        self.game_state = game_state
        self.phase = "PROMPT"  # "PROMPT" -> "RENDER" -> done
        self.prompt_step = 0
        self.rounds = [shuffled_round(spec, game_state.rng) for spec in self.PROMPTS]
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
        self.last_kill_pos: tuple[float, float] | None = None

    def choose_prompt_option(self, index: int) -> dict:
        if self.phase != "PROMPT" or self.finished:
            return {"correct": False}
        spec = self.rounds[self.prompt_step]
        if index == spec["correct_index"]:
            self.prompt_step += 1
            if self.prompt_step >= len(self.PROMPTS):
                self.phase = "RENDER"
                self.status_msg = "¡RENDERIZANDO! Mueve [A/D] y dispara [ESPACIO] a los Anti-Fake."
            else:
                self.status_msg = "¡Buenazo! Siguiente parámetro del prompt viral..."
            return {"correct": True}

        self.game_state.apply_damage(20)
        self.status_msg = "¡Eso no convence a nadie! (-20 HP Chamuyo). Intenta de nuevo."
        if self.game_state.status == GameStatus.DEFEAT:
            self.finished = True
            self.won = False
        return {"correct": False}

    def update(self, dt: float, move_dir: float = 0.0, fire: bool = False) -> None:
        self.last_hit_flag = False
        self.last_kill_pos = None
        if self.finished or self.phase != "RENDER":
            return

        self.turret_x = max(0.08, min(0.92, self.turret_x + move_dir * 0.75 * dt))

        self.fire_cooldown = max(0.0, self.fire_cooldown - dt)
        if fire and self.fire_cooldown <= 0.0:
            self.bullets.append(Bullet(x=self.turret_x, y=0.84))
            self.fire_cooldown = 0.17

        self.progress = min(100.0, self.progress + 3.6 * dt)

        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0:
            rng = self.game_state.rng
            heat = self.progress / 100.0
            lbl = self.DRONE_LABELS[rng.randrange(len(self.DRONE_LABELS))]
            armored = heat > 0.35 and rng.random() < 0.3
            speed = 0.30 + 0.30 * heat + rng.uniform(0.0, 0.08)
            self.drones.append(Drone(x=rng.uniform(0.12, 0.88), y=0.06, speed=speed, label=lbl, hp=2 if armored else 1))
            self.spawn_seq += 1
            self.spawn_timer = max(0.42, 1.0 - 0.6 * heat)

        for b in self.bullets:
            b.y -= b.speed * dt
        self.bullets = [b for b in self.bullets if b.y > -0.05]

        remaining_drones: list[Drone] = []
        for d in self.drones:
            d.y += d.speed * dt
            hit_bullet = None
            for b in self.bullets:
                if abs(b.x - d.x) < 0.07 and abs(b.y - d.y) < 0.085:
                    hit_bullet = b
                    break
            if hit_bullet is not None:
                self.bullets.remove(hit_bullet)
                d.hp -= 1
                if d.hp > 0:
                    remaining_drones.append(d)
                    continue
                self.progress = min(100.0, self.progress + 2.0)
                self.last_kill_pos = (d.x, d.y)
                continue

            if d.y >= 0.86:
                self.game_state.apply_damage(9)
                self.last_hit_flag = True
                self.status_msg = "¡Un verificador Anti-Fake filtró el render! (-9 HP)"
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
        self.particles: list[list[float]] = []  # [nx, ny, vx, vy, life]
        self.exit_delay = 0.0
        self.ready_to_exit = False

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

        for p in self.particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] -= dt
        self.particles = [p for p in self.particles if p[4] > 0]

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
            fire = bool(
                keys[pygame.K_SPACE]
                or keys[pygame.K_UP]
                or keys[pygame.K_w]
                or pygame.mouse.get_pressed()[0]
            )
            prev_bullets = len(self.logic.bullets)
            self.logic.update(dt, move_dir=move_dir, fire=fire)
            if len(self.logic.bullets) > prev_bullets:
                self.audio.play("shoot")
            if self.logic.last_kill_pos is not None:
                self.audio.play("hit")
                kx, ky = self.logic.last_kill_pos
                for i in range(10):
                    a = i * (2.0 * math.pi / 10.0)
                    self.particles.append([kx, ky, math.cos(a) * 0.45, math.sin(a) * 0.45, 0.35])
            if self.logic.last_hit_flag:
                self.audio.play("hurt")
                self.shake_timer = 0.24
            if self.logic.finished:
                self.exit_delay = 1.6
                self.audio.play("tiger" if self.logic.won else "gameover")

    def _draw_viral_preview(self, surf: pygame.Surface, rect: pygame.Rect) -> None:
        """Detailed animated UNIBOT illustration: Hospital UNI + Storm + Mosquito + Niño Wave + Prof."""
        pygame.draw.rect(surf, (10, 20, 38), rect)
        inner = rect.inflate(-8, -8)
        # Stormy dusk gradient sky
        pygame.draw.rect(surf, (18, 34, 66), inner)
        pygame.draw.rect(surf, (28, 52, 92), (inner.x, inner.y + inner.h // 2, inner.w, inner.h // 2))

        # Storm clouds + animated rain streaks when wave unlocked
        for cx, cy in ((inner.x + 75, inner.y + 56), (inner.x + 210, inner.y + 48), (inner.x + 355, inner.y + 60)):
            pygame.draw.ellipse(surf, (46, 66, 98), (cx - 48, cy - 16, 96, 32))
            pygame.draw.ellipse(surf, (60, 82, 114), (cx - 32, cy - 26, 68, 28))

        if self.logic.prompt_step >= 2 or self.logic.phase == "RENDER":
            for i in range(18):
                rx = inner.x + ((i * 37 + int(self.time_sec * 95)) % inner.w)
                ry = inner.y + 52 + ((i * 53 + int(self.time_sec * 240)) % (inner.h - 110))
                pygame.draw.line(surf, (130, 210, 255), (rx, ry), (rx - 6, ry + 14), 2)

        # Detailed Hospital UNI building (facade, lit windows, glowing red cross, entrance)
        hx = inner.centerx
        hy = inner.bottom - 52
        bldg = pygame.Rect(hx - 122, hy - 148, 244, 148)
        pygame.draw.rect(surf, (218, 224, 232), bldg)
        pygame.draw.rect(surf, (148, 36, 52), (bldg.x - 8, bldg.y - 24, bldg.w + 16, 28))
        pygame.draw.rect(surf, (100, 116, 138), bldg, 3)

        # Glowing Red Cross emblem on roof
        pygame.draw.rect(surf, (230, 38, 48), (hx - 18, bldg.y - 54, 36, 30), border_radius=4)
        pygame.draw.rect(surf, (255, 255, 255), (hx - 4, bldg.y - 50, 8, 22))
        pygame.draw.rect(surf, (255, 255, 255), (hx - 11, bldg.y - 43, 22, 8))

        htxt = render_fitted_text("HOSPITAL UNI — EMERGENCIAS", "monospace", 13, (255, 245, 215), bldg.w)
        surf.blit(htxt, (hx - htxt.get_width() // 2, bldg.y - 18))

        # Lit hospital windows
        for row in range(2):
            for col in range(5):
                wx = bldg.x + 18 + col * 44
                wy = bldg.y + 16 + row * 38
                wcol = (255, 238, 150) if (row + col) % 2 == 0 else (150, 220, 255)
                pygame.draw.rect(surf, wcol, (wx, wy, 28, 22))
                pygame.draw.rect(surf, (70, 90, 115), (wx, wy, 28, 22), 2)
        # Double glass doors
        pygame.draw.rect(surf, (62, 138, 185), (hx - 28, hy - 44, 56, 44))
        pygame.draw.line(surf, (235, 248, 255), (hx, hy - 44), (hx, hy), 2)

        # Step 2 unlocked: Multi-layer Fenómeno del Niño Wave + Startled Professor riding the crest!
        if self.logic.prompt_step >= 2 or self.logic.phase == "RENDER":
            wave_y = inner.bottom - 118 + int(math.sin(self.time_sec * 5.0) * 7)
            pts_back = [(inner.x, inner.bottom)]
            pts_front = [(inner.x, inner.bottom)]
            for i in range(15):
                px = inner.x + int(inner.w * i / 14.0)
                crest = -32 if i in (5, 6, 7) else 0
                py1 = wave_y - 12 + int(math.sin(self.time_sec * 5.2 + i * 0.8) * 12) + crest
                py2 = wave_y + 10 + int(math.cos(self.time_sec * 6.5 + i * 0.9) * 10) + crest // 2
                pts_back.append((px, py1))
                pts_front.append((px, py2))
            pts_back.append((inner.right, inner.bottom))
            pts_front.append((inner.right, inner.bottom))
            pygame.draw.polygon(surf, (20, 108, 186), pts_back)
            pygame.draw.lines(surf, (215, 248, 255), False, pts_back[1:-1], 4)
            pygame.draw.polygon(surf, (34, 156, 232), pts_front)
            pygame.draw.lines(surf, (240, 252, 255), False, pts_front[1:-1], 3)

            # Tiny startled professor waving arms on the wave crest!
            px = hx + 28 + int(math.sin(self.time_sec * 3.5) * 14)
            py = wave_y - 34 + int(math.cos(self.time_sec * 5.0) * 6)
            pygame.draw.rect(surf, (245, 245, 250), (px - 8, py, 16, 22))       # lab coat
            pygame.draw.circle(surf, (240, 198, 164), (px, py - 8), 8)           # head
            pygame.draw.line(surf, (245, 245, 250), (px - 8, py + 4), (px - 20, py - 10), 4)  # waving arm L
            pygame.draw.line(surf, (245, 245, 250), (px + 8, py + 4), (px + 20, py - 10), 4)  # waving arm R
            help_t = render_fitted_text("¡AYUDA!", "monospace", 12, (255, 245, 120), 70)
            hb = help_t.get_rect(topleft=(px + 14, py - 30)).inflate(8, 4)
            pygame.draw.rect(surf, (14, 24, 46), hb, border_radius=4)
            pygame.draw.rect(surf, (255, 232, 95), hb, 1, border_radius=4)
            surf.blit(help_t, (hb.x + 4, hb.y + 2))

        # Step 1 unlocked: Detailed Giant UNI Mosquito XXL!
        if self.logic.prompt_step >= 1 or self.logic.phase == "RENDER":
            mx = inner.centerx - 22 + int(math.sin(self.time_sec * 4.5) * 20)
            my = inner.y + 114 + int(math.cos(self.time_sec * 7.0) * 9)
            flap = int(math.sin(self.time_sec * 36.0) * 16)
            # Jointed mosquito legs
            for lx in (-24, -6, 12):
                pygame.draw.lines(
                    surf, (35, 35, 42), False, [(mx + lx, my + 12), (mx + lx - 10, my + 32), (mx + lx - 22, my + 46)], 2
                )
            # Translucent buzzing wings
            pygame.draw.ellipse(surf, (212, 244, 255), (mx - 64, my - 44 + flap, 72, 22))
            pygame.draw.ellipse(surf, (175, 226, 248), (mx - 64, my - 44 + flap, 72, 22), 2)
            pygame.draw.ellipse(surf, (212, 244, 255), (mx - 6, my - 44 - flap, 72, 22))
            pygame.draw.ellipse(surf, (175, 226, 248), (mx - 6, my - 44 - flap, 72, 22), 2)
            # Striped mosquito body + UNI burgundy vest
            pygame.draw.ellipse(surf, (42, 42, 52), (mx - 48, my - 10, 94, 28))
            for sx in (-38, -28, -18):
                pygame.draw.line(surf, (235, 215, 120), (mx + sx, my - 6), (mx + sx, my + 14), 3)
            pygame.draw.rect(surf, (178, 34, 50), (mx - 12, my - 10, 32, 26), border_radius=4)
            # Head + glowing red eye + sharp proboscis
            pygame.draw.circle(surf, (52, 52, 62), (mx + 44, my + 2), 13)
            pygame.draw.circle(surf, (255, 58, 58), (mx + 48, my), 7)
            pygame.draw.circle(surf, (255, 235, 235), (mx + 50, my - 2), 2)
            pygame.draw.line(surf, (235, 238, 245), (mx + 54, my + 5), (mx + 92, my + 17), 3)

        # Step 3 unlocked: Crisp fitted Red URGENTE EN VIVO news ticker!
        if self.logic.prompt_step >= 3 or self.logic.phase == "RENDER":
            blink = int(self.time_sec * 4) % 2 == 0
            bar = pygame.Rect(inner.x, inner.bottom - 38, inner.w, 38)
            pygame.draw.rect(surf, (210, 24, 34), bar)
            dot_col = (255, 255, 255) if blink else (255, 110, 110)
            pygame.draw.circle(surf, dot_col, (bar.x + 18, bar.centery), 6)
            banner = render_fitted_text(
                "EN VIVO • OLA DEL NIÑO SE LLEVÓ AL PROFE",
                "monospace",
                15,
                (255, 255, 255),
                bar.w - 38,
            )
            surf.blit(banner, (bar.x + 32, bar.centery - banner.get_height() // 2))

        # Top caption pill
        cap_bg = pygame.Rect(inner.x + 6, inner.y + 6, inner.w - 12, 26)
        pygame.draw.rect(surf, (10, 22, 42), cap_bg, border_radius=4)
        cap = render_fitted_text("VISTA PREVIA — UNIBOT DIFFUSION 4K", "monospace", 15, (116, 238, 255), cap_bg.w - 16)
        surf.blit(cap, (cap_bg.centerx - cap.get_width() // 2, cap_bg.centery - cap.get_height() // 2))
        pygame.draw.rect(surf, (48, 224, 255), rect, 3)

    def render(self, surf: pygame.Surface) -> None:
        surf.fill((10, 18, 30))
        ox = int(math.sin(self.time_sec * 50) * 7) if self.shake_timer > 0 else 0
        oy = int(math.cos(self.time_sec * 44) * 5) if self.shake_timer > 0 else 0

        # Window Chrome
        win = pygame.Rect(24 + ox, 18 + oy, self.width - 48, self.height - 36)
        pygame.draw.rect(surf, (14, 26, 44), win)
        pygame.draw.rect(surf, (48, 226, 255), win, 4)
        pygame.draw.rect(surf, (20, 68, 100), (win.x, win.y, win.w, 46))
        title = render_fitted_text(
            "ACTO 2/3 • UNIBOT AI STUDIO v4.20 — LABORATORIO DE CÓMPUTO UNI",
            "monospace",
            20,
            (226, 252, 255),
            win.w - 36,
        )
        surf.blit(title, (win.x + 18, win.y + 12))

        # Status & HP strip (auto-fitted!)
        hp_txt = render_fitted_text(
            f"CHAMUYO HP: {self.logic.game_state.chamuyo_hp}/{MAX_HP}   |   {self.logic.status_msg}",
            "sans",
            19,
            (255, 226, 112),
            win.w - 40,
        )
        surf.blit(hp_txt, (win.x + 20, win.y + 58))

        # Right side: Live viral photo preview + Progress bar
        preview_rect = pygame.Rect(win.right - 472, win.y + 98, 448, 376)
        self._draw_viral_preview(surf, preview_rect)

        pbar = pygame.Rect(preview_rect.x, preview_rect.bottom + 22, preview_rect.w, 38)
        pygame.draw.rect(surf, (10, 20, 34), pbar)
        pygame.draw.rect(surf, (68, 236, 255), pbar, 3)
        fill_w = int((pbar.w - 8) * (self.logic.progress / 100.0))
        if fill_w > 0:
            pygame.draw.rect(surf, (38, 234, 164), (pbar.x + 4, pbar.y + 4, fill_w, pbar.h - 8))
        ptxt = render_fitted_text(
            f"EXPORTACIÓN VIRAL: {int(self.logic.progress)}%", "monospace", 19, (242, 255, 255), pbar.w - 16
        )
        surf.blit(ptxt, (pbar.centerx - ptxt.get_width() // 2, pbar.centery - ptxt.get_height() // 2))

        # Left side: PROMPT builder OR RENDER arcade arena
        left_rect = pygame.Rect(win.x + 22, win.y + 98, win.w - 520, 560)
        pygame.draw.rect(surf, (10, 20, 36), left_rect)
        pygame.draw.rect(surf, (46, 202, 242), left_rect, 3)

        if self.logic.phase == "PROMPT":
            spec = self.logic.rounds[self.logic.prompt_step]
            q_rect = pygame.Rect(left_rect.x + 18, left_rect.y + 18, left_rect.w - 36, 62)
            draw_wrapped_text(surf, spec["question"], "sans", 22, (138, 245, 255), q_rect, min_size=16)

            hint = render_fitted_text(
                "Elige con [1] [2] [3], flechas + ENTER o clic:",
                "sans",
                16,
                (176, 210, 234),
                left_rect.w - 36,
            )
            surf.blit(hint, (left_rect.x + 18, left_rect.y + 84))

            self.option_rects = []
            for i, opt in enumerate(spec["options"]):
                orect = pygame.Rect(left_rect.x + 18, left_rect.y + 124 + i * 124, left_rect.w - 36, 104)
                self.option_rects.append(orect)
                sel = i == self.selected_opt
                pygame.draw.rect(surf, (28, 92, 130) if sel else (18, 40, 66), orect, border_radius=8)
                pygame.draw.rect(surf, (112, 255, 255) if sel else (54, 146, 186), orect, 3, border_radius=8)
                text_area = pygame.Rect(orect.x + 18, orect.y + 10, orect.w - 36, orect.h - 20)
                draw_wrapped_text(
                    surf,
                    f"[{i + 1}] {opt}",
                    "sans",
                    20,
                    (246, 255, 255),
                    text_area,
                    min_size=14,
                    valign="center",
                )
        else:
            # RENDER Arcade Defense Arena (fitted header!)
            hdr = render_fitted_text(
                "FIREWALL ANTI-FAKE • Mueve [A/D] o [←/→] • Dispara [ESPACIO]",
                "monospace",
                16,
                (122, 252, 212),
                left_rect.w - 28,
            )
            surf.blit(hdr, (left_rect.x + 14, left_rect.y + 12))

            # Cyber grid background
            for gy in range(left_rect.y + 48, left_rect.bottom - 10, 46):
                pygame.draw.line(surf, (18, 42, 66), (left_rect.x + 4, gy), (left_rect.right - 4, gy), 1)
            for gx in range(left_rect.x + 64, left_rect.right - 10, 72):
                pygame.draw.line(surf, (16, 36, 58), (gx, left_rect.y + 44), (gx, left_rect.bottom - 4), 1)

            # Explosion particles
            for px, py, _, _, life in self.particles:
                sx = int(left_rect.x + 20 + px * (left_rect.w - 40))
                sy = int(left_rect.y + 44 + py * (left_rect.h - 70))
                r = max(2, int(life * 18))
                pygame.draw.circle(surf, (255, 224, 88), (sx, sy), r)

            # Anti-Fake drones with warning beacons
            for d in self.logic.drones:
                dx = int(left_rect.x + 20 + d.x * (left_rect.w - 40))
                dy = int(left_rect.y + 44 + d.y * (left_rect.h - 70))
                drect = pygame.Rect(dx - 50, dy - 19, 100, 38)
                pygame.draw.rect(surf, (120, 40, 160) if d.hp > 1 else (218, 42, 58), drect, border_radius=8)
                pygame.draw.rect(surf, (255, 214, 214), drect, 4 if d.hp > 1 else 2, border_radius=8)
                lbl = render_fitted_text(d.label, "monospace", 15, (255, 255, 255), drect.w - 12)
                surf.blit(lbl, (drect.centerx - lbl.get_width() // 2, drect.centery - lbl.get_height() // 2))

            # Glowing cyan pixel-packets (bullets)
            for b in self.logic.bullets:
                bx = int(left_rect.x + 20 + b.x * (left_rect.w - 40))
                by = int(left_rect.y + 44 + b.y * (left_rect.h - 70))
                pygame.draw.rect(surf, (120, 255, 250), (bx - 5, by - 16, 10, 26), border_radius=4)
                pygame.draw.rect(surf, (255, 255, 255), (bx - 2, by - 12, 4, 18))

            # Detailed Cyber Firewall Turret
            tx = int(left_rect.x + 20 + self.logic.turret_x * (left_rect.w - 40))
            ty = left_rect.bottom - 38
            pygame.draw.arc(surf, (70, 240, 255), (tx - 44, ty - 34, 88, 56), 0.2, math.pi - 0.2, 3)
            pygame.draw.polygon(
                surf, (50, 215, 245), [(tx, ty - 28), (tx - 36, ty + 18), (tx + 36, ty + 18)]
            )
            pygame.draw.polygon(
                surf, (220, 255, 255), [(tx, ty - 16), (tx - 16, ty + 12), (tx + 16, ty + 12)]
            )
