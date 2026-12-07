"""Act 3: Ace Attorney / JoJo-style Final Showdown vs. El Delegado.

Features:
- Rich cel-shaded anime portrait of El Delegado (shining glasses, tie, DELEGADO badge,
  hands slamming wooden desk, sweating/shocked reactions, dramatic courtroom spotlights)
- Auto-fitted & wrapped speech box and 3 evidence cards (zero overflow on any round)
- Bold "¡PROTESTO!" anime starburst overlay with screen shake
"""

from __future__ import annotations

import math

import pygame

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.game_state import MAX_HP, GameState, GameStatus, shuffled_round
from operacion_tigre.scenes.ui_text import draw_wrapped_text, render_fitted_text


class DelegateDuelLogic:
    """Deterministic 3-round ¡PROTESTO! duel state machine."""

    OBJECTION_TIME = 11.0

    OBJECTIONS: tuple[dict, ...] = (
        {
            "claim": "«¡Ridículo! Hoy es día hábil normal según el calendario UNI. ¡Todos entran al examen!»",
            "options": (
                "PRUEBA 1: Captura viral del feriado declarado por KEIKO (Acto 1)",
                "EXCUSA: «Profe, se me malogró el mouse de la laptop»",
                "PRUEBA 2: Foto de un gato durmiendo en la cafetería",
            ),
            "correct_index": 0,
            "counter_line": "¡PROTESTO! ¡Medio patio ya reenvió el decreto de feriado en WhatsApp!",
        },
        {
            "claim": "«¡Un meme de WhatsApp no prueba nada! ¡Afuera no pasa nada, yo veo la calle tranquila!»",
            "options": (
                "EXCUSA: «Es que hoy hace demasiado frío en Lima»",
                "PRUEBA 2: Foto 4K UNIBOT — Al profe le picó un zancudo y una ola del Niño se lo llevó",
                "EXCUSA: «Mi horóscopo dijo que hoy no rinda exámenes»",
            ),
            "correct_index": 1,
            "counter_line": "¡PROTESTO! ¡Mira la foto 4K del hospital! ¡Al profe lo picó un zancudo y se lo llevó la ola!",
        },
        {
            "claim": "«¡Tch...! ¡Solo tienes DOS rumores sospechosos! ¡Con dos chismes nadie cancela el final!»",
            "options": (
                "EXCUSA: «Porfa delegado, te invito un menú de 8 soles»",
                "EXCUSA: «Entonces solo rendimos la mitad del examen»",
                "GOLPE FINAL: «¡TRES PERSONAS HACEN UN TIGRE! ¡Con tu anuncio oficial YA SOMOS TRES!»",
            ),
            "correct_index": 2,
            "counter_line": "¡PROTESTO! ¡SI TÚ LO CONFIRMAS AL GRUPO, EL TIGRE EXISTE Y NO HAY FINAL!",
        },
    )

    def __init__(self, game_state: GameState) -> None:
        self.game_state = game_state
        self.step = 0
        self.rounds = [shuffled_round(spec, game_state.rng) for spec in self.OBJECTIONS]
        self.timer = self.OBJECTION_TIME
        self.finished = False
        self.won = False
        self.banner_text = "¡EL DELEGADO BLOQUEA LA PUERTA DEL AULA!"
        self.banner_color = (255, 224, 92)

    def present_evidence(self, option_index: int) -> dict:
        if self.finished:
            return {"correct": False}
        round_data = self.rounds[self.step]
        if option_index == round_data["correct_index"]:
            self.banner_text = round_data["counter_line"]
            self.banner_color = (255, 236, 68)
            self.step += 1
            self.timer = self.OBJECTION_TIME
            if self.step >= len(self.OBJECTIONS):
                self.finished = True
                self.won = True
            return {"correct": True, "finished": self.finished}

        self.game_state.apply_damage(20)
        self.banner_text = "¡FALLASTE! El Delegado se ríe de tu excusa (-20 HP Chamuyo)."
        self.banner_color = (255, 92, 92)
        if self.game_state.status == GameStatus.DEFEAT:
            self.finished = True
            self.won = False
        return {"correct": False, "finished": self.finished}

    def update(self, dt: float) -> bool:
        """Advance countdown timer. Returns True if a timeout penalty triggered."""
        if self.finished:
            return False
        self.timer -= dt
        if self.timer <= 0.0:
            self.timer = self.OBJECTION_TIME
            self.game_state.apply_damage(15)
            self.banner_text = "¡TIEMPO AGOTADO! El Delegado impone silencio (-15 HP Chamuyo)."
            self.banner_color = (255, 96, 96)
            if self.game_state.status == GameStatus.DEFEAT:
                self.finished = True
                self.won = False
            return True
        return False


class Act3DuelScene:
    """Ace Attorney / JoJo Anime Showdown visual & input controller."""

    def __init__(self, width: int, height: int, game_state: GameState, audio: RetroAudio) -> None:
        self.width = width
        self.height = height
        self.logic = DelegateDuelLogic(game_state)
        self.audio = audio
        self.selected = 0
        self.time_sec = 0.0
        self.protesto_timer = 0.0
        self.shake_timer = 0.0
        self.exit_delay = 0.0
        self.ready_to_exit = False
        self.option_rects: list[pygame.Rect] = []

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.logic.finished:
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                self.ready_to_exit = True
            return

        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_1, pygame.K_KP1):
                self._submit(0)
            elif event.key in (pygame.K_2, pygame.K_KP2):
                self._submit(1)
            elif event.key in (pygame.K_3, pygame.K_KP3):
                self._submit(2)
            elif event.key in (pygame.K_UP, pygame.K_w):
                self.selected = (self.selected - 1) % 3
                self.audio.play("blip")
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                self.selected = (self.selected + 1) % 3
                self.audio.play("blip")
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_e):
                self._submit(self.selected)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, r in enumerate(self.option_rects):
                if r.collidepoint(event.pos):
                    self.selected = i
                    self._submit(i)
                    break

    def _submit(self, idx: int) -> None:
        res = self.logic.present_evidence(idx)
        if res["correct"]:
            self.protesto_timer = 0.85
            self.shake_timer = 0.45
            self.audio.play("protesto")
            self.selected = 0
        else:
            self.shake_timer = 0.30
            self.audio.play("hurt")

        if self.logic.finished:
            self.exit_delay = 1.8
            self.audio.play("victory" if self.logic.won else "gameover")

    def update(self, dt: float) -> None:
        self.time_sec += dt
        self.protesto_timer = max(0.0, self.protesto_timer - dt)
        self.shake_timer = max(0.0, self.shake_timer - dt)
        if self.logic.finished:
            self.exit_delay -= dt
            if self.exit_delay <= 0.0:
                self.ready_to_exit = True
            return
        if self.logic.update(dt):
            self.shake_timer = 0.28
            self.audio.play("hurt")
            if self.logic.finished:
                self.exit_delay = 1.6
                self.audio.play("gameover")

    def _draw_anime_bg(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        # Dramatic radial courtroom spotlights + speedlines
        for r, col in ((420, (52, 18, 82)), (290, (74, 24, 108)), (175, (98, 32, 132))):
            pygame.draw.circle(surf, col, (cx, cy), r)
        for i in range(36):
            a = i * (2.0 * math.pi / 36.0) + self.time_sec * 0.55
            r1 = 145 + (i % 3) * 32
            r2 = 860
            x1, y1 = cx + int(math.cos(a) * r1), cy + int(math.sin(a) * r1)
            x2, y2 = cx + int(math.cos(a) * r2), cy + int(math.sin(a) * r2)
            col = (182, 46, 128) if i % 2 == 0 else (96, 28, 124)
            pygame.draw.line(surf, col, (x1, y1), (x2, y2), 3 if i % 3 == 0 else 2)

    def _draw_delegate_portrait(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        sweat = self.logic.step >= 1
        panic = self.logic.step >= 2 or self.protesto_timer > 0
        jitter = int(math.sin(self.time_sec * 50) * 6) if panic else 0
        bob = int(math.sin(self.time_sec * 3.0) * 3)
        cx += jitter
        cy += bob

        # Courtroom/Classroom blackboard backdrop pillars
        pygame.draw.rect(surf, (44, 24, 62), (cx - 290, cy - 135, 36, 250))
        pygame.draw.rect(surf, (44, 24, 62), (cx + 254, cy - 135, 36, 250))

        # Shoulders / Cel-shaded UNI Delegate Blazer + shadow + white dress shirt + burgundy tie
        pygame.draw.polygon(
            surf,
            (22, 54, 114),
            [(cx - 142, cy + 125), (cx + 142, cy + 125), (cx + 98, cy + 14), (cx - 98, cy + 14)],
        )
        # Lighter cel-shade highlight on left shoulder
        pygame.draw.polygon(
            surf,
            (38, 82, 156),
            [(cx - 140, cy + 125), (cx - 42, cy + 125), (cx - 28, cy + 14), (cx - 98, cy + 14)],
        )
        # White shirt V-collar + UNI burgundy tie
        pygame.draw.polygon(surf, (242, 246, 252), [(cx - 34, cy + 14), (cx + 34, cy + 14), (cx, cy + 92)])
        pygame.draw.polygon(
            surf, (172, 28, 48), [(cx - 10, cy + 20), (cx + 10, cy + 20), (cx + 13, cy + 92), (cx, cy + 106), (cx - 13, cy + 92)]
        )
        # Delegate ID lanyard badge on chest!
        pygame.draw.rect(surf, (248, 242, 215), (cx + 38, cy + 48, 48, 32), border_radius=4)
        pygame.draw.rect(surf, (185, 34, 52), (cx + 38, cy + 48, 48, 10), border_radius=3)
        badge_t = render_fitted_text("DEL.", "monospace", 11, (30, 30, 45), 42)
        surf.blit(badge_t, (cx + 46, cy + 62))

        # Neck + shaded jawline
        pygame.draw.rect(surf, (214, 166, 134), (cx - 22, cy - 14, 44, 34))
        # Ears
        pygame.draw.ellipse(surf, (236, 192, 158), (cx - 64, cy - 64, 16, 28))
        pygame.draw.ellipse(surf, (236, 192, 158), (cx + 48, cy - 64, 16, 28))
        # Anime sculpted face + side cel-shadow
        face_pts = [
            (cx - 56, cy - 86),
            (cx + 56, cy - 86),
            (cx + 52, cy - 32),
            (cx + 22, cy + 8),
            (cx - 22, cy + 8),
            (cx - 52, cy - 32),
        ]
        pygame.draw.polygon(surf, (244, 204, 170), face_pts)
        pygame.draw.polygon(
            surf,
            (220, 174, 140),
            [(cx + 22, cy - 86), (cx + 56, cy - 86), (cx + 52, cy - 32), (cx + 22, cy + 8), (cx + 12, cy - 32)],
        )

        # Layered spiky anime hair with sheen highlights
        pygame.draw.polygon(
            surf,
            (22, 18, 30),
            [
                (cx - 66, cy - 58),
                (cx - 54, cy - 122),
                (cx - 18, cy - 108),
                (cx + 8, cy - 134),
                (cx + 38, cy - 112),
                (cx + 64, cy - 106),
                (cx + 66, cy - 54),
                (cx + 48, cy - 72),
                (cx + 12, cy - 76),
                (cx - 32, cy - 70),
            ],
        )
        # Anime hair highlight streaks
        pygame.draw.line(surf, (76, 68, 108), (cx - 38, cy - 106), (cx - 16, cy - 92), 4)
        pygame.draw.line(surf, (76, 68, 108), (cx + 6, cy - 118), (cx + 28, cy - 98), 4)

        # Furrowed eyebrows
        brow_y = cy - 74 if not panic else cy - 78
        pygame.draw.line(surf, (24, 18, 28), (cx - 42, brow_y), (cx - 12, brow_y + (6 if not panic else -4)), 4)
        pygame.draw.line(surf, (24, 18, 28), (cx + 12, brow_y + (6 if not panic else -4)), (cx + 42, brow_y), 4)

        # Anime glasses with bright diagonal gleam!
        g_col = (242, 250, 255) if not panic else (255, 236, 138)
        pygame.draw.rect(surf, g_col, (cx - 44, cy - 62, 36, 20), border_radius=3)
        pygame.draw.rect(surf, g_col, (cx + 8, cy - 62, 36, 20), border_radius=3)
        pygame.draw.line(surf, (180, 224, 255), (cx - 38, cy - 46), (cx - 20, cy - 58), 4)
        pygame.draw.line(surf, (180, 224, 255), (cx + 14, cy - 46), (cx + 32, cy - 58), 4)
        pygame.draw.rect(surf, (14, 14, 20), (cx - 44, cy - 62, 36, 20), 3, border_radius=3)
        pygame.draw.rect(surf, (14, 14, 20), (cx + 8, cy - 62, 36, 20), 3, border_radius=3)
        pygame.draw.line(surf, (14, 14, 20), (cx - 8, cy - 53), (cx + 8, cy - 53), 3)

        # Nose + expressive mouth
        pygame.draw.line(surf, (185, 138, 108), (cx, cy - 42), (cx - 4, cy - 30), 2)
        if panic:
            pygame.draw.ellipse(surf, (128, 20, 38), (cx - 20, cy - 22, 40, 22))
            pygame.draw.rect(surf, (255, 255, 255), (cx - 14, cy - 20, 28, 6))
        else:
            pygame.draw.line(surf, (52, 26, 28), (cx - 22, cy - 14), (cx + 22, cy - 19), 4)

        # Animated anime sweat drops!
        if sweat:
            drop_y = cy - 76 + int((self.time_sec * 42) % 26)
            pygame.draw.polygon(
                surf, (118, 228, 255), [(cx + 46, drop_y - 8), (cx + 39, drop_y + 8), (cx + 53, drop_y + 8)]
            )
            pygame.draw.circle(surf, (118, 228, 255), (cx + 46, drop_y + 8), 7)

        # Wooden courtroom/classroom desk + hands slamming desk!
        desk = pygame.Rect(cx - 240, cy + 98, 480, 48)
        pygame.draw.rect(surf, (112, 64, 34), desk, border_radius=4)
        pygame.draw.rect(surf, (146, 86, 46), (desk.x, desk.y, desk.w, 12))
        pygame.draw.rect(surf, (242, 198, 92), (desk.x, desk.y, desk.w, 5))
        # Hands on desk
        pygame.draw.ellipse(surf, (242, 200, 166), (cx - 135, desk.y - 10, 38, 22))
        pygame.draw.ellipse(surf, (242, 200, 166), (cx + 97, desk.y - 10, 38, 22))

    def render(self, surf: pygame.Surface) -> None:
        surf.fill((32, 10, 50))
        ox = int(math.sin(self.time_sec * 65) * 11) if self.shake_timer > 0 else 0
        oy = int(math.cos(self.time_sec * 58) * 8) if self.shake_timer > 0 else 0

        self._draw_anime_bg(surf, self.width // 2 + ox, 205 + oy)

        # Delegate portrait first, then floating JoJo "GO!" aura badges on top (never clipped by pillars)
        self._draw_delegate_portrait(surf, self.width // 2 + ox, 202 + oy)

        for i in range(6):
            mx = 82 + i * 214
            my = 104 + int(math.sin(self.time_sec * 3.5 + i) * 16)
            mtxt = render_fitted_text("GO!", "sans", 32, (226, 94, 255), 80)
            surf.blit(mtxt, (mx + ox, my + oy))

        # Top HUD bar (cleanly fitted!)
        pygame.draw.rect(surf, (18, 8, 30), (0, 0, self.width, 54))
        hdr = render_fitted_text(
            f"ACTO 3/3 • JUICIO FINAL vs EL DELEGADO   |   ASALTO {min(3, self.logic.step + 1)}/3   |   "
            f"CHAMUYO HP: {self.logic.game_state.chamuyo_hp}/{MAX_HP}",
            "sans",
            21,
            (255, 226, 112),
            self.width - 310,
        )
        surf.blit(hdr, (24, 14))

        # Countdown tension bar
        t_frac = max(0.0, min(1.0, self.logic.timer / self.logic.OBJECTION_TIME))
        tbar = pygame.Rect(self.width - 252, 15, 228, 24)
        pygame.draw.rect(surf, (46, 20, 62), tbar, border_radius=4)
        tcol = (76, 245, 142) if t_frac > 0.35 else (255, 70, 72)
        pygame.draw.rect(
            surf, tcol, (tbar.x + 2, tbar.y + 2, int((tbar.w - 4) * t_frac), tbar.h - 4), border_radius=3
        )
        pygame.draw.rect(surf, (255, 255, 255), tbar, 2, border_radius=4)

        # Speech Box (Claim + Feedback, auto-wrapped & fitted!)
        speech_rect = pygame.Rect(46, 336, self.width - 92, 118)
        pygame.draw.rect(surf, (16, 10, 32), speech_rect, border_radius=10)
        pygame.draw.rect(surf, (255, 206, 66), speech_rect, 4, border_radius=10)

        tag = render_fitted_text("EL DELEGADO DICE:", "monospace", 15, (118, 222, 255), 240)
        surf.blit(tag, (speech_rect.x + 18, speech_rect.y + 8))

        claim_text = (
            "«¡IMPOSIBLE! ¡Si los tres decimos que el tigre está afuera... ¡SE CANCELA EL EXAMEN FINAL!!»"
            if self.logic.won
            else self.logic.rounds[min(self.logic.step, len(self.logic.rounds) - 1)]["claim"]
        )
        claim_rect = pygame.Rect(speech_rect.x + 18, speech_rect.y + 30, speech_rect.w - 36, 48)
        draw_wrapped_text(surf, claim_text, "sans", 21, (255, 255, 255), claim_rect, min_size=15)

        b_surf = render_fitted_text(
            self.logic.banner_text, "monospace", 16, self.logic.banner_color, speech_rect.w - 36
        )
        surf.blit(b_surf, (speech_rect.x + 18, speech_rect.bottom - 28))

        # 3 Evidence Cards (auto-fitted!)
        self.option_rects = []
        if not self.logic.finished:
            cur = self.logic.rounds[self.logic.step]
            for i, opt in enumerate(cur["options"]):
                orect = pygame.Rect(46, 466 + i * 78, self.width - 92, 68)
                self.option_rects.append(orect)
                sel = i == self.selected
                bg = (162, 28, 56) if sel else (36, 20, 64)
                border = (255, 234, 86) if sel else (142, 106, 198)
                pygame.draw.rect(surf, bg, orect, border_radius=8)
                pygame.draw.rect(surf, border, orect, 4 if sel else 2, border_radius=8)
                txt_rect = pygame.Rect(orect.x + 20, orect.y + 8, orect.w - 40, orect.h - 16)
                draw_wrapped_text(
                    surf, f"[{i + 1}] {opt}", "sans", 20, (255, 255, 255), txt_rect, min_size=14, valign="center"
                )

        # Huge "¡PROTESTO!" Anime Starburst Overlay!
        if self.protesto_timer > 0:
            burst = pygame.Rect(self.width // 2 - 270 + ox, 114 + oy, 540, 122)
            pygame.draw.rect(surf, (226, 22, 38), burst, border_radius=12)
            pygame.draw.rect(surf, (255, 238, 70), burst, 6, border_radius=12)
            ptxt = render_fitted_text("¡PROTESTO!", "sans", 62, (255, 248, 122), burst.w - 36)
            surf.blit(ptxt, (burst.centerx - ptxt.get_width() // 2, burst.centery - ptxt.get_height() // 2))
