"""Act 3: Ace Attorney / JoJo-style Final Showdown vs. El Delegado.

Combine the 2 forged proofs (Keiko's holiday rumor + UNIBOT's Fenómeno del Niño photo)
and invoke the proverb "Tres personas hacen un tigre" to turn El Delegado into the
3rd witness and cancel the Computación Gráfica final exam!
"""

from __future__ import annotations

import math

import pygame

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.game_state import GameState, GameStatus


class DelegateDuelLogic:
    """Deterministic 3-round ¡PROTESTO! duel state machine."""

    OBJECTION_TIME = 18.0

    OBJECTIONS: tuple[dict, ...] = (
        {
            "claim": "«¡Ridículo! Hoy es día hábil normal según el calendario UNI. ¡Todos entran al examen!»",
            "options": (
                "PRUEBA 1: Captura viral del feriado declarado por KEIKO (Acto 1)",
                "EXCUSA: «Profe, se me malogró el mouse de la laptop»",
                "PRUEBA 2: Foto del zancudo en la cafetería",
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
        self.timer = self.OBJECTION_TIME
        self.finished = False
        self.won = False
        self.banner_text = "¡EL DELEGADO BLOQUEA LA PUERTA DEL AULA!"
        self.banner_color = (255, 220, 90)

    def present_evidence(self, option_index: int) -> dict:
        if self.finished:
            return {"correct": False}
        round_data = self.OBJECTIONS[self.step]
        if option_index == round_data["correct_index"]:
            self.banner_text = round_data["counter_line"]
            self.banner_color = (255, 235, 65)
            self.step += 1
            self.timer = self.OBJECTION_TIME
            if self.step >= len(self.OBJECTIONS):
                self.finished = True
                self.won = True
            return {"correct": True, "finished": self.finished}

        self.game_state.apply_damage(18)
        self.banner_text = "¡FALLASTE! El Delegado se ríe de tu excusa (-18 HP Chamuyo)."
        self.banner_color = (255, 90, 90)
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
            self.banner_color = (255, 95, 95)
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

        self.font_huge = pygame.font.SysFont("sans", 64, bold=True)
        self.font_lg = pygame.font.SysFont("sans", 28, bold=True)
        self.font_md = pygame.font.SysFont("sans", 22, bold=True)
        self.font_sm = pygame.font.SysFont("monospace", 18, bold=True)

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

    def _draw_anime_speedlines(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        for i in range(28):
            a = i * (2.0 * math.pi / 28.0) + self.time_sec * 0.6
            r1 = 160 + (i % 3) * 35
            r2 = 850
            x1, y1 = cx + int(math.cos(a) * r1), cy + int(math.sin(a) * r1)
            x2, y2 = cx + int(math.cos(a) * r2), cy + int(math.sin(a) * r2)
            col = (140, 35, 95) if i % 2 == 0 else (75, 22, 95)
            pygame.draw.line(surf, col, (x1, y1), (x2, y2), 3)

    def _draw_delegate_portrait(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        sweat = self.logic.step >= 1
        panic = self.logic.step >= 2 or self.protesto_timer > 0
        jitter = int(math.sin(self.time_sec * 50) * 5) if panic else 0
        cx += jitter

        # Shoulders / Blue UNI Delegate Jacket
        pygame.draw.polygon(
            surf,
            (28, 66, 128),
            [(cx - 125, cy + 125), (cx + 125, cy + 125), (cx + 85, cy + 15), (cx - 85, cy + 15)],
        )
        # Neck & Head
        pygame.draw.rect(surf, (236, 194, 158), (cx - 22, cy - 10, 44, 34))
        pygame.draw.ellipse(surf, (242, 200, 166), (cx - 56, cy - 105, 112, 118))
        # Spiky anime hair
        pygame.draw.polygon(
            surf,
            (28, 22, 34),
            [
                (cx - 62, cy - 62),
                (cx - 48, cy - 122),
                (cx - 10, cy - 108),
                (cx + 12, cy - 128),
                (cx + 58, cy - 104),
                (cx + 62, cy - 58),
            ],
        )
        # Dramatic anime glasses (glowing white when confident, crooked when panicking!)
        g_col = (245, 250, 255) if not panic else (255, 235, 140)
        pygame.draw.rect(surf, g_col, (cx - 42, cy - 62, 34, 18))
        pygame.draw.rect(surf, g_col, (cx + 8, cy - 62, 34, 18))
        pygame.draw.rect(surf, (15, 15, 20), (cx - 42, cy - 62, 34, 18), 3)
        pygame.draw.rect(surf, (15, 15, 20), (cx + 8, cy - 62, 34, 18), 3)
        pygame.draw.line(surf, (15, 15, 20), (cx - 8, cy - 54), (cx + 8, cy - 54), 3)

        # Mouth
        if panic:
            pygame.draw.ellipse(surf, (120, 20, 35), (cx - 18, cy - 26, 36, 22))
        else:
            pygame.draw.line(surf, (45, 25, 25), (cx - 20, cy - 18), (cx + 22, cy - 22), 4)

        # Anime sweat drops!
        if sweat:
            drop_y = cy - 78 + int((self.time_sec * 40) % 24)
            pygame.draw.ellipse(surf, (120, 225, 255), (cx + 46, drop_y, 12, 22))

        # Wooden courtroom/classroom desk
        pygame.draw.rect(surf, (108, 62, 34), (cx - 210, cy + 105, 420, 44))
        pygame.draw.rect(surf, (235, 195, 95), (cx - 210, cy + 105, 420, 6))

    def render(self, surf: pygame.Surface) -> None:
        surf.fill((34, 12, 52))
        ox = int(math.sin(self.time_sec * 65) * 11) if self.shake_timer > 0 else 0
        oy = int(math.cos(self.time_sec * 58) * 8) if self.shake_timer > 0 else 0

        self._draw_anime_speedlines(surf, self.width // 2 + ox, 220 + oy)

        # Floating JoJo "MENACING" symbols
        for i in range(6):
            mx = 110 + i * 205
            my = 115 + int(math.sin(self.time_sec * 3.5 + i) * 18)
            mtxt = self.font_lg.render("GO!", True, (215, 85, 255))
            surf.blit(mtxt, (mx + ox, my + oy))

        # Top HUD bar
        pygame.draw.rect(surf, (18, 8, 30), (0, 0, self.width, 54))
        hdr = self.font_md.render(
            f"ACTO 3/3 • DUELO FINAL vs EL DELEGADO  |  ASALTO {min(3, self.logic.step + 1)}/3  |  "
            f"CHAMUYO HP: {self.logic.game_state.chamuyo_hp}/100",
            True,
            (255, 225, 110),
        )
        surf.blit(hdr, (26, 13))

        # Countdown bar
        t_frac = max(0.0, min(1.0, self.logic.timer / self.logic.OBJECTION_TIME))
        tbar = pygame.Rect(self.width - 250, 14, 220, 24)
        pygame.draw.rect(surf, (45, 20, 60), tbar)
        tcol = (80, 245, 140) if t_frac > 0.35 else (255, 70, 70)
        pygame.draw.rect(surf, tcol, (tbar.x + 2, tbar.y + 2, int((tbar.w - 4) * t_frac), tbar.h - 4))
        pygame.draw.rect(surf, (255, 255, 255), tbar, 2)

        # Delegate portrait
        self._draw_delegate_portrait(surf, self.width // 2 + ox, 208 + oy)

        # Speech Box (Claim)
        speech_rect = pygame.Rect(54, 344, self.width - 108, 108)
        pygame.draw.rect(surf, (18, 12, 34), speech_rect, border_radius=10)
        pygame.draw.rect(surf, (255, 205, 65), speech_rect, 4, border_radius=10)

        tag = self.font_sm.render("EL DELEGADO DICE:", True, (115, 220, 255))
        surf.blit(tag, (speech_rect.x + 18, speech_rect.y + 10))
        claim_text = (
            "«¡IMPOSIBLE! ¡Si los tres decimos que el tigre está afuera... ¡SE CANCELA EL EXAMEN FINAL!!»"
            if self.logic.won
            else self.logic.OBJECTIONS[min(self.logic.step, len(self.logic.OBJECTIONS) - 1)]["claim"]
        )
        surf.blit(self.font_md.render(claim_text, True, (255, 255, 255)), (speech_rect.x + 18, speech_rect.y + 38))
        surf.blit(
            self.font_sm.render(self.logic.banner_text, True, self.logic.banner_color),
            (speech_rect.x + 18, speech_rect.y + 76),
        )

        # 3 Evidence Cards
        self.option_rects = []
        if not self.logic.finished:
            cur = self.logic.OBJECTIONS[self.logic.step]
            for i, opt in enumerate(cur["options"]):
                orect = pygame.Rect(54, 468 + i * 76, self.width - 108, 66)
                self.option_rects.append(orect)
                sel = i == self.selected
                bg = (155, 30, 56) if sel else (38, 22, 66)
                border = (255, 232, 85) if sel else (140, 105, 195)
                pygame.draw.rect(surf, bg, orect, border_radius=8)
                pygame.draw.rect(surf, border, orect, 4 if sel else 2, border_radius=8)
                txt = self.font_md.render(f"[{i + 1}] {opt}", True, (255, 255, 255))
                surf.blit(txt, (orect.x + 20, orect.y + 20))

        # Huge "¡PROTESTO!" Anime Burst Overlay!
        if self.protesto_timer > 0:
            burst = pygame.Rect(self.width // 2 - 260 + ox, 120 + oy, 520, 118)
            pygame.draw.rect(surf, (225, 24, 38), burst, border_radius=12)
            pygame.draw.rect(surf, (255, 238, 70), burst, 6, border_radius=12)
            ptxt = self.font_huge.render("¡PROTESTO!", True, (255, 248, 120))
            surf.blit(ptxt, (burst.centerx - ptxt.get_width() // 2, burst.centery - ptxt.get_height() // 2))
