"""Transparent 2D HUD, Title, Pause, Victory, and Defeat overlays rendered over 3D OpenGL."""

from __future__ import annotations

import math

import pygame

from operacion_tigre.game_state import MAX_HP, TIGER_LABELS, DefeatReason, GameState, GameStatus
from operacion_tigre.scenes.campus3d import Station


class HudAndScreens:
    """Renders crisp Spanish UI overlays onto an RGBA PyGame surface."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.font_title = pygame.font.SysFont("sans", 52, bold=True)
        self.font_xl = pygame.font.SysFont("sans", 34, bold=True)
        self.font_lg = pygame.font.SysFont("sans", 24, bold=True)
        self.font_md = pygame.font.SysFont("monospace", 20, bold=True)
        self.font_sm = pygame.font.SysFont("monospace", 16, bold=True)
        self.start_btn_rect = pygame.Rect(width // 2 - 230, height - 135, 460, 66)

    def _draw_panel(
        self,
        surf: pygame.Surface,
        rect: pygame.Rect,
        bg: tuple[int, int, int, int],
        border: tuple[int, int, int] = (245, 200, 75),
        radius: int = 12,
        border_w: int = 3,
    ) -> None:
        panel = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        pygame.draw.rect(panel, bg, (0, 0, rect.w, rect.h), border_radius=radius)
        if border_w > 0:
            pygame.draw.rect(panel, (*border, 255), (0, 0, rect.w, rect.h), border_w, border_radius=radius)
        surf.blit(panel, rect.topleft)

    def render_title(self, surf: pygame.Surface, time_sec: float) -> None:
        surf.fill((0, 0, 0, 0))
        # Subtle dark gradient vignette for high contrast over live 3D UNI campus
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((12, 8, 22, 130))
        surf.blit(veil, (0, 0))

        # Main Title Box
        top_box = pygame.Rect(110, 42, self.width - 220, 155)
        self._draw_panel(surf, top_box, (48, 12, 22, 225), border=(255, 212, 72), border_w=4)

        t1 = self.font_title.render("OPERACIÓN TIGRE: FINAL DE GRÁFICA", True, (255, 224, 96))
        surf.blit(t1, (self.width // 2 - t1.get_width() // 2, 64))
        sub = self.font_lg.render(
            "«Tres personas hacen un tigre» — ¡Tienes 5:00 min para cancelar el examen final!",
            True,
            (245, 240, 230),
        )
        surf.blit(sub, (self.width // 2 - sub.get_width() // 2, 134))

        # 3-Act Mission Preview Cards
        cards = [
            ("1. RUMOR DE KEIKO", "Batalla 2D estilo Pokémon Game Boy", "Difunde el feriado en el Patio Central", (139, 172, 15)),
            ("2. FOTO DE UNIBOT", "IA + Arcade Anti-Verificadores", "Profe picado por zancudo + ola en el hospital", (55, 220, 255)),
            ("3. EL DELEGADO", "Juicio Anime estilo Ace Attorney", "¡PROTESTO! Convierte al Delegado en el 3er testigo", (235, 95, 255)),
        ]
        card_w = 340
        gap = 28
        start_x = (self.width - (card_w * 3 + gap * 2)) // 2
        for i, (head, style, desc, accent) in enumerate(cards):
            crect = pygame.Rect(start_x + i * (card_w + gap), 232, card_w, 178)
            self._draw_panel(surf, crect, (18, 18, 32, 220), border=accent, border_w=3)
            h_s = self.font_lg.render(head, True, accent)
            surf.blit(h_s, (crect.x + 18, crect.y + 18))
            s_s = self.font_sm.render(style, True, (255, 235, 165))
            surf.blit(s_s, (crect.x + 18, crect.y + 62))
            # Wrap description cleanly
            words = desc.split(" ")
            line1 = " ".join(words[:4])
            line2 = " ".join(words[4:])
            surf.blit(self.font_sm.render(line1, True, (235, 240, 248)), (crect.x + 18, crect.y + 102))
            surf.blit(self.font_sm.render(line2, True, (235, 240, 248)), (crect.x + 18, crect.y + 126))

        # Controls Strip
        ctrl_rect = pygame.Rect(140, 442, self.width - 280, 96)
        self._draw_panel(surf, ctrl_rect, (16, 22, 36, 215), border=(145, 175, 215), border_w=2)
        c1 = self.font_md.render(
            "CONTROLES 3D: [W A S D] Caminar  •  [←/→] o Arrastrar Mouse: Girar  •  [E] Interactuar",
            True,
            (225, 240, 255),
        )
        c2 = self.font_sm.render(
            "MINIJUEGOS 2D: Teclas [1-4], Flechas + [ENTER/ESPACIO] o Clic  |  [M] Audio  |  [ESC] Pausa",
            True,
            (185, 210, 235),
        )
        surf.blit(c1, (self.width // 2 - c1.get_width() // 2, 462))
        surf.blit(c2, (self.width // 2 - c2.get_width() // 2, 498))

        # Pulsing Start Button
        pulse = int(12 * math.sin(time_sec * 5.0))
        btn = self.start_btn_rect.inflate(pulse // 2, 0)
        self._draw_panel(surf, btn, (170, 32, 48, 245), border=(255, 228, 92), border_w=4)
        btxt = self.font_xl.render("[ ENTER ] EMPEZAR OPERACIÓN", True, (255, 248, 200))
        surf.blit(btxt, (btn.centerx - btxt.get_width() // 2, btn.centery - btxt.get_height() // 2))

    def render_campus_hud(
        self,
        surf: pygame.Surface,
        game_state: GameState,
        guidance: tuple[float, float] | None,
        nearby: Station | None,
        toast_text: str,
        time_sec: float,
    ) -> None:
        surf.fill((0, 0, 0, 0))

        # Top HUD Bar
        top_bar = pygame.Rect(16, 12, self.width - 32, 62)
        self._draw_panel(surf, top_bar, (28, 12, 24, 218), border=(230, 185, 70), border_w=2)

        # Countdown Clock (flashes red below 60s)
        urgent = game_state.time_remaining <= 60.0
        clock_col = (255, 85, 85) if (urgent and int(time_sec * 4) % 2 == 0) else (255, 238, 130)
        clk = self.font_xl.render(f"⏱ {game_state.formatted_clock()}", True, clock_col)
        surf.blit(clk, (34, 23))

        # Chamuyo HP Bar
        hp_label = self.font_sm.render(f"CHAMUYO HP: {game_state.chamuyo_hp}/{MAX_HP}", True, (240, 242, 248))
        surf.blit(hp_label, (235, 19))
        hp_rect = pygame.Rect(235, 42, 250, 20)
        pygame.draw.rect(surf, (45, 22, 32), hp_rect, border_radius=5)
        fill = int(246 * max(0.0, game_state.chamuyo_hp / float(MAX_HP)))
        hp_col = (70, 235, 135) if game_state.chamuyo_hp > 40 else (245, 85, 75)
        if fill > 0:
            pygame.draw.rect(surf, hp_col, (237, 44, fill, 16), border_radius=4)
        pygame.draw.rect(surf, (235, 220, 180), hp_rect, 2, border_radius=5)

        # 3 Tiger Progress Pills
        pill_x = 530
        for i in range(3):
            done = game_state.tigers[i]
            prect = pygame.Rect(pill_x + i * 238, 22, 226, 40)
            bg = (34, 118, 64, 235) if done else (48, 28, 42, 210)
            bdr = (120, 255, 155) if done else (155, 125, 140)
            self._draw_panel(surf, prect, bg, border=bdr, radius=8, border_w=2)
            mark = "✓" if done else f"{i + 1}"
            lbl = self.font_sm.render(f"[{mark}] {TIGER_LABELS[i]}", True, (255, 255, 255))
            surf.blit(lbl, (prect.x + 10, prect.y + 10))

        # Directional Objective Compass Pill
        obj_rect = pygame.Rect(self.width // 2 - 360, 84, 720, 44)
        self._draw_panel(surf, obj_rect, (22, 32, 54, 210), border=(95, 215, 255), radius=10, border_w=2)
        arrow_str = ""
        if guidance is not None:
            rel_ang, dist = guidance
            deg = math.degrees(rel_ang)
            if -25 <= deg <= 25:
                arrow = "↑ ADELANTE"
            elif 25 < deg <= 135:
                arrow = "→ DERECHA"
            elif -135 <= deg < -25:
                arrow = "← IZQUIERDA"
            else:
                arrow = "↓ DETRÁS"
            arrow_str = f"({arrow} · {dist:.1f}m)  "
        obj_txt = self.font_md.render(arrow_str + game_state.next_objective_label(), True, (230, 248, 255))
        surf.blit(obj_txt, (obj_rect.centerx - obj_txt.get_width() // 2, obj_rect.y + 11))

        # Toast banner (e.g., after winning an Act)
        if toast_text:
            trect = pygame.Rect(self.width // 2 - 340, 140, 680, 48)
            self._draw_panel(surf, trect, (175, 115, 18, 238), border=(255, 244, 145), border_w=3)
            tt = self.font_lg.render(toast_text, True, (255, 255, 240))
            surf.blit(tt, (trect.centerx - tt.get_width() // 2, trect.y + 9))

        # Context Interaction Prompt when near the active station
        if nearby is not None:
            bob = int(math.sin(time_sec * 6.0) * 4)
            irect = pygame.Rect(self.width // 2 - 270, self.height - 128 + bob, 540, 56)
            self._draw_panel(surf, irect, (175, 32, 48, 240), border=(255, 232, 85), border_w=4)
            itxt = self.font_lg.render(nearby.prompt, True, (255, 248, 195))
            surf.blit(itxt, (irect.centerx - itxt.get_width() // 2, irect.y + 13))

        # Compact Bottom Controls Bar
        foot = pygame.Rect(16, self.height - 42, self.width - 32, 30)
        self._draw_panel(surf, foot, (14, 16, 26, 180), border=(90, 105, 130), radius=6, border_w=1)
        ft = self.font_sm.render(
            "WASD: Moverse  |  ←/→ o Mouse: Girar cámara  |  E / Espacio: Interactuar  |  M: Audio  |  ESC: Pausa",
            True,
            (215, 225, 240),
        )
        surf.blit(ft, (foot.centerx - ft.get_width() // 2, foot.y + 6))

    def render_pause(self, surf: pygame.Surface, muted: bool) -> None:
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((10, 10, 18, 175))
        surf.blit(veil, (0, 0))
        box = pygame.Rect(self.width // 2 - 260, self.height // 2 - 150, 520, 300)
        self._draw_panel(surf, box, (26, 18, 38, 245), border=(255, 215, 90), border_w=4)
        t = self.font_xl.render("PAUSA", True, (255, 230, 110))
        surf.blit(t, (box.centerx - t.get_width() // 2, box.y + 24))
        lines = [
            "[ESC] Continuar partida",
            "[R]   Reiniciar operación (5:00)",
            f"[M]   Audio: {'SILENCIADO' if muted else 'ACTIVADO'}",
            "[Q]   Salir del juego",
        ]
        for i, line in enumerate(lines):
            surf.blit(self.font_md.render(line, True, (240, 244, 250)), (box.x + 56, box.y + 100 + i * 42))

    def render_result(self, surf: pygame.Surface, game_state: GameState) -> None:
        surf.fill((0, 0, 0, 0))
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((10, 12, 24, 145))
        surf.blit(veil, (0, 0))

        won = game_state.status == GameStatus.VICTORY
        box = pygame.Rect(150, 96, self.width - 300, 520)
        border = (255, 224, 72) if won else (245, 78, 86)
        bg = (22, 34, 62, 225) if won else (52, 16, 24, 232)
        self._draw_panel(surf, box, bg, border=border, border_w=5)

        if won:
            h1 = self.font_title.render("¡EXAMEN FINAL CANCELADO!", True, (255, 232, 86))
            h2 = self.font_lg.render(
                "«Tres personas hacen un tigre» — ¡Tu rumor se volvió realidad en toda la UNI!",
                True,
                (235, 248, 255),
            )
            elapsed = int(game_state.elapsed_time)
            rank = (
                "RANGO S — LEYENDA DE LA UNI"
                if game_state.chamuyo_hp >= 75 and elapsed <= 180
                else "RANGO A — MAESTRO DEL CHAMUYO"
                if game_state.chamuyo_hp >= 40
                else "RANGO B — CACHIMBO SOBREVIVIENTE"
            )
            stats = [
                f"Tiempo total:        {elapsed // 60:02d}:{elapsed % 60:02d} (límite 05:00)",
                f"Chamuyo HP restante: {game_state.chamuyo_hp}/{MAX_HP}",
                f"Tigres completados:  {game_state.tigers_collected}/3",
                f"Calificación final:  {rank}",
            ]
        else:
            h1 = self.font_title.render("¡GAME OVER — TOCA RENDIR EL FINAL!", True, (255, 110, 115))
            reason_msg = (
                "¡Se acabaron los 5:00 minutos! El profesor cerró la puerta y repartió el examen."
                if game_state.defeat_reason == DefeatReason.TIMEOUT
                else "¡Tu Chamuyo HP cayó a 0! Nadie te creyó y te sentaron en primera fila."
            )
            h2 = self.font_lg.render(reason_msg, True, (255, 230, 230))
            stats = [
                f"Tiempo restante:     {game_state.formatted_clock()}",
                f"Chamuyo HP restante: {game_state.chamuyo_hp}/{MAX_HP}",
                f"Tigres logrados:     {game_state.tigers_collected}/3",
                "Consejo: Sigue la flecha celeste arriba para ir directo a cada estación.",
            ]

        surf.blit(h1, (box.centerx - h1.get_width() // 2, box.y + 38))
        surf.blit(h2, (box.centerx - h2.get_width() // 2, box.y + 112))

        for i, st in enumerate(stats):
            surf.blit(self.font_md.render(st, True, (245, 245, 252)), (box.x + 100, box.y + 190 + i * 44))

        prompt = self.font_xl.render("[ ENTER / R ] Jugar otra vez     •     [ ESC ] Salir", True, (255, 238, 130))
        surf.blit(prompt, (box.centerx - prompt.get_width() // 2, box.bottom - 88))
