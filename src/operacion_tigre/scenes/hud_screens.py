"""Transparent 2D HUD, Title, Pause, Victory, and Defeat overlays rendered over 3D OpenGL.

Uses auto-fitting and word-wrapping helpers so zero text ever clips or overflows.
"""

from __future__ import annotations

import math

import pygame

from operacion_tigre.game_state import MAX_HP, TIGER_LABELS, DefeatReason, GameState, GameStatus
from operacion_tigre.scenes.campus3d import Station
from operacion_tigre.scenes.ui_text import (
    draw_arrow_icon,
    draw_clock_icon,
    draw_wrapped_text,
    render_fitted_text,
)


DEFEAT_TIPS = (
    "Consejo: Keiko anuncia su próximo ataque. Usa [2] Sticker Feriado contra el Super Ataque y guarda [4] Inka Kola para su FURIA.",
    "Consejo: en UNIBOT dispara primero a los drones morados blindados; cada fuga cuesta 9 HP.",
    "Consejo: en el Duelo las pruebas cambian de orden cada partida; lee antes de objetar, un error cuesta 20 HP.",
)

class HudAndScreens:
    """Renders crisp, properly-fitted Spanish UI overlays onto an RGBA PyGame surface."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.start_btn_rect = pygame.Rect(width // 2 - 280, height - 118, 560, 68)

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
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((10, 8, 22, 138))
        surf.blit(veil, (0, 0))

        # Main Title Box
        top_box = pygame.Rect(88, 34, self.width - 176, 152)
        self._draw_panel(surf, top_box, (52, 12, 24, 232), border=(255, 214, 72), border_w=4)

        t1 = render_fitted_text(
            "OPERACIÓN TIGRE: FINAL DE GRÁFICA",
            "sans",
            48,
            (255, 226, 96),
            top_box.w - 48,
        )
        surf.blit(t1, (top_box.centerx - t1.get_width() // 2, top_box.y + 22))
        sub = render_fitted_text(
            "«Tres personas hacen un tigre»: 5:00 para cancelar el final. Si te detienes, el rumor se enfría.",
            "sans",
            22,
            (248, 242, 232),
            top_box.w - 48,
        )
        surf.blit(sub, (top_box.centerx - sub.get_width() // 2, top_box.y + 98))

        # 3-Act Mission Preview Cards (generous padding + wrapped text)
        cards = [
            (
                "1. RUMOR DE KEIKO",
                "Batalla 2D estilo Pokémon GB",
                "La Presidenta desmiente el feriado: lee su próximo ataque y sobrevive a su FURIA.",
                (148, 200, 48),
            ),
            (
                "2. FOTO DE UNIBOT",
                "IA + Arcade Anti-Verificadores",
                "Fabrica la foto viral del profe y derriba los drones verificadores antes de que la desmientan.",
                (64, 225, 255),
            ),
            (
                "3. EL DELEGADO",
                "Juicio Anime estilo Ace Attorney",
                "El Delegado duda: 11 s por objeción para volverlo el 3er testigo. Un error y el rumor muere.",
                (238, 108, 255),
            ),
        ]
        card_w = 356
        gap = 22
        start_x = (self.width - (card_w * 3 + gap * 2)) // 2
        for i, (head, style, desc, accent) in enumerate(cards):
            crect = pygame.Rect(start_x + i * (card_w + gap), 214, card_w, 198)
            self._draw_panel(surf, crect, (16, 18, 34, 226), border=accent, border_w=3)
            # Accent top bar inside card
            pygame.draw.rect(surf, accent, (crect.x + 16, crect.y + 14, 48, 5), border_radius=3)

            h_s = render_fitted_text(head, "sans", 23, accent, crect.w - 36)
            surf.blit(h_s, (crect.x + 18, crect.y + 26))

            s_s = render_fitted_text(style, "sans", 16, (255, 234, 158), crect.w - 36)
            surf.blit(s_s, (crect.x + 18, crect.y + 64))

            desc_rect = pygame.Rect(crect.x + 18, crect.y + 96, crect.w - 36, crect.h - 110)
            draw_wrapped_text(surf, desc, "sans", 16, (232, 238, 248), desc_rect, min_size=13, bold=False)

        # Controls Strip (fitted cleanly inside box!)
        ctrl_rect = pygame.Rect(88, 440, self.width - 176, 110)
        self._draw_panel(surf, ctrl_rect, (14, 22, 38, 224), border=(128, 178, 228), border_w=2)

        c1 = render_fitted_text(
            "CAMPUS 3D: [W A S D] Caminar  •  [←/→] o Arrastrar Mouse: Girar  •  [E / Espacio] Interactuar",
            "sans",
            19,
            (230, 244, 255),
            ctrl_rect.w - 40,
        )
        c2 = render_fitted_text(
            "MINIJUEGOS 2D: Teclas [1-4], Flechas + [ENTER/ESPACIO] o Clic   |   [M] Audio   |   [ESC] Pausa",
            "sans",
            17,
            (184, 212, 238),
            ctrl_rect.w - 40,
        )
        surf.blit(c1, (ctrl_rect.centerx - c1.get_width() // 2, ctrl_rect.y + 22))
        surf.blit(c2, (ctrl_rect.centerx - c2.get_width() // 2, ctrl_rect.y + 62))

        # Pulsing Start Button (fitted inside button!)
        pulse = int(8 * math.sin(time_sec * 5.0))
        btn = self.start_btn_rect.inflate(pulse, 0)
        self._draw_panel(surf, btn, (176, 30, 48, 246), border=(255, 228, 92), border_w=4)
        btxt = render_fitted_text("[ ENTER / CLIC ] EMPEZAR OPERACIÓN", "sans", 28, (255, 248, 205), btn.w - 36)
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
        top_bar = pygame.Rect(14, 10, self.width - 28, 66)
        self._draw_panel(surf, top_bar, (28, 12, 24, 226), border=(232, 186, 72), border_w=2)

        # Crisp Vector Stopwatch Icon + Countdown Clock
        urgent = game_state.time_remaining <= 60.0
        clock_col = (255, 85, 85) if (urgent and int(time_sec * 4) % 2 == 0) else (255, 238, 130)
        draw_clock_icon(surf, 46, 44, 15, clock_col)
        clk = render_fitted_text(game_state.formatted_clock(), "monospace", 30, clock_col, 118)
        surf.blit(clk, (70, 27))

        # Chamuyo HP Bar
        hp_label = render_fitted_text(
            f"CHAMUYO HP: {game_state.chamuyo_hp}/{MAX_HP}", "sans", 15, (242, 244, 250), 220
        )
        surf.blit(hp_label, (206, 17))
        hp_rect = pygame.Rect(206, 40, 230, 22)
        pygame.draw.rect(surf, (46, 22, 32), hp_rect, border_radius=6)
        fill = int((hp_rect.w - 4) * max(0.0, game_state.chamuyo_hp / float(MAX_HP)))
        hp_col = (68, 232, 134) if game_state.chamuyo_hp > 40 else (246, 82, 74)
        if fill > 0:
            pygame.draw.rect(surf, hp_col, (hp_rect.x + 2, hp_rect.y + 2, fill, hp_rect.h - 4), border_radius=5)
        pygame.draw.rect(surf, (238, 222, 184), hp_rect, 2, border_radius=6)

        # 3 Tiger Progress Pills (cleanly spaced with auto-fit!)
        short_labels = ("1. Keiko (GB)", "2. UNIBOT (IA)", "3. Delegado")
        pill_start_x = 460
        pill_w = 252
        pill_gap = 12
        for i in range(3):
            done = game_state.tigers[i]
            prect = pygame.Rect(pill_start_x + i * (pill_w + pill_gap), 21, pill_w, 44)
            bg = (30, 118, 64, 240) if done else (48, 28, 44, 220)
            bdr = (122, 255, 156) if done else (164, 134, 152)
            self._draw_panel(surf, prect, bg, border=bdr, radius=8, border_w=2)
            status_tag = "OK" if done else f"#{i + 1}"
            text_str = f"[{status_tag}] {short_labels[i]}"
            lbl = render_fitted_text(text_str, "sans", 16, (255, 255, 255), prect.w - 20)
            surf.blit(lbl, (prect.centerx - lbl.get_width() // 2, prect.centery - lbl.get_height() // 2))

        # Directional Objective Compass Pill (wide, crisp vector arrow + auto-fit!)
        obj_rect = pygame.Rect(self.width // 2 - 440, 86, 880, 44)
        self._draw_panel(surf, obj_rect, (18, 30, 54, 222), border=(92, 218, 255), radius=10, border_w=2)
        dist_str = ""
        if guidance is not None:
            rel_ang, dist = guidance
            draw_arrow_icon(surf, obj_rect.x + 28, obj_rect.centery, rel_ang, 12, (255, 232, 92))
            dist_str = f"{dist:.1f}m  •  "
        obj_txt = render_fitted_text(
            dist_str + game_state.next_objective_label(),
            "sans",
            19,
            (234, 248, 255),
            obj_rect.w - 72,
        )
        surf.blit(obj_txt, (obj_rect.x + 52, obj_rect.centery - obj_txt.get_height() // 2))

        # Toast banner (auto-fitted cleanly!)
        if toast_text:
            trect = pygame.Rect(self.width // 2 - 400, 140, 800, 46)
            self._draw_panel(surf, trect, (176, 112, 16, 242), border=(255, 244, 145), border_w=3)
            tt = render_fitted_text(toast_text, "sans", 20, (255, 255, 242), trect.w - 36)
            surf.blit(tt, (trect.centerx - tt.get_width() // 2, trect.centery - tt.get_height() // 2))

        # Context Interaction Prompt when near the active station
        if nearby is not None:
            bob = int(math.sin(time_sec * 6.0) * 4)
            irect = pygame.Rect(self.width // 2 - 310, self.height - 124 + bob, 620, 56)
            self._draw_panel(surf, irect, (178, 30, 48, 244), border=(255, 232, 85), border_w=4)
            itxt = render_fitted_text(nearby.prompt, "sans", 23, (255, 248, 198), irect.w - 36)
            surf.blit(itxt, (irect.centerx - itxt.get_width() // 2, irect.centery - itxt.get_height() // 2))

        # Compact Bottom Controls Bar
        foot = pygame.Rect(14, self.height - 40, self.width - 28, 30)
        self._draw_panel(surf, foot, (14, 16, 28, 195), border=(92, 108, 136), radius=6, border_w=1)
        ft = render_fitted_text(
            "WASD: Moverse   |   ←/→ o Mouse: Girar cámara   |   E / Espacio: Interactuar   |   M: Audio   |   ESC: Pausa",
            "sans",
            15,
            (220, 230, 245),
            foot.w - 32,
        )
        surf.blit(ft, (foot.centerx - ft.get_width() // 2, foot.centery - ft.get_height() // 2))

    def render_pause(self, surf: pygame.Surface, muted: bool) -> None:
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((10, 10, 18, 182))
        surf.blit(veil, (0, 0))
        box = pygame.Rect(self.width // 2 - 270, self.height // 2 - 155, 540, 310)
        self._draw_panel(surf, box, (26, 18, 38, 248), border=(255, 215, 90), border_w=4)
        t = render_fitted_text("PAUSA", "sans", 34, (255, 230, 110), box.w - 40)
        surf.blit(t, (box.centerx - t.get_width() // 2, box.y + 24))
        lines = [
            "[ESC]  Continuar partida",
            "[R]    Reiniciar operación (05:00)",
            f"[M]    Audio: {'SILENCIADO' if muted else 'ACTIVADO'}",
            "[Q]    Salir del juego",
        ]
        for i, line in enumerate(lines):
            ls = render_fitted_text(line, "monospace", 20, (242, 245, 252), box.w - 84)
            surf.blit(ls, (box.x + 56, box.y + 98 + i * 44))

    def render_result(self, surf: pygame.Surface, game_state: GameState) -> None:
        surf.fill((0, 0, 0, 0))
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((10, 12, 24, 152))
        surf.blit(veil, (0, 0))

        won = game_state.status == GameStatus.VICTORY
        box = pygame.Rect(120, 82, self.width - 240, 550)
        border = (255, 224, 72) if won else (245, 78, 86)
        bg = (20, 34, 64, 232) if won else (54, 16, 24, 238)
        self._draw_panel(surf, box, bg, border=border, border_w=5)

        if won:
            h1 = render_fitted_text("¡EXAMEN FINAL CANCELADO!", "sans", 46, (255, 234, 88), box.w - 60)
            h2_str = "«Tres personas hacen un tigre» — ¡Tu rumor se volvió realidad en toda la UNI!"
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
                f"Tigres completados:  {game_state.tigers_collected}/3 ({', '.join(TIGER_LABELS)})",
                f"Calificación final:  {rank}",
            ]
        else:
            h1 = render_fitted_text("¡GAME OVER — TOCA RENDIR EL FINAL!", "sans", 42, (255, 114, 118), box.w - 60)
            h2_str = (
                "¡Se acabaron los 5:00 minutos! El profesor cerró la puerta y repartió el examen."
                if game_state.defeat_reason == DefeatReason.TIMEOUT
                else "¡Tu Chamuyo HP cayó a 0! Nadie te creyó y te sentaron en primera fila."
            )
            stats = [
                f"Tiempo restante:     {game_state.formatted_clock()}",
                f"Chamuyo HP restante: {game_state.chamuyo_hp}/{MAX_HP}",
                f"Tigres logrados:     {game_state.tigers_collected}/3",
                DEFEAT_TIPS[min(game_state.tigers_collected, 2)],
            ]

        surf.blit(h1, (box.centerx - h1.get_width() // 2, box.y + 34))
        sub_rect = pygame.Rect(box.x + 48, box.y + 106, box.w - 96, 62)
        draw_wrapped_text(surf, h2_str, "sans", 22, (240, 246, 255), sub_rect, halign="center", valign="center")

        for i, st in enumerate(stats):
            s_rect = pygame.Rect(box.x + 76, box.y + 190 + i * 54, box.w - 152, 48)
            draw_wrapped_text(surf, st, "monospace", 18, (246, 246, 252), s_rect, min_size=14)

        prompt = render_fitted_text(
            "[ ENTER / R ] Jugar otra vez     •     [ ESC ] Salir",
            "sans",
            28,
            (255, 238, 130),
            box.w - 80,
        )
        surf.blit(prompt, (box.centerx - prompt.get_width() // 2, box.bottom - 76))
