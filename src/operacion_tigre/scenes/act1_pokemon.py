"""Act 1: Game Boy Pokémon-style 2D turn-based battle vs. Wild KEIKO.

Pure state machine (`PokemonBattleLogic`) is decoupled from PyGame rendering
(`Act1PokemonScene`) so unit tests can verify all combat rules deterministically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.game_state import MAX_HP, GameState, GameStatus


# Classic Game Boy DMG 4-shade palette
GB_DARKEST = (15, 56, 15)
GB_DARK = (48, 98, 48)
GB_LIGHT = (139, 172, 15)
GB_LIGHTEST = (155, 188, 15)


@dataclass(frozen=True)
class BattleMove:
    name: str
    desc: str
    damage: int
    heal: int = 0
    cooldown: int = 0
    weaken_enemy: bool = False


MOVES: tuple[BattleMove, ...] = (
    BattleMove("CADENA WHATSAPP", "Reenvía el rumor a 5 grupos (28 daño)", damage=28),
    BattleMove("STICKER FERIADO", "Baja el ataque de Keiko (24 daño)", damage=24, weaken_enemy=True),
    BattleMove("DOMINIO: FERIADO", "Golpe anime masivo (46 daño, 2 turnos CD)", damage=46, cooldown=2),
    BattleMove("INKA KOLA HELADA", "Recupera +30 HP de Chamuyo (máx 2 usos)", damage=0, heal=30),
)

KEIKO_ATTACKS: tuple[tuple[str, int], ...] = (
    ("¡COMUNICADO OFICIAL!", 14),
    ("¡REVISIÓN DE ASISTENCIA!", 16),
    ("¡CONFERENCIA DE PRENSA!", 13),
)


class PokemonBattleLogic:
    """Deterministic logic for Act 1 Pokémon-style battle."""

    def __init__(self, game_state: GameState) -> None:
        self.game_state = game_state
        self.enemy_max_hp = 100
        self.enemy_hp = 100
        self.domain_cooldown = 0
        self.heal_uses = 0
        self.max_heal_uses = 2
        self.turn_count = 0
        self.enemy_weakened = False
        self.finished = False
        self.won = False
        self.log_line_1 = "¡CUIDADO! ¡ESTABA DETRÁS DE TI!"
        self.log_line_2 = "¡Un KEIKO salvaje apareció para desmentir el feriado!"

    def player_choose_move(self, move_index: int) -> dict:
        if self.finished:
            return {"blocked": True, "reason": "finished"}
        if not (0 <= move_index < len(MOVES)):
            return {"blocked": True, "reason": "invalid"}

        move = MOVES[move_index]
        if move_index == 2 and self.domain_cooldown > 0:
            self.log_line_1 = f"¡DOMINIO: FERIADO en enfriamiento ({self.domain_cooldown} turnos)!"
            self.log_line_2 = "Elige otro ataque mientras recargas energía."
            return {"blocked": True, "reason": "cooldown"}

        if move_index == 3 and self.heal_uses >= self.max_heal_uses:
            self.log_line_1 = "¡Se te acabó la Inka Kola!"
            self.log_line_2 = "Ataca con tu chamuyo antes de que sea tarde."
            return {"blocked": True, "reason": "no_heals"}

        # Decrement existing cooldown at the start of a valid turn
        if self.domain_cooldown > 0:
            self.domain_cooldown -= 1

        damage_to_enemy = 0
        healed = 0
        if move.heal > 0:
            self.heal_uses += 1
            self.game_state.heal(move.heal)
            healed = move.heal
            self.log_line_1 = f"¡Tomaste INKA KOLA! +{move.heal} HP de Chamuyo."
        else:
            damage_to_enemy = move.damage
            self.enemy_hp = max(0, self.enemy_hp - damage_to_enemy)
            if move.cooldown > 0:
                self.domain_cooldown = move.cooldown
            if move.weaken_enemy:
                self.enemy_weakened = True
            self.log_line_1 = f"¡Usaste {move.name}! (-{damage_to_enemy} HP a KEIKO)"

        # Check victory immediately before enemy counterattacks
        if self.enemy_hp <= 0:
            self.finished = True
            self.won = True
            self.log_line_2 = "¡KEIKO se volvió viral! ¡Conseguiste el 1er TIGRE!"
            return {
                "blocked": False,
                "damage_to_enemy": damage_to_enemy,
                "damage_to_player": 0,
                "healed": healed,
                "won": True,
            }

        # Enemy counterattack
        atk_name, base_dmg = KEIKO_ATTACKS[self.turn_count % len(KEIKO_ATTACKS)]
        dmg_player = max(6, base_dmg - 6) if self.enemy_weakened else base_dmg
        self.enemy_weakened = False
        self.turn_count += 1
        self.game_state.apply_damage(dmg_player)

        if self.game_state.status == GameStatus.DEFEAT:
            self.finished = True
            self.won = False
            self.log_line_2 = f"KEIKO usó {atk_name} (-{dmg_player} HP). ¡Nadie te creyó!"
        else:
            self.log_line_2 = f"KEIKO contraatacó con {atk_name} (-{dmg_player} HP)."

        return {
            "blocked": False,
            "damage_to_enemy": damage_to_enemy,
            "damage_to_player": dmg_player,
            "healed": healed,
            "won": False,
        }


class Act1PokemonScene:
    """Retro Game Boy Pokémon battle visual & input controller."""

    def __init__(self, width: int, height: int, game_state: GameState, audio: RetroAudio) -> None:
        self.width = width
        self.height = height
        self.logic = PokemonBattleLogic(game_state)
        self.audio = audio
        self.selected = 0
        self.time_sec = 0.0
        self.shake_timer = 0.0
        self.enemy_flash_timer = 0.0
        self.player_flash_timer = 0.0
        self.domain_flash_timer = 0.0
        self.exit_delay = 0.0
        self.ready_to_exit = False
        self.button_rects: list[pygame.Rect] = []

        self.font_lg = pygame.font.SysFont("monospace", 30, bold=True)
        self.font_md = pygame.font.SysFont("monospace", 22, bold=True)
        self.font_sm = pygame.font.SysFont("monospace", 18, bold=True)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.logic.finished:
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                self.ready_to_exit = True
            return

        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_1, pygame.K_KP1):
                self._trigger_move(0)
            elif event.key in (pygame.K_2, pygame.K_KP2):
                self._trigger_move(1)
            elif event.key in (pygame.K_3, pygame.K_KP3):
                self._trigger_move(2)
            elif event.key in (pygame.K_4, pygame.K_KP4):
                self._trigger_move(3)
            elif event.key in (pygame.K_LEFT, pygame.K_a):
                self.selected = (self.selected - 1) % 4
                self.audio.play("blip")
            elif event.key in (pygame.K_RIGHT, pygame.K_d):
                self.selected = (self.selected + 1) % 4
                self.audio.play("blip")
            elif event.key in (pygame.K_UP, pygame.K_w):
                self.selected = (self.selected - 2) % 4
                self.audio.play("blip")
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                self.selected = (self.selected + 2) % 4
                self.audio.play("blip")
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_e):
                self._trigger_move(self.selected)

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            for i, rect in enumerate(self.button_rects):
                if rect.collidepoint(mx, my):
                    self.selected = i
                    self._trigger_move(i)
                    break

    def _trigger_move(self, idx: int) -> None:
        res = self.logic.player_choose_move(idx)
        if res.get("blocked"):
            self.audio.play("hurt")
            return
        if idx == 2:
            self.domain_flash_timer = 0.45
            self.shake_timer = 0.35
            self.enemy_flash_timer = 0.45
            self.audio.play("protesto")
        elif res.get("healed", 0) > 0:
            self.audio.play("heal")
        else:
            self.enemy_flash_timer = 0.30
            self.shake_timer = 0.18
            self.audio.play("hit")

        if res.get("damage_to_player", 0) > 0:
            self.player_flash_timer = 0.28

        if self.logic.finished:
            self.exit_delay = 1.6
            if self.logic.won:
                self.audio.play("tiger")
            else:
                self.audio.play("gameover")

    def update(self, dt: float) -> None:
        self.time_sec += dt
        self.shake_timer = max(0.0, self.shake_timer - dt)
        self.enemy_flash_timer = max(0.0, self.enemy_flash_timer - dt)
        self.player_flash_timer = max(0.0, self.player_flash_timer - dt)
        self.domain_flash_timer = max(0.0, self.domain_flash_timer - dt)
        if self.logic.finished:
            self.exit_delay -= dt
            if self.exit_delay <= 0.0:
                self.ready_to_exit = True

    def _draw_gb_box(self, surf: pygame.Surface, rect: pygame.Rect) -> None:
        pygame.draw.rect(surf, GB_LIGHTEST, rect)
        pygame.draw.rect(surf, GB_DARKEST, rect, 5)
        inner = rect.inflate(-12, -12)
        pygame.draw.rect(surf, GB_DARK, inner, 3)

    def _draw_hp_bar(
        self, surf: pygame.Surface, x: int, y: int, w: int, hp: int, max_hp: int, label: str
    ) -> None:
        txt = self.font_md.render(f"{label}  HP {hp:3d}/{max_hp}", True, GB_DARKEST)
        surf.blit(txt, (x, y))
        bar_rect = pygame.Rect(x, y + 30, w, 20)
        pygame.draw.rect(surf, GB_DARKEST, bar_rect, 3)
        fill_w = int((w - 8) * max(0.0, min(1.0, hp / float(max_hp))))
        if fill_w > 0:
            color = GB_DARK if hp > 35 else GB_DARKEST
            pygame.draw.rect(surf, color, pygame.Rect(x + 4, y + 34, fill_w, 12))

    def _draw_keiko_sprite(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        if self.enemy_flash_timer > 0 and int(self.time_sec * 30) % 2 == 0:
            return
        bob = int(math.sin(self.time_sec * 4.2) * 5)
        cy += bob
        # Platform ellipse
        pygame.draw.ellipse(surf, GB_LIGHT, (cx - 125, cy + 75, 250, 48))
        pygame.draw.ellipse(surf, GB_DARK, (cx - 125, cy + 75, 250, 48), 4)
        # Pixelated retro portrait of Wild KEIKO (bob hair, blazer, fierce eyes, megaphone)
        pygame.draw.rect(surf, GB_DARKEST, (cx - 58, cy - 82, 116, 102))  # hair silhouette
        pygame.draw.rect(surf, GB_LIGHTEST, (cx - 38, cy - 62, 76, 68))  # face
        pygame.draw.rect(surf, GB_DARKEST, (cx - 26, cy - 42, 16, 8))    # left brow/eye
        pygame.draw.rect(surf, GB_DARKEST, (cx + 10, cy - 42, 16, 8))    # right brow/eye
        pygame.draw.rect(surf, GB_DARK, (cx - 14, cy - 16, 28, 10))      # determined mouth
        # Blazer & lapel ("K" badge)
        pygame.draw.rect(surf, GB_DARK, (cx - 64, cy + 6, 128, 86))
        pygame.draw.polygon(surf, GB_LIGHTEST, [(cx - 20, cy + 6), (cx + 20, cy + 6), (cx, cy + 44)])
        k_txt = self.font_md.render("K", True, GB_LIGHTEST)
        surf.blit(k_txt, (cx + 24, cy + 22))
        # Megaphone held out
        pygame.draw.polygon(
            surf, GB_DARKEST, [(cx - 64, cy + 32), (cx - 108, cy + 12), (cx - 108, cy + 56)]
        )

    def _draw_player_sprite(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        if self.player_flash_timer > 0 and int(self.time_sec * 30) % 2 == 0:
            return
        bob = int(math.sin(self.time_sec * 3.2 + 1.0) * 4)
        cy += bob
        pygame.draw.ellipse(surf, GB_LIGHT, (cx - 135, cy + 55, 270, 50))
        pygame.draw.ellipse(surf, GB_DARK, (cx - 135, cy + 55, 270, 50), 4)
        # Cachimbo UNI back sprite (hoodie + UNI letters + backpack)
        pygame.draw.rect(surf, GB_DARKEST, (cx - 52, cy - 86, 104, 72))  # head/hair back
        pygame.draw.rect(surf, GB_DARK, (cx - 76, cy - 16, 152, 92))     # UNI hoodie
        pygame.draw.rect(surf, GB_DARKEST, (cx - 48, cy + 2, 96, 68), 4) # backpack outline
        uni_txt = self.font_lg.render("UNI", True, GB_LIGHTEST)
        surf.blit(uni_txt, (cx - uni_txt.get_width() // 2, cy + 16))

    def render(self, surf: pygame.Surface) -> None:
        surf.fill(GB_LIGHTEST)
        ox = int(math.sin(self.time_sec * 55) * 8) if self.shake_timer > 0 else 0
        oy = int(math.cos(self.time_sec * 48) * 6) if self.shake_timer > 0 else 0

        # Game Boy frame border + top banner
        pygame.draw.rect(surf, GB_DARKEST, (18 + ox, 14 + oy, self.width - 36, self.height - 28), 6)
        header = self.font_md.render(
            "ACTO 1/3 • BATALLA GAME BOY • ¡HAZ QUE EL RUMOR DE FERIADO SE VUELVA REAL!",
            True,
            GB_DARKEST,
        )
        surf.blit(header, (42 + ox, 26 + oy))

        # Domain Expansion dramatic flash
        if self.domain_flash_timer > 0:
            for r in range(60, 520, 70):
                pygame.draw.circle(surf, GB_DARK, (890 + ox, 210 + oy), r, 6)

        # Enemy Status Box (top-left)
        enemy_box = pygame.Rect(56 + ox, 76 + oy, 460, 112)
        self._draw_gb_box(surf, enemy_box)
        self._draw_hp_bar(
            surf, 82 + ox, 98 + oy, 408, self.logic.enemy_hp, self.logic.enemy_max_hp, "KEIKO Lv.99"
        )

        # Player Status Box (mid-right)
        player_box = pygame.Rect(self.width - 520 + ox, 315 + oy, 464, 112)
        self._draw_gb_box(surf, player_box)
        self._draw_hp_bar(
            surf,
            self.width - 494 + ox,
            337 + oy,
            412,
            self.logic.game_state.chamuyo_hp,
            MAX_HP,
            "CACHIMBO UNI Lv.10",
        )

        # Sprites
        self._draw_keiko_sprite(surf, 895 + ox, 190 + oy)
        self._draw_player_sprite(surf, 310 + ox, 360 + oy)

        # Bottom Dialogue + 2x2 Move Menu
        dialog_rect = pygame.Rect(42, 468, self.width - 84, 84)
        self._draw_gb_box(surf, dialog_rect)
        surf.blit(self.font_md.render(self.logic.log_line_1, True, GB_DARKEST), (68, 484))
        surf.blit(self.font_sm.render(self.logic.log_line_2, True, GB_DARK), (68, 516))

        menu_rect = pygame.Rect(42, 560, self.width - 84, 134)
        self._draw_gb_box(surf, menu_rect)

        self.button_rects = []
        col_w = (menu_rect.width - 44) // 2
        for i, move in enumerate(MOVES):
            col = i % 2
            row = i // 2
            bx = menu_rect.x + 18 + col * (col_w + 8)
            by = menu_rect.y + 14 + row * 54
            brect = pygame.Rect(bx, by, col_w, 48)
            self.button_rects.append(brect)

            is_sel = i == self.selected
            disabled = (i == 2 and self.logic.domain_cooldown > 0) or (
                i == 3 and self.logic.heal_uses >= self.logic.max_heal_uses
            )
            bg = GB_DARK if is_sel else GB_LIGHT
            fg = GB_LIGHTEST if is_sel else GB_DARKEST
            pygame.draw.rect(surf, bg, brect)
            pygame.draw.rect(surf, GB_DARKEST, brect, 3)

            tag = f"[{i + 1}] {move.name}"
            if i == 2 and self.logic.domain_cooldown > 0:
                tag += f" (CD:{self.logic.domain_cooldown})"
            elif i == 3:
                tag += f" ({self.logic.max_heal_uses - self.logic.heal_uses} left)"
            arrow = "▶ " if is_sel else "  "
            label_surf = self.font_sm.render(arrow + tag, True, GB_LIGHT if disabled and not is_sel else fg)
            surf.blit(label_surf, (bx + 10, by + 6))
            desc_surf = self.font_sm.render("   " + move.desc[:46], True, fg)
            surf.blit(desc_surf, (bx + 10, by + 26))
