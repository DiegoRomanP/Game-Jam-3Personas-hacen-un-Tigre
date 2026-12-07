"""Act 1: Game Boy Pokémon-style 2D turn-based battle vs. President KEIKO.

Features:
- Authentic 4-shade DMG pixel-art sprites for Wild KEIKO and Cachimbo UNI
- Visible, animated enemy counterattack phase with megaphone soundwave beam & floating damage
- Real loss condition: Keiko hits hard (22-26 dmg) and telegraphs a massive 38-dmg
  "RECONTEO DE ACTAS" super attack every 3rd turn — players must weaken or heal to survive!
- Pure state machine (`PokemonBattleLogic`) decoupled from PyGame rendering for unit tests
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pygame

from operacion_tigre.engine.audio import RetroAudio
from operacion_tigre.game_state import MAX_HP, GameState, GameStatus
from operacion_tigre.scenes.ui_text import render_fitted_text

# Classic Game Boy DMG 4-shade palette
SPRITES_DIR = Path(__file__).resolve().parents[3] / "assets" / "sprites"
BOSS_SCALE = 2

GB_DARKEST = (15, 56, 15)
GB_DARK = (48, 98, 48)
GB_LIGHT = (139, 172, 15)
GB_LIGHTEST = (155, 188, 15)

PALETTE_MAP = {
    ".": None,
    "0": GB_DARKEST,
    "1": GB_DARK,
    "2": GB_LIGHT,
    "3": GB_LIGHTEST,
}

# Detailed 16x16 Game Boy pixel-art sprite: Wild KEIKO (bob haircut, fierce brow, blazer + K pin, megaphone)
KEIKO_PIXELS: tuple[str, ...] = (
    "....00000000....",
    "...0000000000...",
    "..000000000000..",
    "..003333333300..",
    "..003003300300..",
    "..003303303300..",
    "..003333333300..",
    "..003311113300..",
    "...0033333300...",
    ".00.11333311....",
    "0201111331111...",
    "02001111113111..",
    ".00.1111111111..",
    "....1110011111..",
    "....1110011111..",
    "....000..0000...",
)

# Detailed 16x14 Game Boy back-view pixel-art sprite: Cachimbo UNI (hair, hoodie, UNI backpack)
PLAYER_PIXELS: tuple[str, ...] = (
    "....00000000....",
    "...0000000000...",
    "...0000000000...",
    "...0001111000...",
    "....00333300....",
    "..111111111111..",
    ".11100000000111.",
    ".11102222220111.",
    ".11102323230111.",
    ".11102323230111.",
    ".11102222220111.",
    ".11100000000111.",
    "..111111111111..",
    "..00000..00000..",
)


@dataclass(frozen=True)
class BattleMove:
    name: str
    desc: str
    damage: int
    heal: int = 0
    cooldown: int = 0
    weaken_enemy: bool = False


MOVES: tuple[BattleMove, ...] = (
    BattleMove("CADENA WHATSAPP", "Reenvía el rumor (28 daño)", damage=28),
    BattleMove("STICKER FERIADO", "22 daño + reduce 50% próximo golpe", damage=22, weaken_enemy=True),
    BattleMove("DOMINIO: FERIADO", "Golpe anime (48 daño, 2 turnos CD)", damage=48, cooldown=2),
    BattleMove("INKA KOLA HELADA", "Cura +35 HP Chamuyo (máx 2 usos)", damage=0, heal=35),
)

KEIKO_ATTACKS: tuple[tuple[str, int], ...] = (
    ("¡COMUNICADO OFICIAL!", 15),
    ("¡REVISIÓN DE ASISTENCIA!", 18),
    ("¡RECONTEO DE ACTAS (SUPER)!", 30),
)
SUPER_ATTACK = 2
ENRAGE_BONUS = 4
ENRAGE_HEAL = 20


class PokemonBattleLogic:
    """Deterministic logic for Act 1 Pokémon-style battle with real loss condition."""

    def __init__(self, game_state: GameState) -> None:
        self.game_state = game_state
        self.enemy_max_hp = 150
        self.enemy_hp = 150
        self.enraged = False
        self._attack_queue: list[int] = []
        self.domain_cooldown = 0
        self.heal_uses = 0
        self.max_heal_uses = 2
        self.turn_count = 0
        self.enemy_weakened = False
        self.enemy_pending_attack = False
        self.finished = False
        self.won = False
        self.log_line_1 = "¡CUIDADO! ¡ESTABA DETRÁS DE TI!"
        self.log_line_2 = "¡LA PRESIDENTA KEIKO apareció para desmentir el feriado!"

    def _peek_attack(self) -> int:
        if not self._attack_queue:
            order = list(range(len(KEIKO_ATTACKS)))
            self.game_state.rng.shuffle(order)
            self._attack_queue = order
        return self._attack_queue[0]

    @property
    def next_enemy_is_super(self) -> bool:
        return self._peek_attack() == SUPER_ATTACK

    @property
    def next_attack_name(self) -> str:
        return KEIKO_ATTACKS[self._peek_attack()][0]

    def player_choose_move(self, move_index: int, *, auto_counter: bool = True) -> dict:
        if self.finished or self.enemy_pending_attack:
            return {"blocked": True, "reason": "busy_or_finished"}
        if not (0 <= move_index < len(MOVES)):
            return {"blocked": True, "reason": "invalid"}

        move = MOVES[move_index]
        if move_index == 2 and self.domain_cooldown > 0:
            self.log_line_1 = f"¡DOMINIO: FERIADO en enfriamiento ({self.domain_cooldown} turnos)!"
            self.log_line_2 = "Elige otro movimiento mientras recargas energía."
            return {"blocked": True, "reason": "cooldown"}

        if move_index == 3 and self.heal_uses >= self.max_heal_uses:
            self.log_line_1 = "¡Se te acabó la Inka Kola!"
            self.log_line_2 = "Usa tus ataques o debilita el próximo golpe de KEIKO."
            return {"blocked": True, "reason": "no_heals"}

        if self.domain_cooldown > 0:
            self.domain_cooldown -= 1

        damage_to_enemy = 0
        healed = 0
        if move.heal > 0:
            self.heal_uses += 1
            self.game_state.heal(move.heal)
            healed = move.heal
            self.log_line_1 = f"¡Tomaste INKA KOLA HELADA! (+{move.heal} HP de Chamuyo)"
        else:
            damage_to_enemy = move.damage
            self.enemy_hp = max(0, self.enemy_hp - damage_to_enemy)
            if move.cooldown > 0:
                self.domain_cooldown = move.cooldown
            if move.weaken_enemy:
                self.enemy_weakened = True
                self.log_line_1 = f"¡Usaste {move.name}! (-{damage_to_enemy} HP y debilitas a KEIKO)"
            else:
                self.log_line_1 = f"¡Usaste {move.name}! (-{damage_to_enemy} HP a KEIKO)"

        if not self.enraged and 0 < self.enemy_hp <= self.enemy_max_hp // 2:
            self.enraged = True
            self.enemy_hp += ENRAGE_HEAL
            self.log_line_1 = f"¡INDULTO PRESIDENCIAL! KEIKO recupera {ENRAGE_HEAL} HP y se enfurece."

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

        self.enemy_pending_attack = True
        if auto_counter:
            enemy_res = self.execute_enemy_turn()
            return {
                "blocked": False,
                "damage_to_enemy": damage_to_enemy,
                "damage_to_player": enemy_res["damage_to_player"],
                "healed": healed,
                "won": False,
            }

        self.log_line_2 = "¡KEIKO prepara su contraataque...!"
        return {
            "blocked": False,
            "damage_to_enemy": damage_to_enemy,
            "damage_to_player": 0,
            "healed": healed,
            "won": False,
            "enemy_pending": True,
        }

    def execute_enemy_turn(self) -> dict:
        """Resolve Keiko's counterattack (separate phase for animated UI feedback)."""
        if not self.enemy_pending_attack or self.finished:
            return {"damage_to_player": 0, "attack_name": ""}

        self.enemy_pending_attack = False
        atk_name, base_dmg = KEIKO_ATTACKS[self._peek_attack()]
        self._attack_queue.pop(0)
        base_dmg += ENRAGE_BONUS if self.enraged else 0
        dmg_player = max(8, base_dmg // 2) if self.enemy_weakened else base_dmg
        weakened_tag = " (¡debilitado!)" if self.enemy_weakened else ""
        self.enemy_weakened = False
        self.turn_count += 1
        self.game_state.apply_damage(dmg_player)

        if self.game_state.status == GameStatus.DEFEAT:
            self.finished = True
            self.won = False
            self.log_line_1 = f"¡KEIKO usó {atk_name} (-{dmg_player} HP)!"
            self.log_line_2 = "¡Tu Chamuyo HP cayó a 0! ¡KEIKO desmintió tu feriado!"
        else:
            next_warn = " ¡CUIDADO: viene SUPER ATAQUE!" if self.next_enemy_is_super else f" Próximo: {self.next_attack_name}"
            self.log_line_2 = f"KEIKO contraatacó: {atk_name} (-{dmg_player} HP{weakened_tag}).{next_warn}"

        return {"damage_to_player": dmg_player, "attack_name": atk_name}


class Act1PokemonScene:
    """Retro Game Boy Pokémon battle visual & input controller."""

    def __init__(self, width: int, height: int, game_state: GameState, audio: RetroAudio) -> None:
        self.width = width
        self.height = height
        self.logic = PokemonBattleLogic(game_state)
        self.audio = audio
        self.boss_frames = self._load_boss_frames()
        self.selected = 0
        self.time_sec = 0.0
        self.shake_timer = 0.0
        self.enemy_flash_timer = 0.0
        self.player_flash_timer = 0.0
        self.domain_flash_timer = 0.0
        self.enemy_beam_timer = 0.0
        self.enemy_turn_delay = 0.0
        self.float_texts: list[list] = []  # [x, y, text, timer]
        self.exit_delay = 0.0
        self.ready_to_exit = False
        self.button_rects: list[pygame.Rect] = []

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.logic.finished:
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                self.ready_to_exit = True
            return

        if self.logic.enemy_pending_attack:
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
        res = self.logic.player_choose_move(idx, auto_counter=False)
        if res.get("blocked"):
            self.audio.play("hurt")
            return
        if idx == 2:
            self.domain_flash_timer = 0.50
            self.shake_timer = 0.35
            self.enemy_flash_timer = 0.45
            self.audio.play("protesto")
            self.float_texts.append([900, 145, f"-{res['damage_to_enemy']} HP!", 1.1])
        elif res.get("healed", 0) > 0:
            self.audio.play("heal")
            self.float_texts.append([310, 290, f"+{res['healed']} HP", 1.1])
        else:
            self.enemy_flash_timer = 0.32
            self.shake_timer = 0.18
            self.audio.play("hit")
            self.float_texts.append([900, 145, f"-{res['damage_to_enemy']} HP", 1.1])

        if res.get("enemy_pending"):
            self.enemy_turn_delay = 0.62

        if self.logic.finished:
            self.exit_delay = 1.6
            self.audio.play("tiger" if self.logic.won else "gameover")

    def update(self, dt: float) -> None:
        self.time_sec += dt
        self.shake_timer = max(0.0, self.shake_timer - dt)
        self.enemy_flash_timer = max(0.0, self.enemy_flash_timer - dt)
        self.player_flash_timer = max(0.0, self.player_flash_timer - dt)
        self.domain_flash_timer = max(0.0, self.domain_flash_timer - dt)
        self.enemy_beam_timer = max(0.0, self.enemy_beam_timer - dt)

        for ft in self.float_texts:
            ft[1] -= 36 * dt
            ft[3] -= dt
        self.float_texts = [ft for ft in self.float_texts if ft[3] > 0]

        # Trigger animated Keiko counterattack after brief dramatic beat!
        if self.logic.enemy_pending_attack and not self.logic.finished:
            self.enemy_turn_delay -= dt
            if self.enemy_turn_delay <= 0.0:
                res = self.logic.execute_enemy_turn()
                dmg = res["damage_to_player"]
                self.enemy_beam_timer = 0.48
                self.player_flash_timer = 0.40
                self.shake_timer = 0.32
                self.audio.play("hurt")
                self.float_texts.append([310, 280, f"-{dmg} HP!", 1.25])
                if self.logic.finished:
                    self.exit_delay = 1.8
                    self.audio.play("gameover")

        if self.logic.finished:
            self.exit_delay -= dt
            if self.exit_delay <= 0.0:
                self.ready_to_exit = True

    def _draw_gb_box(self, surf: pygame.Surface, rect: pygame.Rect) -> None:
        pygame.draw.rect(surf, GB_LIGHTEST, rect)
        pygame.draw.rect(surf, GB_DARKEST, rect, 5)
        inner = rect.inflate(-12, -12)
        pygame.draw.rect(surf, GB_DARK, inner, 3)

    def _draw_pixel_sprite(
        self, surf: pygame.Surface, grid: tuple[str, ...], cx: int, cy: int, px: int
    ) -> None:
        rows = len(grid)
        cols = len(grid[0])
        x0 = cx - (cols * px) // 2
        y0 = cy - (rows * px) // 2
        for r, row in enumerate(grid):
            for c, ch in enumerate(row):
                col = PALETTE_MAP.get(ch)
                if col is not None:
                    pygame.draw.rect(surf, col, (x0 + c * px, y0 + r * px, px, px))

    def _draw_hp_bar(
        self, surf: pygame.Surface, x: int, y: int, w: int, hp: int, max_hp: int, label: str
    ) -> None:
        txt = render_fitted_text(f"{label}   HP {hp:3d}/{max_hp}", "monospace", 20, GB_DARKEST, w)
        surf.blit(txt, (x, y))
        bar_rect = pygame.Rect(x, y + 32, w, 20)
        pygame.draw.rect(surf, GB_LIGHT, bar_rect)
        pygame.draw.rect(surf, GB_DARKEST, bar_rect, 3)
        fill_w = int((w - 8) * max(0.0, min(1.0, hp / float(max_hp))))
        if fill_w > 0:
            color = GB_DARK if hp > 35 else GB_DARKEST
            pygame.draw.rect(surf, color, pygame.Rect(x + 4, y + 36, fill_w, 12))

    def _draw_battle_bg(self, surf: pygame.Surface, ox: int, oy: int) -> None:
        # Subtle retro pixel horizon + grass stripes
        pygame.draw.rect(surf, GB_LIGHT, (24 + ox, 62 + oy, self.width - 48, 396))
        for y in range(62, 458, 22):
            pygame.draw.line(surf, GB_LIGHTEST, (24 + ox, y + oy), (self.width - 24 + ox, y + oy), 2)
        # Diagonal Game Boy battle arena bands
        pygame.draw.polygon(
            surf,
            GB_LIGHTEST,
            [(24 + ox, 310 + oy), (self.width - 24 + ox, 180 + oy), (self.width - 24 + ox, 458 + oy), (24 + ox, 458 + oy)],
        )

    @staticmethod
    def _load_boss_frames() -> tuple[pygame.Surface, pygame.Surface] | None:
        try:
            calm, rage = (
                pygame.transform.scale_by(pygame.image.load(str(SPRITES_DIR / name)), BOSS_SCALE)
                for name in ("keiko_boss.png", "keiko_boss_rage.png")
            )
        except (pygame.error, FileNotFoundError):
            return None
        return calm, rage

    def _draw_keiko_sprite(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        if self.enemy_flash_timer > 0 and int(self.time_sec * 30) % 2 == 0:
            return
        lunge = -34 if self.enemy_beam_timer > 0.20 else 0
        bob = int(math.sin(self.time_sec * 4.2) * 5)
        cx += lunge
        cy += bob

        # Textured grass platform
        pygame.draw.ellipse(surf, GB_DARK, (cx - 140, cy + 72, 280, 52))
        pygame.draw.ellipse(surf, GB_LIGHT, (cx - 130, cy + 77, 260, 40))
        pygame.draw.ellipse(surf, GB_DARKEST, (cx - 140, cy + 72, 280, 52), 4)

        # Telegraph warning aura before Super Attack!
        if self.logic.next_enemy_is_super and not self.logic.finished:
            pulse = 92 + int(math.sin(self.time_sec * 12) * 10)
            pygame.draw.circle(surf, GB_DARKEST, (cx, cy), pulse, 4)
            warn = render_fitted_text("¡CARGANDO SUPER!", "monospace", 16, GB_DARKEST, 200)
            surf.blit(warn, (cx - warn.get_width() // 2, cy - 118))

        if self.boss_frames is None:
            self._draw_pixel_sprite(surf, KEIKO_PIXELS, cx, cy, px=11)
            return
        frame = self.boss_frames[1 if self.logic.enraged else 0]
        jitter = int(math.sin(self.time_sec * 37) * 3) if self.logic.enraged else 0
        surf.blit(frame, (cx - frame.get_width() // 2 + jitter, cy + 78 - frame.get_height()))

    def _draw_player_sprite(self, surf: pygame.Surface, cx: int, cy: int) -> None:
        if self.player_flash_timer > 0 and int(self.time_sec * 30) % 2 == 0:
            return
        bob = int(math.sin(self.time_sec * 3.2 + 1.0) * 4)
        cy += bob
        pygame.draw.ellipse(surf, GB_DARK, (cx - 148, cy + 56, 296, 52))
        pygame.draw.ellipse(surf, GB_LIGHT, (cx - 138, cy + 61, 276, 40))
        pygame.draw.ellipse(surf, GB_DARKEST, (cx - 148, cy + 56, 296, 52), 4)
        self._draw_pixel_sprite(surf, PLAYER_PIXELS, cx, cy - 6, px=12)

    def render(self, surf: pygame.Surface) -> None:
        surf.fill(GB_LIGHTEST)
        ox = int(math.sin(self.time_sec * 55) * 9) if self.shake_timer > 0 else 0
        oy = int(math.cos(self.time_sec * 48) * 7) if self.shake_timer > 0 else 0

        self._draw_battle_bg(surf, ox, oy)
        pygame.draw.rect(surf, GB_DARKEST, (18 + ox, 14 + oy, self.width - 36, self.height - 28), 6)

        header = render_fitted_text(
            "ACTO 1/3 • BATALLA GAME BOY • ¡SOBREVIVE Y HAZ VIRAL EL FERIADO!",
            "monospace",
            21,
            GB_DARKEST,
            self.width - 80,
        )
        surf.blit(header, (40 + ox, 26 + oy))

        # Domain Expansion concentric burst
        if self.domain_flash_timer > 0:
            for r in range(60, 520, 68):
                pygame.draw.circle(surf, GB_DARKEST, (895 + ox, 195 + oy), r, 6)

        # Enemy Status Box (top-left)
        enemy_box = pygame.Rect(48 + ox, 74 + oy, 468, 108)
        self._draw_gb_box(surf, enemy_box)
        self._draw_hp_bar(
            surf, 74 + ox, 96 + oy, 416, self.logic.enemy_hp, self.logic.enemy_max_hp, "PDTA. KEIKO Lv.99" + (" FURIA!" if self.logic.enraged else "")
        )

        # Player Status Box (mid-right)
        player_box = pygame.Rect(self.width - 524 + ox, 324 + oy, 476, 108)
        self._draw_gb_box(surf, player_box)
        self._draw_hp_bar(
            surf,
            self.width - 498 + ox,
            346 + oy,
            424,
            self.logic.game_state.chamuyo_hp,
            MAX_HP,
            "CACHIMBO UNI Lv.10",
        )

        # Pixel-Art Sprites
        self._draw_keiko_sprite(surf, 900 + ox, 192 + oy)
        self._draw_player_sprite(surf, 300 + ox, 344 + oy)

        # Keiko Counterattack Soundwave Beam animation!
        if self.enemy_beam_timer > 0:
            t = 1.0 - (self.enemy_beam_timer / 0.48)
            bx = int(800 - 480 * t) + ox
            by = int(200 + 135 * t) + oy
            for r in (16, 30, 46):
                pygame.draw.circle(surf, GB_DARKEST, (bx, by), r, 5)
            pygame.draw.line(surf, GB_DARKEST, (800 + ox, 200 + oy), (bx, by), 6)

        # Floating damage / heal numbers
        for fx, fy, text, _ in self.float_texts:
            ft_surf = render_fitted_text(text, "monospace", 24, GB_DARKEST, 200)
            bg_r = ft_surf.get_rect(center=(int(fx), int(fy))).inflate(12, 6)
            pygame.draw.rect(surf, GB_LIGHTEST, bg_r)
            pygame.draw.rect(surf, GB_DARKEST, bg_r, 3)
            surf.blit(ft_surf, (bg_r.x + 6, bg_r.y + 3))

        # Bottom Dialogue Box (auto-fitted!)
        dialog_rect = pygame.Rect(40, 464, self.width - 80, 86)
        self._draw_gb_box(surf, dialog_rect)
        l1 = render_fitted_text(self.logic.log_line_1, "monospace", 21, GB_DARKEST, dialog_rect.w - 48)
        l2 = render_fitted_text(self.logic.log_line_2, "monospace", 17, GB_DARK, dialog_rect.w - 48)
        surf.blit(l1, (dialog_rect.x + 24, dialog_rect.y + 16))
        surf.blit(l2, (dialog_rect.x + 24, dialog_rect.y + 48))

        # 2x2 Move Menu (zero broken glyphs, Spanish labels, auto-fitted!)
        menu_rect = pygame.Rect(40, 558, self.width - 80, 138)
        self._draw_gb_box(surf, menu_rect)

        self.button_rects = []
        col_w = (menu_rect.w - 48) // 2
        for i, move in enumerate(MOVES):
            col = i % 2
            row = i // 2
            bx = menu_rect.x + 18 + col * (col_w + 12)
            by = menu_rect.y + 14 + row * 56
            brect = pygame.Rect(bx, by, col_w, 50)
            self.button_rects.append(brect)

            is_sel = (i == self.selected) and not self.logic.enemy_pending_attack
            disabled = (i == 2 and self.logic.domain_cooldown > 0) or (
                i == 3 and self.logic.heal_uses >= self.logic.max_heal_uses
            )
            bg = GB_DARK if is_sel else GB_LIGHT
            fg = GB_LIGHTEST if is_sel else GB_DARKEST
            pygame.draw.rect(surf, bg, brect)
            pygame.draw.rect(surf, GB_DARKEST, brect, 3)

            # Crisp vector triangle selector instead of missing Unicode glyph
            if is_sel:
                pygame.draw.polygon(
                    surf, GB_LIGHTEST, [(bx + 10, by + 11), (bx + 20, by + 17), (bx + 10, by + 23)]
                )

            tag = f"[{i + 1}] {move.name}"
            if i == 2 and self.logic.domain_cooldown > 0:
                tag += f" (CD:{self.logic.domain_cooldown})"
            elif i == 3:
                tag += f" ({self.logic.max_heal_uses - self.logic.heal_uses} usos)"

            label_col = GB_LIGHT if (disabled and not is_sel) else fg
            label_surf = render_fitted_text(tag, "monospace", 17, label_col, brect.w - 36)
            desc_surf = render_fitted_text(move.desc, "monospace", 14, fg, brect.w - 36)
            surf.blit(label_surf, (bx + 26, by + 6))
            surf.blit(desc_surf, (bx + 26, by + 28))
