"""Core game rules and state for Operación Tigre: Final de Gráfica.

Theme: "Tres personas hacen un tigre" — fabricate 3 interlocking pillars of a viral
rumor within 5:00 minutes without letting Chamuyo HP reach 0.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum

MAX_DURATION_SECONDS: float = 300.0
MAX_HP: int = 100
HUB_COOLING_PER_SECOND: float = 0.4
TIGER_REWARD_HP: int = 25
TIGER_LABELS: tuple[str, str, str] = (
    "Rumor Oficial (Keiko)",
    "Foto Viral (UNIBOT)",
    "Audio del Delegado",
)
OBJECTIVE_HINTS: tuple[str, str, str, str] = (
    "1/3: Ve al Mural del Salón (!) y difunde el feriado",
    "2/3: Ve a la PC del Salón (!) y abre UNIBOT",
    "3/3: Sube al Estrado (!) y convence al Delegado",
    "¡TRES PERSONAS HACEN UN TIGRE! EXAMEN CANCELADO",
)


def shuffled_round(spec: dict, rng: random.Random) -> dict:
    order = list(range(len(spec["options"])))
    rng.shuffle(order)
    return {
        **spec,
        "options": tuple(spec["options"][i] for i in order),
        "correct_index": order.index(spec["correct_index"]),
    }


class GameStatus(str, Enum):
    TITLE = "TITLE"
    PLAYING = "PLAYING"
    VICTORY = "VICTORY"
    DEFEAT = "DEFEAT"


class DefeatReason(str, Enum):
    TIMEOUT = "TIMEOUT"
    ZERO_HP = "ZERO_HP"


@dataclass
class GameState:
    time_remaining: float = MAX_DURATION_SECONDS
    chamuyo_hp: int = MAX_HP
    tigers: list[bool] = field(default_factory=lambda: [False, False, False])
    status: GameStatus = GameStatus.TITLE
    defeat_reason: DefeatReason | None = None
    elapsed_time: float = 0.0
    rng: random.Random = field(default_factory=random.Random, repr=False)
    _cooling: float = field(default=0.0, repr=False)

    @property
    def tigers_collected(self) -> int:
        return sum(1 for t in self.tigers if t)

    @property
    def active_act_index(self) -> int:
        for idx, done in enumerate(self.tigers):
            if not done:
                return idx
        return 3

    def next_objective_label(self) -> str:
        return OBJECTIVE_HINTS[self.active_act_index]

    def formatted_clock(self) -> str:
        secs = max(0, int(self.time_remaining + 0.999))
        return f"{secs // 60:02d}:{secs % 60:02d}"

    def start_game(self) -> None:
        self.reset(start_immediately=True)

    def reset(self, *, start_immediately: bool = False) -> None:
        self.time_remaining = MAX_DURATION_SECONDS
        self.chamuyo_hp = MAX_HP
        self.tigers = [False, False, False]
        self.defeat_reason = None
        self.elapsed_time = 0.0
        self._cooling = 0.0
        self.status = GameStatus.PLAYING if start_immediately else GameStatus.TITLE

    def tick(self, dt: float) -> None:
        if self.status != GameStatus.PLAYING or dt <= 0.0:
            return
        self.elapsed_time += dt
        self.time_remaining = max(0.0, self.time_remaining - dt)
        if self.time_remaining <= 0.0:
            self.status = GameStatus.DEFEAT
            self.defeat_reason = DefeatReason.TIMEOUT

    def cool_rumor(self, dt: float) -> None:
        if self.status != GameStatus.PLAYING or dt <= 0.0:
            return
        self._cooling += HUB_COOLING_PER_SECOND * dt
        whole = int(self._cooling)
        if whole:
            self._cooling -= whole
            self.apply_damage(whole)

    def apply_damage(self, amount: int) -> None:
        if self.status != GameStatus.PLAYING or amount <= 0:
            return
        self.chamuyo_hp = max(0, self.chamuyo_hp - int(amount))
        if self.chamuyo_hp <= 0:
            self.status = GameStatus.DEFEAT
            self.defeat_reason = DefeatReason.ZERO_HP

    def heal(self, amount: int) -> None:
        if self.status != GameStatus.PLAYING or amount <= 0:
            return
        self.chamuyo_hp = min(MAX_HP, self.chamuyo_hp + int(amount))

    def complete_tiger(self, index: int) -> None:
        if index < 0 or index >= len(self.tigers):
            raise ValueError(f"Tiger index must be in 0..2, got {index}")
        if self.status != GameStatus.PLAYING:
            return
        self.tigers[index] = True
        self.heal(TIGER_REWARD_HP)
        if all(self.tigers):
            self.status = GameStatus.VICTORY
            self.defeat_reason = None
