"""Procedural retro SFX and soft electric-piano BGM loops using numpy + pygame.mixer.

Works 100% offline without external copyrighted audio files, and degrades
gracefully if no sound device is present (e.g., headless CI or muted laptops).
"""

from __future__ import annotations

import numpy as np
import pygame

Chord = tuple[int, ...]

BGM_SPECS: dict[str, tuple[float, float, tuple[Chord, ...], tuple[int, ...]]] = {
    "campus": (293.66, 0.18, ((0, 4, 7, 11), (-3, 0, 4, 7), (-7, -3, 0, 4), (-5, -1, 2, 5)), (0, 2, 4, 3, 1, 3, 2, 4)),
    "pokemon": (349.23, 0.11, ((0, 4, 7, 11), (5, 9, 12, 16), (2, 5, 9, 12), (7, 11, 14, 17)), (0, 1, 2, 3, 4, 3, 2, 1, 0, 2, 1, 3, 2, 4, 3, 1)),
    "unibot": (233.08, 0.12, ((0, 4, 7, 11), (2, 6, 9, 14), (-3, 0, 4, 7), (-5, 0, 2, 7)), (0, 2, 1, 3, 2, 4, 3, 5, 4, 2, 3, 1)),
    "duel": (277.18, 0.10, ((0, 3, 7, 10), (-4, 0, 3, 7), (3, 7, 10, 14), (-2, 2, 5, 9)), (0, 1, 2, 3, 2, 1, 2, 4, 0, 2, 1, 3, 4, 3, 2, 1)),
}


def _voice(freq: float, dur: float, sample_rate: int, decay: float, bright: float) -> np.ndarray:
    t = np.arange(int(sample_rate * dur)) / sample_rate
    w = 2.0 * np.pi * freq * t
    tone = np.sin(w) + bright * np.sin(2.0 * w) + 0.5 * bright * bright * np.sin(3.0 * w)
    env = np.minimum(1.0, t / 0.012) * np.exp(-decay * t)
    fade = np.clip((dur - t) / 0.02, 0.0, 1.0)
    return (tone * env * fade).astype(np.float32)


def _place(buf: np.ndarray, start: int, sig: np.ndarray, gain: float) -> None:
    idx = (start + np.arange(sig.size)) % buf.size
    np.add.at(buf, idx, sig * gain)


def compose_loop(
    root_hz: float,
    step: float,
    progression: tuple[Chord, ...],
    pattern: tuple[int, ...],
    sample_rate: int = 22050,
) -> np.ndarray:
    steps = len(progression) * len(pattern)
    step_n = int(sample_rate * step)
    buf = np.zeros(step_n * steps, dtype=np.float32)
    rng = np.random.default_rng(7)
    hat = (rng.uniform(-1.0, 1.0, step_n // 3) * np.exp(-np.linspace(0.0, 9.0, step_n // 3))).astype(np.float32)
    for ci, chord in enumerate(progression):
        bar = ci * len(pattern) * step_n
        bass = root_hz / 2.0 * 2.0 ** (chord[0] / 12.0)
        _place(buf, bar, _voice(bass, step * len(pattern), sample_rate, 0.9, 0.15), 0.55)
        for tone in chord[1:]:
            pad = root_hz * 2.0 ** (tone / 12.0)
            _place(buf, bar, _voice(pad, step * len(pattern), sample_rate, 0.6, 0.05), 0.10)
        for si, deg in enumerate(pattern):
            semis = chord[deg % len(chord)] + 12 * (deg // len(chord)) + 12
            note = root_hz * 2.0 ** (semis / 12.0)
            accent = 0.32 if si % 4 == 0 else 0.22
            _place(buf, bar + si * step_n, _voice(note, step * 3.0, sample_rate, 3.2, 0.25), accent)
            if si % 2 == 1:
                _place(buf, bar + si * step_n, hat, 0.035)
    return buf / max(1e-6, float(np.abs(buf).max()))


class RetroAudio:
    """Generates retro SFX and short loopable BGM tracks on the fly."""

    SAMPLE_RATE = 22050

    def __init__(self) -> None:
        self.enabled = False
        self.muted = False
        self._sfx: dict[str, pygame.mixer.Sound] = {}
        self._bgm_channel: pygame.mixer.Channel | None = None
        self._bgm_tracks: dict[str, pygame.mixer.Sound] = {}
        self._current_bgm: str | None = None

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=self.SAMPLE_RATE, size=-16, channels=2, buffer=512)
            self.enabled = True
            self._build_library()
            self._bgm_channel = pygame.mixer.Channel(0)
        except Exception:
            self.enabled = False

    def _to_sound(self, mono: np.ndarray, volume: float = 0.28) -> pygame.mixer.Sound:
        clipped = np.clip(mono * volume, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(stereo)

    def _tone(
        self,
        freq: float,
        dur: float,
        wave: str = "square",
        decay: float = 1.0,
    ) -> np.ndarray:
        n = max(1, int(self.SAMPLE_RATE * dur))
        t = np.linspace(0.0, dur, n, endpoint=False)
        if freq <= 0:
            return np.zeros(n, dtype=np.float32)
        phase = 2.0 * np.pi * freq * t
        if wave == "square":
            sig = np.sign(np.sin(phase))
        elif wave == "triangle":
            sig = 2.0 * np.abs(2.0 * (t * freq - np.floor(t * freq + 0.5))) - 1.0
        elif wave == "noise":
            rng = np.random.default_rng(42)
            sig = rng.uniform(-1.0, 1.0, n)
        else:
            sig = np.sin(phase)
        env = np.exp(-decay * t / max(dur, 1e-4))
        return (sig * env).astype(np.float32)

    def _seq(self, notes: list[tuple[float, float]], wave: str = "square") -> np.ndarray:
        return np.concatenate([self._tone(f, d, wave=wave, decay=1.4) for f, d in notes])

    def _build_library(self) -> None:
        self._sfx["confirm"] = self._to_sound(self._seq([(523.25, 0.06), (783.99, 0.09)]), 0.25)
        self._sfx["move"] = self._to_sound(self._tone(660.0, 0.035, "triangle", 2.0), 0.20)
        self._sfx["hit"] = self._to_sound(
            self._seq([(180.0, 0.06), (110.0, 0.12)], "noise") + self._tone(140.0, 0.18, "square", 3.0),
            0.30,
        )
        self._sfx["super"] = self._to_sound(
            self._seq([(440.0, 0.05), (587.3, 0.05), (880.0, 0.07), (1174.6, 0.14)]),
            0.30,
        )
        self._sfx["heal"] = self._to_sound(
            self._seq([(523.25, 0.07), (659.25, 0.07), (783.99, 0.07), (1046.5, 0.14)], "triangle"),
            0.28,
        )
        self._sfx["protest"] = self._to_sound(
            self._seq([(330.0, 0.05), (493.88, 0.05), (659.25, 0.06), (987.77, 0.20)]),
            0.34,
        )
        self._sfx["encounter"] = self._to_sound(
            self._seq([(784, 0.06), (740, 0.06), (698, 0.06), (659, 0.06), (880, 0.14)]),
            0.30,
        )
        self._sfx["laser"] = self._to_sound(self._seq([(920, 0.03), (620, 0.04)]), 0.20)
        self._sfx["victory"] = self._to_sound(
            self._seq([(523.25, 0.10), (659.25, 0.10), (783.99, 0.10), (1046.5, 0.28)]),
            0.32,
        )
        self._sfx["defeat"] = self._to_sound(
            self._seq([(392.0, 0.14), (349.23, 0.14), (311.13, 0.14), (261.63, 0.35)], "triangle"),
            0.30,
        )

        self._bgm_tracks = {
            name: self._to_sound(compose_loop(*spec, sample_rate=self.SAMPLE_RATE), 0.16)
            for name, spec in BGM_SPECS.items()
        }

    _SFX_ALIASES: dict[str, str] = {
        "blip": "move",
        "hurt": "hit",
        "protesto": "protest",
        "shoot": "laser",
        "tiger": "super",
        "gameover": "defeat",
    }

    def play_sfx(self, name: str) -> None:
        if not self.enabled or self.muted:
            return
        resolved = self._SFX_ALIASES.get(name, name)
        snd = self._sfx.get(resolved)
        if snd is not None:
            snd.play()

    def play(self, name: str) -> None:
        """Convenience alias for play_sfx supporting scene SFX names."""
        self.play_sfx(name)

    def play_bgm(self, track: str | None) -> None:
        if not self.enabled or self._bgm_channel is None:
            return
        if track == self._current_bgm:
            return
        self._current_bgm = track
        self._bgm_channel.stop()
        if track and not self.muted:
            snd = self._bgm_tracks.get(track)
            if snd is not None:
                self._bgm_channel.play(snd, loops=-1)

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.enabled and self._bgm_channel is not None:
            if self.muted:
                self._bgm_channel.stop()
            elif self._current_bgm:
                snd = self._bgm_tracks.get(self._current_bgm)
                if snd is not None:
                    self._bgm_channel.play(snd, loops=-1)
        return self.muted
