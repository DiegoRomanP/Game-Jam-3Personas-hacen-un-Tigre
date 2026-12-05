"""Procedural 8-bit chiptune & SFX synthesizer using numpy + pygame.mixer.

Works 100% offline without external copyrighted audio files, and degrades
gracefully if no sound device is present (e.g., headless CI or muted laptops).
"""

from __future__ import annotations

import numpy as np
import pygame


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

        # Short upbeat loops for each scene
        campus_mel = self._seq(
            [(392, 0.18), (440, 0.18), (523, 0.18), (440, 0.18), (392, 0.18), (330, 0.18), (349, 0.18), (392, 0.18)],
            "triangle",
        )
        poke_mel = self._seq(
            [(659, 0.11), (622, 0.11), (659, 0.11), (494, 0.11), (587, 0.11), (523, 0.11), (440, 0.22), (0, 0.11)],
            "square",
        )
        unibot_mel = self._seq(
            [(440, 0.12), (523, 0.12), (659, 0.12), (523, 0.12), (392, 0.12), (494, 0.12), (587, 0.12), (494, 0.12)],
            "triangle",
        )
        duel_mel = self._seq(
            [(330, 0.10), (330, 0.10), (392, 0.10), (440, 0.15), (392, 0.10), (330, 0.10), (294, 0.15), (330, 0.15)],
            "square",
        )
        self._bgm_tracks = {
            "campus": self._to_sound(campus_mel, 0.10),
            "pokemon": self._to_sound(poke_mel, 0.11),
            "unibot": self._to_sound(unibot_mel, 0.10),
            "duel": self._to_sound(duel_mel, 0.12),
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
