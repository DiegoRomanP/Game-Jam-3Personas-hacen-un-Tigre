"""2D pygame.Surface -> OpenGL GL_TEXTURE_2D fullscreen renderer with Post-FX shaders.

Allows seamless 3D <-> 2D hybrid rendering inside a single OpenGL 3.3 Core context
without recreating SDL windows or losing GPU state.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pygame
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_LINEAR,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLE_STRIP,
    GL_UNSIGNED_BYTE,
    glActiveTexture,
    glBindBuffer,
    glBindTexture,
    glBindVertexArray,
    glBlendFunc,
    glBufferData,
    glDeleteBuffers,
    glDeleteTextures,
    glDeleteVertexArrays,
    glDisable,
    glDrawArrays,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenTextures,
    glGenVertexArrays,
    glTexImage2D,
    glTexParameteri,
    glTexSubImage2D,
    glUniform2f,
    glVertexAttribPointer,
)

from operacion_tigre.engine.shader import OVERLAY_2D_FRAG, OVERLAY_2D_VERT, ShaderProgram

FX_CLEAN = 0
FX_GAMEBOY = 1
FX_UNIBOT_CRT = 2
FX_ANIME_MENACING = 3

TRANS_NONE = 0
TRANS_POKEMON_BLINDS = 1
TRANS_ANIME_FLASH = 2


class Overlay2D:
    """Uploads an RGBA pygame.Surface to a GL texture and draws it via Post-FX shader."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self.shader = ShaderProgram(OVERLAY_2D_VERT, OVERLAY_2D_FRAG)

        # Fullscreen quad: (x, y, u, v)
        quad = np.array(
            [
                -1.0, -1.0, 0.0, 0.0,
                1.0, -1.0, 1.0, 0.0,
                -1.0, 1.0, 0.0, 1.0,
                1.0, 1.0, 1.0, 1.0,
            ],
            dtype=np.float32,
        )
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, False, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, False, 16, ctypes.c_void_p(8))
        glBindVertexArray(0)

        self.tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        blank = np.zeros((height, width, 4), dtype=np.uint8)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, blank)
        glBindTexture(GL_TEXTURE_2D, 0)

    def clear(self, color: tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        self.surface.fill(color)

    def render(
        self,
        *,
        fx_mode: int = FX_CLEAN,
        time_sec: float = 0.0,
        transition: float = 0.0,
        trans_type: int = TRANS_NONE,
    ) -> None:
        raw = pygame.image.tobytes(self.surface, "RGBA", True)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, GL_RGBA, GL_UNSIGNED_BYTE, raw)

        # Output Merging: disable Z-Buffer during alpha-blended 2D overlay pass
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        self.shader.use()
        self.shader.set_int("u_screen_tex", 0)
        self.shader.set_int("u_fx_mode", fx_mode)
        self.shader.set_float("u_time", time_sec)
        self.shader.set_float("u_transition", transition)
        self.shader.set_int("u_trans_type", trans_type)
        res_loc = self.shader._loc("u_resolution")
        if res_loc >= 0:
            glUniform2f(res_loc, float(self.width), float(self.height))

        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glBindVertexArray(0)

        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)

    def delete(self) -> None:
        self.shader.delete()
        if self.tex_id:
            glDeleteTextures(1, [self.tex_id])
            self.tex_id = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            glDeleteBuffers(1, [self.vbo])
            self.vao = 0
