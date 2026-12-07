from __future__ import annotations

from pathlib import Path

import pygame
from OpenGL.GL import (
    GL_CLAMP_TO_EDGE,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_MAX_TEXTURE_MAX_ANISOTROPY,
    GL_REPEAT,
    GL_RGBA,
    GL_RGBA8,
    GL_SRGB8_ALPHA8,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MAX_ANISOTROPY,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glCreateTextures,
    glGenerateTextureMipmap,
    glGetFloatv,
    glTextureParameterf,
    glTextureParameteri,
    glTextureStorage2D,
    glTextureSubImage2D,
)

from operacion_tigre.engine.shader import gl_create


def mip_levels(width: int, height: int) -> int:
    return max(width, height).bit_length()


def load_texture(path: str | Path, *, srgb: bool, repeat: bool = True, mipmaps: bool = True) -> int:
    surface = pygame.image.load(str(path))
    width, height = surface.get_size()
    pixels = pygame.image.tobytes(surface, "RGBA")
    levels = mip_levels(width, height) if mipmaps else 1
    tex = gl_create(glCreateTextures, GL_TEXTURE_2D)
    glTextureStorage2D(tex, levels, GL_SRGB8_ALPHA8 if srgb else GL_RGBA8, width, height)
    glTextureSubImage2D(tex, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
    wrap = GL_REPEAT if repeat else GL_CLAMP_TO_EDGE
    glTextureParameteri(tex, GL_TEXTURE_WRAP_S, wrap)
    glTextureParameteri(tex, GL_TEXTURE_WRAP_T, wrap)
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR if mipmaps else GL_LINEAR)
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    if mipmaps:
        glTextureParameterf(tex, GL_TEXTURE_MAX_ANISOTROPY, min(16.0, float(glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY))))
        glGenerateTextureMipmap(tex)
    return tex
