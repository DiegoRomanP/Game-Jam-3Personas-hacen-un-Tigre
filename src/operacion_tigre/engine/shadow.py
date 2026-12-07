"""Directional shadow map: depth-only FBO rendered from the key light with hardware PCF comparison."""

from __future__ import annotations

from OpenGL.GL import (
    GL_CLAMP_TO_BORDER,
    GL_COMPARE_REF_TO_TEXTURE,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT32F,
    GL_FRAMEBUFFER,
    GL_LEQUAL,
    GL_LINEAR,
    GL_NEAREST,
    GL_NONE,
    GL_POLYGON_OFFSET_FILL,
    GL_TEXTURE_2D,
    GL_TEXTURE_BORDER_COLOR,
    GL_TEXTURE_COMPARE_FUNC,
    GL_TEXTURE_COMPARE_MODE,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    glBindFramebuffer,
    glBindSampler,
    glBindTextureUnit,
    glClear,
    glCreateFramebuffers,
    glCreateSamplers,
    glCreateTextures,
    glDeleteFramebuffers,
    glDeleteSamplers,
    glDeleteTextures,
    glDisable,
    glEnable,
    glNamedFramebufferDrawBuffer,
    glNamedFramebufferReadBuffer,
    glNamedFramebufferTexture,
    glPolygonOffset,
    glSamplerParameterfv,
    glSamplerParameteri,
    glTextureParameterfv,
    glTextureParameteri,
    glTextureStorage2D,
    glViewport,
)

from operacion_tigre.engine.shader import SHADOW_DEPTH_VERT, ShaderProgram, gl_create

SHADOW_UNIT = 1
SHADOW_DEPTH_UNIT = 8


class ShadowMap:
    def __init__(self, size: int = 4096) -> None:
        self.size = size
        self.shader = ShaderProgram(SHADOW_DEPTH_VERT)
        self.depth_tex = gl_create(glCreateTextures, GL_TEXTURE_2D)
        glTextureStorage2D(self.depth_tex, 1, GL_DEPTH_COMPONENT32F, size, size)
        for pname, value in (
            (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
            (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
            (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER),
            (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER),
            (GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE),
            (GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL),
        ):
            glTextureParameteri(self.depth_tex, pname, value)
        glTextureParameterfv(self.depth_tex, GL_TEXTURE_BORDER_COLOR, (1.0, 1.0, 1.0, 1.0))

        self.depth_sampler = gl_create(glCreateSamplers)
        for pname, value in (
            (GL_TEXTURE_MIN_FILTER, GL_NEAREST),
            (GL_TEXTURE_MAG_FILTER, GL_NEAREST),
            (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER),
            (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER),
            (GL_TEXTURE_COMPARE_MODE, GL_NONE),
        ):
            glSamplerParameteri(self.depth_sampler, pname, value)
        glSamplerParameterfv(self.depth_sampler, GL_TEXTURE_BORDER_COLOR, (1.0, 1.0, 1.0, 1.0))

        self.fbo = gl_create(glCreateFramebuffers)
        glNamedFramebufferTexture(self.fbo, GL_DEPTH_ATTACHMENT, self.depth_tex, 0)
        glNamedFramebufferDrawBuffer(self.fbo, GL_NONE)
        glNamedFramebufferReadBuffer(self.fbo, GL_NONE)

    def begin(self) -> ShaderProgram:
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.size, self.size)
        glClear(GL_DEPTH_BUFFER_BIT)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(2.0, 4.0)
        self.shader.use()
        return self.shader

    def end(self) -> None:
        glDisable(GL_POLYGON_OFFSET_FILL)
        glBindTextureUnit(SHADOW_UNIT, self.depth_tex)
        glBindTextureUnit(SHADOW_DEPTH_UNIT, self.depth_tex)
        glBindSampler(SHADOW_DEPTH_UNIT, self.depth_sampler)

    def delete(self) -> None:
        self.shader.delete()
        glDeleteFramebuffers(1, [self.fbo])
        glDeleteTextures(1, [self.depth_tex])
        glDeleteSamplers(1, [self.depth_sampler])
