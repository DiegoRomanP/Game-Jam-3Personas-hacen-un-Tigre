"""HDR 3D pipeline: MSAA RGBA16F framebuffer, compute-shader bloom, and ACES tonemapping to the window."""

from __future__ import annotations

from OpenGL.GL import (
    GL_ALL_BARRIER_BITS,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_ATTACHMENT0,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH24_STENCIL8,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FRAMEBUFFER,
    GL_LINEAR,
    GL_NEAREST,
    GL_RENDERBUFFER,
    GL_RGBA16F,
    GL_TEXTURE_2D,
    GL_TEXTURE_2D_MULTISAMPLE,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_WRITE_ONLY,
    glBindFramebuffer,
    glBindImageTexture,
    glBindTextureUnit,
    glBindVertexArray,
    glBlitNamedFramebuffer,
    glClear,
    glClearColor,
    glCreateFramebuffers,
    glCreateRenderbuffers,
    glCreateTextures,
    glCreateVertexArrays,
    glDeleteFramebuffers,
    glDeleteRenderbuffers,
    glDeleteTextures,
    glDeleteVertexArrays,
    glDisable,
    glDispatchCompute,
    glDrawArrays,
    glMemoryBarrier,
    glNamedFramebufferRenderbuffer,
    glNamedFramebufferTexture,
    glNamedRenderbufferStorageMultisample,
    glTextureParameteri,
    glTextureStorage2D,
    glTextureStorage2DMultisample,
    glViewport,
)

from operacion_tigre.engine.shader import ShaderProgram, gl_create

BLOOM_COMP = """
#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D u_src;
layout(rgba16f, binding = 0) uniform writeonly image2D u_dst;
uniform int u_mode;
uniform float u_threshold;

const float W[5] = float[](0.2270270, 0.1945946, 0.1216216, 0.0540540, 0.0162162);

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(u_dst);
    if (any(greaterThanEqual(p, size))) return;
    vec2 uv = (vec2(p) + 0.5) / vec2(size);
    vec3 c;
    if (u_mode == 0) {
        c = texture(u_src, uv).rgb;
        float peak = max(c.r, max(c.g, c.b));
        c *= max(peak - u_threshold, 0.0) / max(peak, 1e-4);
    } else {
        vec2 step = (u_mode == 1 ? vec2(1.5, 0.0) : vec2(0.0, 1.5)) / vec2(textureSize(u_src, 0));
        c = texture(u_src, uv).rgb * W[0];
        for (int i = 1; i < 5; ++i) {
            c += texture(u_src, uv + step * float(i)).rgb * W[i];
            c += texture(u_src, uv - step * float(i)).rgb * W[i];
        }
    }
    imageStore(u_dst, p, vec4(c, 1.0));
}
"""

COMPOSITE_VERT = """
#version 460 core
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

COMPOSITE_FRAG = """
#version 460 core
in vec2 v_uv;
layout(binding = 0) uniform sampler2D u_scene;
layout(binding = 1) uniform sampler2D u_bloom;
uniform float u_exposure;
uniform float u_bloom_strength;
out vec4 frag_color;

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 hdr = texture(u_scene, v_uv).rgb + texture(u_bloom, v_uv).rgb * u_bloom_strength;
    vec3 color = aces(hdr * u_exposure);
    color = mix(vec3(dot(color, vec3(0.2126, 0.7152, 0.0722))), color, 1.18);
    float vignette = smoothstep(1.05, 0.35, length(v_uv - 0.5));
    frag_color = vec4(color * mix(0.82, 1.0, vignette), 1.0);
}
"""


def _texture(fmt: int, width: int, height: int) -> int:
    tex = gl_create(glCreateTextures, GL_TEXTURE_2D)
    glTextureStorage2D(tex, 1, fmt, width, height)
    for pname, value in (
        (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
        (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
        (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
        (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
    ):
        glTextureParameteri(tex, pname, value)
    return tex


class HdrPipeline:
    def __init__(self, width: int, height: int, samples: int = 4) -> None:
        self.width = width
        self.height = height
        self.bloom_w = width // 2
        self.bloom_h = height // 2
        self.exposure = 1.1
        self.bloom_strength = 0.75
        self.threshold = 1.3

        self.msaa_color = gl_create(glCreateTextures, GL_TEXTURE_2D_MULTISAMPLE)
        glTextureStorage2DMultisample(self.msaa_color, samples, GL_RGBA16F, width, height, True)
        self.msaa_depth = gl_create(glCreateRenderbuffers)
        glNamedRenderbufferStorageMultisample(self.msaa_depth, samples, GL_DEPTH24_STENCIL8, width, height)
        self.msaa_fbo = gl_create(glCreateFramebuffers)
        glNamedFramebufferTexture(self.msaa_fbo, GL_COLOR_ATTACHMENT0, self.msaa_color, 0)
        glNamedFramebufferRenderbuffer(self.msaa_fbo, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.msaa_depth)

        self.scene_tex = _texture(GL_RGBA16F, width, height)
        self.resolve_fbo = gl_create(glCreateFramebuffers)
        glNamedFramebufferTexture(self.resolve_fbo, GL_COLOR_ATTACHMENT0, self.scene_tex, 0)

        self.bloom_tex = [_texture(GL_RGBA16F, self.bloom_w, self.bloom_h) for _ in range(2)]
        self.bloom = ShaderProgram(compute_src=BLOOM_COMP)
        self.composite = ShaderProgram(COMPOSITE_VERT, COMPOSITE_FRAG)
        self.empty_vao = gl_create(glCreateVertexArrays)

    def begin(self, clear_color: tuple[float, float, float]) -> None:
        glBindFramebuffer(GL_FRAMEBUFFER, self.msaa_fbo)
        glViewport(0, 0, self.width, self.height)
        glClearColor(*clear_color, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    def _dispatch(self, src: int, dst: int, mode: int) -> None:
        self.bloom.set_int("u_mode", mode)
        glBindTextureUnit(0, src)
        glBindImageTexture(0, dst, 0, False, 0, GL_WRITE_ONLY, GL_RGBA16F)
        glDispatchCompute((self.bloom_w + 15) // 16, (self.bloom_h + 15) // 16, 1)
        glMemoryBarrier(GL_ALL_BARRIER_BITS)

    def end(self) -> None:
        glBlitNamedFramebuffer(
            self.msaa_fbo, self.resolve_fbo,
            0, 0, self.width, self.height, 0, 0, self.width, self.height,
            GL_COLOR_BUFFER_BIT, GL_NEAREST,
        )
        glMemoryBarrier(GL_ALL_BARRIER_BITS)

        a, b = self.bloom_tex
        self.bloom.use()
        self.bloom.set_float("u_threshold", self.threshold)
        self._dispatch(self.scene_tex, a, 0)
        for _ in range(2):
            self._dispatch(a, b, 1)
            self._dispatch(b, a, 2)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, self.width, self.height)
        glDisable(GL_DEPTH_TEST)
        self.composite.use()
        self.composite.set_float("u_exposure", self.exposure)
        self.composite.set_float("u_bloom_strength", self.bloom_strength)
        glBindTextureUnit(0, self.scene_tex)
        glBindTextureUnit(1, a)
        glBindVertexArray(self.empty_vao)
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glBindVertexArray(0)

    def delete(self) -> None:
        self.bloom.delete()
        self.composite.delete()
        glDeleteVertexArrays(1, [self.empty_vao])
        glDeleteFramebuffers(2, [self.msaa_fbo, self.resolve_fbo])
        glDeleteRenderbuffers(1, [self.msaa_depth])
        glDeleteTextures(4, [self.msaa_color, self.scene_tex, *self.bloom_tex])
