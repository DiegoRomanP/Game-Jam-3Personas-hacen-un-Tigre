from __future__ import annotations

import time as clock

from OpenGL.GL import (
    GL_ALL_BARRIER_BITS,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_ATTACHMENT0,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT32F,
    GL_DEPTH_TEST,
    GL_FRAMEBUFFER,
    GL_LINEAR,
    GL_NEAREST,
    GL_READ_WRITE,
    GL_RENDERBUFFER,
    GL_RG32F,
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
    glFinish,
    glMemoryBarrier,
    glNamedFramebufferRenderbuffer,
    glNamedFramebufferTexture,
    glNamedRenderbufferStorageMultisample,
    glTextureParameteri,
    glTextureStorage2D,
    glTextureStorage2DMultisample,
    glViewport,
)

from operacion_tigre.engine.shader import FRAME_BLOCK, ShaderProgram, gl_create

QUALITY_PRESETS = {
    "high": {"effects": True, "ao_samples": 16, "vol_steps": 64, "blur_radius": 8, "bloom_levels": 5},
    "low": {"effects": False, "ao_samples": 0, "vol_steps": 0, "blur_radius": 0, "bloom_levels": 2},
}
PASSES = ("resolve", "ao", "vol", "blur", "bloom", "composite")
DEPTH_UNIT = 4
SHADOW_UNIT = 5
AO_UNIT = 6

DEPTH_LIB = FRAME_BLOCK + """
layout(binding = 4) uniform sampler2D u_depth;

vec3 view_pos(ivec2 q) {
    ivec2 size = textureSize(u_depth, 0);
    q = clamp(q, ivec2(0), size - 1);
    float z = u_proj[3][2] / (texelFetch(u_depth, q, 0).r * 2.0 - 1.0 + u_proj[2][2]);
    vec2 ndc = (vec2(q) + 0.5) / vec2(size) * 2.0 - 1.0;
    return vec3(ndc.x * z / u_proj[0][0], ndc.y * z / u_proj[1][1], -z);
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
"""

AO_COMP = """
#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
""" + DEPTH_LIB + """
layout(rg32f, binding = 0) uniform writeonly image2D u_out;
uniform int u_samples;
uniform float u_radius;
uniform float u_intensity;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(u_out);
    if (any(greaterThanEqual(p, size))) return;
    vec3 P = view_pos(p);
    if (-P.z > 70.0) {
        imageStore(u_out, p, vec4(1.0, -P.z, 0.0, 0.0));
        return;
    }
    vec3 l = view_pos(p - ivec2(1, 0));
    vec3 r = view_pos(p + ivec2(1, 0));
    vec3 d = view_pos(p - ivec2(0, 1));
    vec3 u = view_pos(p + ivec2(0, 1));
    vec3 dx = abs(r.z - P.z) < abs(P.z - l.z) ? r - P : P - l;
    vec3 dy = abs(u.z - P.z) < abs(P.z - d.z) ? u - P : P - d;
    vec3 N = normalize(cross(dx, dy));
    float r_px = min(u_radius * u_proj[1][1] * 0.5 * float(size.y) / -P.z, 160.0);
    float rot = ign(vec2(p)) * 6.2831853;
    float occ = 0.0;
    for (int i = 0; i < u_samples; ++i) {
        float t = (float(i) + 0.5) / float(u_samples);
        float a = rot + float(i) * 2.3999632;
        vec3 v = view_pos(p + ivec2(vec2(cos(a), sin(a)) * sqrt(t) * r_px)) - P;
        float vv = dot(v, v);
        occ += max(dot(v, N) + 0.002 * P.z, 0.0) / (vv + 0.01) * clamp(1.0 - vv / (u_radius * u_radius), 0.0, 1.0);
    }
    float ao = clamp(1.0 - u_intensity * u_radius * occ / float(u_samples), 0.0, 1.0);
    imageStore(u_out, p, vec4(ao, -P.z, 0.0, 0.0));
}
"""

VOL_COMP = """
#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
""" + DEPTH_LIB + """
layout(binding = 5) uniform sampler2DShadow u_shadow;
layout(binding = 6) uniform sampler2D u_ao;
layout(rgba16f, binding = 0) uniform writeonly image2D u_out;
uniform int u_steps;
uniform float u_density;
uniform float u_max_dist;
uniform float u_g;
uniform vec3 u_vol_color;
uniform int u_frame;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(u_out);
    if (any(greaterThanEqual(p, size))) return;
    vec3 vp = view_pos(p);
    vec3 rd = normalize(transpose(mat3(u_view)) * vp);
    float dt = min(length(vp), u_max_dist) / float(u_steps);
    float jitter = ign(vec2(p) + 5.588238 * float(u_frame & 63));
    float lit = 0.0;
    for (int i = 0; i < u_steps; ++i) {
        float t = (float(i) + jitter) * dt;
        vec4 l = u_light_vp * vec4(u_cam_pos.xyz + rd * t, 1.0);
        vec3 s = l.xyz / l.w * 0.5 + 0.5;
        lit += (s.z > 1.0 ? 1.0 : textureLod(u_shadow, s, 0.0)) * exp(-u_density * t);
    }
    float c = dot(rd, -normalize(u_sun_dir.xyz));
    float g2 = u_g * u_g;
    float phase = (1.0 - g2) / (12.566371 * pow(1.0 + g2 - 2.0 * u_g * c, 1.5));
    vec3 inscatter = u_vol_color * phase * u_density * lit * dt;
    imageStore(u_out, p, vec4(inscatter, texelFetch(u_ao, p, 0).r));
}
"""

BILATERAL_COMP = """
#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D u_src;
layout(binding = 6) uniform sampler2D u_ao;
layout(rgba16f, binding = 0) uniform writeonly image2D u_dst;
uniform int u_axis;
uniform int u_radius;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(u_dst);
    if (any(greaterThanEqual(p, size))) return;
    ivec2 dir = u_axis == 0 ? ivec2(1, 0) : ivec2(0, 1);
    float d0 = texelFetch(u_ao, p, 0).g;
    float inv_r2 = 2.0 / float(u_radius * u_radius);
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int i = -u_radius; i <= u_radius; ++i) {
        ivec2 q = clamp(p + dir * i, ivec2(0), size - 1);
        float w = exp(-float(i * i) * inv_r2 - abs(texelFetch(u_ao, q, 0).g - d0) * 40.0 / d0);
        sum += texelFetch(u_src, q, 0) * w;
        wsum += w;
    }
    imageStore(u_dst, p, sum / wsum);
}
"""

BLOOM_COMP = """
#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D u_src;
layout(rgba16f, binding = 0) uniform image2D u_dst;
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
        c = textureLod(u_src, uv, 0.0).rgb;
        float peak = max(c.r, max(c.g, c.b));
        c *= max(peak - u_threshold, 0.0) / max(peak, 1e-4);
    } else if (u_mode == 3) {
        c = textureLod(u_src, uv, 0.0).rgb;
    } else if (u_mode == 4) {
        c = 0.5 * (imageLoad(u_dst, p).rgb + textureLod(u_src, uv, 0.0).rgb);
    } else {
        vec2 step = (u_mode == 1 ? vec2(1.5, 0.0) : vec2(0.0, 1.5)) / vec2(textureSize(u_src, 0));
        c = textureLod(u_src, uv, 0.0).rgb * W[0];
        for (int i = 1; i < 5; ++i) {
            c += textureLod(u_src, uv + step * float(i), 0.0).rgb * W[i];
            c += textureLod(u_src, uv - step * float(i), 0.0).rgb * W[i];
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
layout(binding = 2) uniform sampler2D u_fx;
uniform int u_effects;
uniform int u_output_srgb;
uniform float u_exposure;
uniform float u_bloom_strength;
uniform float u_ao_strength;
uniform vec3 u_white_balance;
uniform float u_grain;
uniform float u_time;
out vec4 frag_color;

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    vec3 hdr = texture(u_scene, v_uv).rgb;
    if (u_effects == 1) {
        vec4 fx = texelFetch(u_fx, ivec2(gl_FragCoord.xy), 0);
        float ao_w = u_ao_strength * (1.0 - smoothstep(1.0, 3.0, dot(hdr, LUMA)));
        hdr = hdr * mix(1.0, fx.a, ao_w) + fx.rgb;
    }
    hdr += texture(u_bloom, v_uv).rgb * u_bloom_strength;
    vec3 color = aces(hdr * u_exposure * u_white_balance);
    color = clamp(mix(vec3(dot(color, LUMA)), color, 1.18), 0.0, 1.0);
    if (u_output_srgb == 1) {
        color = mix(color * 12.92, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, color));
    }
    float vignette = smoothstep(1.05, 0.35, length(v_uv - 0.5));
    color *= mix(0.82, 1.0, vignette);
    color += (hash(gl_FragCoord.xy + fract(u_time) * 517.0) - 0.5) * u_grain * (1.0 - dot(color, LUMA));
    frag_color = vec4(color, 1.0);
}
"""


def _texture(fmt: int, width: int, height: int, filt: int = GL_LINEAR) -> int:
    tex = gl_create(glCreateTextures, GL_TEXTURE_2D)
    glTextureStorage2D(tex, 1, fmt, width, height)
    for pname, value in (
        (GL_TEXTURE_MIN_FILTER, filt),
        (GL_TEXTURE_MAG_FILTER, filt),
        (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
        (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
    ):
        glTextureParameteri(tex, pname, value)
    return tex


def _compute(width: int, height: int) -> None:
    glDispatchCompute((width + 15) // 16, (height + 15) // 16, 1)
    glMemoryBarrier(GL_ALL_BARRIER_BITS)


class HdrPipeline:
    def __init__(self, width: int, height: int, samples: int = 4, quality: str = "high") -> None:
        self.preset = QUALITY_PRESETS[quality]
        self.quality = quality
        self.width = width
        self.height = height
        self.exposure = 1.1
        self.bloom_strength = 0.75
        self.threshold = 1.3
        self.ao_radius = 0.6
        self.ao_intensity = 1.2
        self.ao_strength = 0.85
        self.fog_density = 0.015
        self.fog_max_dist = 25.0
        self.fog_g = 0.55
        self.sun_color = (1.6, 1.36, 1.0)
        self.white_balance = (1.03, 1.0, 0.96)
        self.grain = 0.018
        self.profile = False
        self.timings = dict.fromkeys(PASSES, 0.0)
        self.profiled_frames = 0
        self._pass_start = 0.0

        self.msaa_color = gl_create(glCreateTextures, GL_TEXTURE_2D_MULTISAMPLE)
        glTextureStorage2DMultisample(self.msaa_color, samples, GL_RGBA16F, width, height, True)
        self.msaa_depth = gl_create(glCreateRenderbuffers)
        glNamedRenderbufferStorageMultisample(self.msaa_depth, samples, GL_DEPTH_COMPONENT32F, width, height)
        self.msaa_fbo = gl_create(glCreateFramebuffers)
        glNamedFramebufferTexture(self.msaa_fbo, GL_COLOR_ATTACHMENT0, self.msaa_color, 0)
        glNamedFramebufferRenderbuffer(self.msaa_fbo, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.msaa_depth)

        self.scene_tex = _texture(GL_RGBA16F, width, height)
        self.depth_tex = _texture(GL_DEPTH_COMPONENT32F, width, height, GL_NEAREST)
        self.resolve_fbo = gl_create(glCreateFramebuffers)
        glNamedFramebufferTexture(self.resolve_fbo, GL_COLOR_ATTACHMENT0, self.scene_tex, 0)
        glNamedFramebufferTexture(self.resolve_fbo, GL_DEPTH_ATTACHMENT, self.depth_tex, 0)

        self.ao_tex = _texture(GL_RG32F, width, height, GL_NEAREST)
        self.fx_tex = [_texture(GL_RGBA16F, width, height, GL_NEAREST) for _ in range(2)]
        levels = max(p["bloom_levels"] for p in QUALITY_PRESETS.values())
        self.bloom_sizes = [(max(width >> (i + 1), 1), max(height >> (i + 1), 1)) for i in range(levels)]
        self.bloom_tex = [[_texture(GL_RGBA16F, w, h) for _ in range(2)] for w, h in self.bloom_sizes]

        self.ao = ShaderProgram(compute_src=AO_COMP)
        self.vol = ShaderProgram(compute_src=VOL_COMP)
        self.bilateral = ShaderProgram(compute_src=BILATERAL_COMP)
        self.bloom = ShaderProgram(compute_src=BLOOM_COMP)
        self.composite = ShaderProgram(COMPOSITE_VERT, COMPOSITE_FRAG)
        self.empty_vao = gl_create(glCreateVertexArrays)

    def set_quality(self, quality: str) -> None:
        self.preset = QUALITY_PRESETS[quality]
        self.quality = quality

    def begin(self, clear_color: tuple[float, float, float]) -> None:
        glBindFramebuffer(GL_FRAMEBUFFER, self.msaa_fbo)
        glViewport(0, 0, self.width, self.height)
        glClearColor(*clear_color, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    def _begin(self) -> None:
        if self.profile:
            glFinish()
            self._pass_start = clock.perf_counter()

    def _end(self, name: str) -> None:
        if self.profile:
            glFinish()
            self.timings[name] += (clock.perf_counter() - self._pass_start) * 1000.0

    def _bloom_pass(self, src: int, dst: int, mode: int, size: tuple[int, int]) -> None:
        self.bloom.set_int("u_mode", mode)
        glBindTextureUnit(0, src)
        glBindImageTexture(0, dst, 0, False, 0, GL_READ_WRITE, GL_RGBA16F)
        _compute(*size)

    def _effects(self, shadow_depth_tex: int, time: float) -> None:
        p = self.preset
        self._begin()
        glBindTextureUnit(DEPTH_UNIT, self.depth_tex)
        self.ao.use()
        self.ao.set_int("u_samples", p["ao_samples"])
        self.ao.set_float("u_radius", self.ao_radius)
        self.ao.set_float("u_intensity", self.ao_intensity)
        glBindImageTexture(0, self.ao_tex, 0, False, 0, GL_WRITE_ONLY, GL_RG32F)
        _compute(self.width, self.height)
        self._end("ao")

        a, b = self.fx_tex
        self._begin()
        self.vol.use()
        self.vol.set_int("u_steps", p["vol_steps"])
        self.vol.set_float("u_density", self.fog_density)
        self.vol.set_float("u_max_dist", self.fog_max_dist)
        self.vol.set_float("u_g", self.fog_g)
        self.vol.set_vec3("u_vol_color", *self.sun_color)
        self.vol.set_int("u_frame", int(time * 60.0))
        glBindTextureUnit(SHADOW_UNIT, shadow_depth_tex)
        glBindTextureUnit(AO_UNIT, self.ao_tex)
        glBindImageTexture(0, a, 0, False, 0, GL_WRITE_ONLY, GL_RGBA16F)
        _compute(self.width, self.height)
        self._end("vol")

        self._begin()
        self.bilateral.use()
        self.bilateral.set_int("u_radius", p["blur_radius"])
        for src, dst, axis in ((a, b, 0), (b, a, 1)):
            self.bilateral.set_int("u_axis", axis)
            glBindTextureUnit(0, src)
            glBindImageTexture(0, dst, 0, False, 0, GL_WRITE_ONLY, GL_RGBA16F)
            _compute(self.width, self.height)
        self._end("blur")

    def end(self, shadow_depth_tex: int, time: float, output_srgb: bool = False) -> None:
        effects = self.preset["effects"]
        self._begin()
        glBlitNamedFramebuffer(
            self.msaa_fbo, self.resolve_fbo,
            0, 0, self.width, self.height, 0, 0, self.width, self.height,
            GL_COLOR_BUFFER_BIT | (GL_DEPTH_BUFFER_BIT if effects else 0), GL_NEAREST,
        )
        glMemoryBarrier(GL_ALL_BARRIER_BITS)
        self._end("resolve")
        if effects:
            self._effects(shadow_depth_tex, time)

        self._begin()
        levels = self.bloom_tex[: self.preset["bloom_levels"]]
        sizes = self.bloom_sizes
        self.bloom.use()
        self.bloom.set_float("u_threshold", self.threshold)
        self._bloom_pass(self.scene_tex, levels[0][0], 0, sizes[0])
        for i in range(1, len(levels)):
            self._bloom_pass(levels[i - 1][0], levels[i][0], 3, sizes[i])
        for i, (a, b) in enumerate(levels):
            self._bloom_pass(a, b, 1, sizes[i])
            self._bloom_pass(b, a, 2, sizes[i])
        for i in range(len(levels) - 1, 0, -1):
            self._bloom_pass(levels[i][0], levels[i - 1][0], 4, sizes[i - 1])
        self._end("bloom")

        self._begin()
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, self.width, self.height)
        glDisable(GL_DEPTH_TEST)
        self.composite.use()
        self.composite.set_int("u_effects", int(effects))
        self.composite.set_int("u_output_srgb", int(output_srgb))
        self.composite.set_float("u_exposure", self.exposure)
        self.composite.set_float("u_bloom_strength", self.bloom_strength)
        self.composite.set_float("u_ao_strength", self.ao_strength)
        self.composite.set_vec3("u_white_balance", *self.white_balance)
        self.composite.set_float("u_grain", self.grain)
        self.composite.set_float("u_time", time)
        glBindTextureUnit(0, self.scene_tex)
        glBindTextureUnit(1, levels[0][0])
        glBindTextureUnit(2, self.fx_tex[0])
        glBindVertexArray(self.empty_vao)
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glBindVertexArray(0)
        self._end("composite")
        if self.profile:
            self.profiled_frames += 1

    def delete(self) -> None:
        for program in (self.ao, self.vol, self.bilateral, self.bloom, self.composite):
            program.delete()
        glDeleteVertexArrays(1, [self.empty_vao])
        glDeleteFramebuffers(2, [self.msaa_fbo, self.resolve_fbo])
        glDeleteRenderbuffers(1, [self.msaa_depth])
        textures = [self.msaa_color, self.scene_tex, self.depth_tex, self.ao_tex, *self.fx_tex]
        textures += [tex for pair in self.bloom_tex for tex in pair]
        glDeleteTextures(len(textures), textures)
