from __future__ import annotations

from pathlib import Path

import numpy as np
import pygame
from OpenGL.GL import (
    GL_CLAMP_TO_EDGE,
    GL_FALSE,
    GL_FLOAT,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_REPEAT,
    GL_RG16F,
    GL_RGB,
    GL_RGBA16F,
    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT,
    GL_TEXTURE_2D,
    GL_TEXTURE_CUBE_MAP,
    GL_TEXTURE_CUBE_MAP_SEAMLESS,
    GL_TEXTURE_FETCH_BARRIER_BIT,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_R,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRUE,
    GL_WRITE_ONLY,
    glBindImageTexture,
    glBindTextureUnit,
    glCreateTextures,
    glDeleteTextures,
    glDispatchCompute,
    glEnable,
    glGenerateTextureMipmap,
    glMemoryBarrier,
    glTextureParameteri,
    glTextureStorage2D,
    glTextureSubImage2D,
)

from operacion_tigre.engine.pbr import decode_rgbm, project_sh9
from operacion_tigre.engine.shader import ShaderProgram, gl_create

PREFILTER_UNIT = 6
BRDF_LUT_UNIT = 7

_IBL_COMMON = """
#version 460 core
layout(local_size_x = 8, local_size_y = 8) in;
const float PI = 3.14159265;

vec2 hammersley(uint i, uint n) {
    uint b = bitfieldReverse(i);
    return vec2(float(i) / float(n), float(b) * 2.3283064365386963e-10);
}

vec3 importance_ggx(vec2 xi, vec3 N, float a) {
    float phi = 2.0 * PI * xi.x;
    float cos_t = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    float sin_t = sqrt(1.0 - cos_t * cos_t);
    vec3 up = abs(N.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = normalize(cross(up, N));
    vec3 B = cross(N, T);
    return normalize(T * sin_t * cos(phi) + B * sin_t * sin(phi) + N * cos_t);
}
"""

PREFILTER_COMP = _IBL_COMMON + """
layout(binding = 0) uniform sampler2D u_equirect;
layout(rgba16f, binding = 0) uniform writeonly imageCube u_dst;
uniform float u_roughness;
uniform int u_size;
const uint SAMPLES = 1024u;

vec3 cube_dir(ivec3 id) {
    vec2 st = (vec2(id.xy) + 0.5) / float(u_size) * 2.0 - 1.0;
    switch (id.z) {
        case 0: return vec3(1.0, -st.y, -st.x);
        case 1: return vec3(-1.0, -st.y, st.x);
        case 2: return vec3(st.x, 1.0, st.y);
        case 3: return vec3(st.x, -1.0, -st.y);
        case 4: return vec3(st.x, -st.y, 1.0);
        default: return vec3(-st.x, -st.y, -1.0);
    }
}

vec3 sample_env(vec3 d, float lod) {
    vec2 uv = vec2(atan(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
    return textureLod(u_equirect, uv, lod).rgb;
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID);
    if (id.x >= u_size || id.y >= u_size) return;
    vec3 N = normalize(cube_dir(id));
    if (u_roughness <= 0.0) {
        imageStore(u_dst, id, vec4(sample_env(N, 0.0), 1.0));
        return;
    }
    float a = u_roughness * u_roughness;
    vec2 env_size = vec2(textureSize(u_equirect, 0));
    float texel_sa = 4.0 * PI / (env_size.x * env_size.y);
    vec3 sum = vec3(0.0);
    float weight = 0.0;
    for (uint i = 0u; i < SAMPLES; ++i) {
        vec3 H = importance_ggx(hammersley(i, SAMPLES), N, a);
        vec3 L = 2.0 * dot(N, H) * H - N;
        float NdL = dot(N, L);
        if (NdL <= 0.0) continue;
        float NdH = max(dot(N, H), 0.0);
        float dd = NdH * NdH * (a * a - 1.0) + 1.0;
        float pdf = a * a / (PI * dd * dd) * 0.25 + 1e-4;
        float lod = max(0.5 * log2(1.0 / (float(SAMPLES) * pdf * texel_sa)) + 1.0, 0.0);
        sum += sample_env(L, lod) * NdL;
        weight += NdL;
    }
    imageStore(u_dst, id, vec4(sum / max(weight, 1e-4), 1.0));
}
"""

BRDF_LUT_COMP = _IBL_COMMON + """
layout(rg16f, binding = 0) uniform writeonly image2D u_dst;
const uint SAMPLES = 1024u;

void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(u_dst);
    if (id.x >= size.x || id.y >= size.y) return;
    float NdV = (float(id.x) + 0.5) / float(size.x);
    float rough = (float(id.y) + 0.5) / float(size.y);
    float a = rough * rough;
    float k = a * 0.5;
    vec3 V = vec3(sqrt(1.0 - NdV * NdV), 0.0, NdV);
    vec3 N = vec3(0.0, 0.0, 1.0);
    vec2 acc = vec2(0.0);
    for (uint i = 0u; i < SAMPLES; ++i) {
        vec3 H = importance_ggx(hammersley(i, SAMPLES), N, a);
        vec3 L = 2.0 * dot(V, H) * H - V;
        float NdL = max(L.z, 0.0);
        if (NdL <= 0.0) continue;
        float NdH = max(H.z, 0.0);
        float VdH = max(dot(V, H), 0.0);
        float G = NdV / (NdV * (1.0 - k) + k) * NdL / (NdL * (1.0 - k) + k);
        float G_vis = G * VdH / (NdH * NdV);
        float Fc = pow(1.0 - VdH, 5.0);
        acc += vec2((1.0 - Fc) * G_vis, Fc * G_vis);
    }
    imageStore(u_dst, id, vec4(acc / float(SAMPLES), 0.0, 0.0));
}
"""


def load_rgbm_png(path: str | Path) -> np.ndarray:
    surface = pygame.image.load(str(path))
    width, height = surface.get_size()
    rgbm = np.frombuffer(pygame.image.tobytes(surface, "RGBA"), dtype=np.uint8).reshape(height, width, 4)
    return decode_rgbm(rgbm)


def _texture(target: int, levels: int, fmt: int, width: int, height: int, min_filter: int, wrap: int) -> int:
    tex = gl_create(glCreateTextures, target)
    glTextureStorage2D(tex, levels, fmt, width, height)
    for pname, value in (
        (GL_TEXTURE_MIN_FILTER, min_filter),
        (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
        (GL_TEXTURE_WRAP_S, wrap),
        (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
        (GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE),
    ):
        glTextureParameteri(tex, pname, value)
    return tex


class EnvironmentLighting:
    def __init__(self, probe_path: str | Path, cube_size: int = 256, cube_levels: int = 7, lut_size: int = 512) -> None:
        hdr = np.ascontiguousarray(load_rgbm_png(probe_path), dtype=np.float32)
        height, width = hdr.shape[:2]
        self.sh9 = project_sh9(hdr)
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)

        equirect = _texture(GL_TEXTURE_2D, max(width, height).bit_length(), GL_RGBA16F, width, height, GL_LINEAR_MIPMAP_LINEAR, GL_REPEAT)
        glTextureSubImage2D(equirect, 0, 0, 0, width, height, GL_RGB, GL_FLOAT, hdr)
        glGenerateTextureMipmap(equirect)

        self.prefiltered = _texture(GL_TEXTURE_CUBE_MAP, cube_levels, GL_RGBA16F, cube_size, cube_size, GL_LINEAR_MIPMAP_LINEAR, GL_CLAMP_TO_EDGE)
        prefilter = ShaderProgram(compute_src=PREFILTER_COMP)
        prefilter.use()
        glBindTextureUnit(0, equirect)
        for level in range(cube_levels):
            size = max(cube_size >> level, 1)
            prefilter.set_float("u_roughness", level / (cube_levels - 1))
            prefilter.set_int("u_size", size)
            glBindImageTexture(0, self.prefiltered, level, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F)
            glDispatchCompute((size + 7) // 8, (size + 7) // 8, 6)
        prefilter.delete()

        self.brdf_lut = _texture(GL_TEXTURE_2D, 1, GL_RG16F, lut_size, lut_size, GL_LINEAR, GL_CLAMP_TO_EDGE)
        lut = ShaderProgram(compute_src=BRDF_LUT_COMP)
        lut.use()
        glBindImageTexture(0, self.brdf_lut, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F)
        glDispatchCompute(lut_size // 8, lut_size // 8, 1)
        lut.delete()

        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)
        glDeleteTextures(1, [equirect])

    def bind(self) -> None:
        glBindTextureUnit(PREFILTER_UNIT, self.prefiltered)
        glBindTextureUnit(BRDF_LUT_UNIT, self.brdf_lut)

    def delete(self) -> None:
        if self.prefiltered:
            glDeleteTextures(2, [self.prefiltered, self.brdf_lut])
            self.prefiltered = self.brdf_lut = 0
