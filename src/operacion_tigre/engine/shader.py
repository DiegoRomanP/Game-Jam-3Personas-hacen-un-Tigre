"""GLSL 460 Core shader compilation, per-frame UBO packing, and program definitions."""

from __future__ import annotations

import numpy as np
from OpenGL.GL import (
    GL_COMPILE_STATUS,
    GL_COMPUTE_SHADER,
    GL_DYNAMIC_STORAGE_BIT,
    GL_FALSE,
    GL_FRAGMENT_SHADER,
    GL_LINK_STATUS,
    GL_TRUE,
    GL_UNIFORM_BUFFER,
    GL_VERTEX_SHADER,
    glAttachShader,
    glBindBufferBase,
    glCompileShader,
    glCreateBuffers,
    glCreateProgram,
    glCreateShader,
    glDeleteBuffers,
    glDeleteProgram,
    glDeleteShader,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetShaderInfoLog,
    glGetShaderiv,
    glGetUniformLocation,
    glLinkProgram,
    glNamedBufferStorage,
    glNamedBufferSubData,
    glShaderSource,
    glUniform1f,
    glUniform1i,
    glUniform3f,
    glUniformMatrix3fv,
    glUniformMatrix4fv,
    glUseProgram,
)

FRAME_BINDING = 0

FRAME_BLOCK = """
layout(std140, binding = 0) uniform Frame {
    mat4 u_view;
    mat4 u_proj;
    mat4 u_light_vp;
    vec4 u_cam_pos;
    vec4 u_sun_dir;
    vec4 u_point_pos;
    vec4 u_point_color;
    vec4 u_fog;
};
"""


def gl_create(fn, *args) -> int:
    out = np.zeros(1, dtype=np.uint32)
    fn(*args, 1, out)
    return int(out[0])


def pack_frame_block(
    view: np.ndarray,
    proj: np.ndarray,
    light_vp: np.ndarray,
    cam_pos: tuple[float, float, float],
    sun_dir: tuple[float, float, float],
    point_pos: tuple[float, float, float],
    point_color: tuple[float, float, float],
    fog_color: tuple[float, float, float],
    fog_density: float,
) -> np.ndarray:
    mats = [np.asarray(m, dtype=np.float32).T.ravel() for m in (view, proj, light_vp)]
    vecs = [(*v, 0.0) for v in (cam_pos, sun_dir, point_pos, point_color)] + [(*fog_color, fog_density)]
    return np.concatenate([*mats, np.asarray(vecs, dtype=np.float32).ravel()])


class FrameUniforms:
    """std140 uniform buffer shared by every 3D program at binding FRAME_BINDING."""

    SIZE = 3 * 64 + 5 * 16

    def __init__(self) -> None:
        self.ubo = gl_create(glCreateBuffers)
        glNamedBufferStorage(self.ubo, self.SIZE, None, GL_DYNAMIC_STORAGE_BIT)
        glBindBufferBase(GL_UNIFORM_BUFFER, FRAME_BINDING, self.ubo)

    def update(self, data: np.ndarray) -> None:
        glNamedBufferSubData(self.ubo, 0, data.nbytes, data)

    def delete(self) -> None:
        if self.ubo:
            glDeleteBuffers(1, [self.ubo])
            self.ubo = 0


TOON_3D_VERT = """
#version 460 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec3 a_color;
""" + FRAME_BLOCK + """
uniform mat4 u_model;
uniform mat3 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec4 v_light_pos;

void main() {
    vec4 world_pos = u_model * vec4(a_pos, 1.0);
    v_world_pos = world_pos.xyz;
    v_normal = normalize(u_normal_mat * a_normal);
    v_uv = a_uv;
    v_color = a_color;
    v_light_pos = u_light_vp * world_pos;
    gl_Position = u_proj * u_view * world_pos;
}
"""

SHADOW_DEPTH_VERT = """
#version 460 core
layout(location = 0) in vec3 a_pos;
""" + FRAME_BLOCK + """
uniform mat4 u_model;

void main() {
    gl_Position = u_light_vp * u_model * vec4(a_pos, 1.0);
}
"""

TOON_3D_FRAG = """
#version 460 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;
in vec4 v_light_pos;
""" + FRAME_BLOCK + """
uniform vec3 u_tint;
uniform float u_emissive;
uniform int u_use_tex;
layout(binding = 0) uniform sampler2D u_tex;
layout(binding = 1) uniform sampler2DShadow u_shadow_map;

float shadow_factor(vec3 N, vec3 L) {
    vec3 p = v_light_pos.xyz / v_light_pos.w * 0.5 + 0.5;
    if (p.z > 1.0) return 1.0;
    float bias = max(0.0025 * (1.0 - dot(N, L)), 0.0006);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            lit += texture(u_shadow_map, vec3(p.xy + vec2(x, y) * texel, p.z - bias));
    return lit / 9.0;
}

out vec4 frag_color;

void main() {
    vec3 base = v_color * u_tint;
    if (u_use_tex == 1) {
        base *= texture(u_tex, v_uv).rgb;
    }

    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos.xyz - v_world_pos);
    vec3 L = normalize(-u_sun_dir.xyz);
    float shadow = mix(0.35, 1.0, shadow_factor(N, L));

    // Hybrid Blinn-Phong + smooth-stepped stylized shading (sculpted volume on organic .obj meshes)
    float ndotl = max(dot(N, L), 0.0);
    float toon = smoothstep(0.06, 0.20, ndotl) * 0.55 + smoothstep(0.50, 0.68, ndotl) * 0.45;
    float diffuse_factor = mix(ndotl, toon, 0.42);

    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 42.0);
    float smooth_spec = spec * 0.14 + smoothstep(0.55, 0.70, spec) * 0.08;

    // Hemisphere sky/ground ambient for realistic sculpted depth
    float hemi = N.y * 0.5 + 0.5;
    vec3 ambient = base * mix(vec3(0.32, 0.30, 0.36), vec3(0.48, 0.50, 0.56), hemi);
    vec3 sun_lit = (base * diffuse_factor * vec3(1.02, 0.98, 0.92) + vec3(smooth_spec)) * shadow;

    // Point light (e.g. cyan glow from UNIBOT PC / golden tiger statue)
    vec3 p_vec = u_point_pos.xyz - v_world_pos;
    float p_dist = length(p_vec);
    vec3 p_dir = p_vec / max(p_dist, 0.001);
    float atten = 1.0 / (1.0 + 0.14 * p_dist + 0.06 * p_dist * p_dist);
    float p_diff = max(dot(N, p_dir), 0.0);
    vec3 point_lit = base * u_point_color.rgb * p_diff * atten * 1.4;

    // Subtle anime rim light
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 rim_lit = vec3(0.95, 0.85, 0.65) * smoothstep(0.45, 0.75, rim) * 0.22;

    vec3 lit = ambient + sun_lit + point_lit + rim_lit;
    vec3 color = mix(lit, base * (1.0 + 2.6 * u_emissive), clamp(u_emissive, 0.0, 1.0));

    // Distance fog
    float dist = length(u_cam_pos.xyz - v_world_pos);
    float fog_factor = clamp(exp(-pow(dist * u_fog.w, 2.0)), 0.0, 1.0);
    color = mix(u_fog.rgb, color, fog_factor);

    frag_color = vec4(color, 1.0);
}
"""

OVERLAY_2D_VERT = """
#version 460 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

out vec2 v_uv;

void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

OVERLAY_2D_FRAG = """
#version 460 core
in vec2 v_uv;

layout(binding = 0) uniform sampler2D u_screen_tex;
uniform int u_fx_mode;
uniform float u_time;
uniform float u_transition;
uniform int u_trans_type;
uniform vec2 u_resolution;

out vec4 frag_color;

void main() {
    vec2 uv = v_uv;
    vec4 tex = texture(u_screen_tex, uv);

    if (u_fx_mode == 1) {
        // Game Boy LCD retro shader: subtle pixel grid + olive/emerald phosphor feel
        vec2 grid = fract(uv * vec2(320.0, 180.0));
        float lcd_mask = smoothstep(0.0, 0.08, grid.x) * smoothstep(0.0, 0.08, grid.y);
        float scan = 0.94 + 0.06 * sin(uv.y * u_resolution.y * 1.5);
        vec3 gb_tint = mix(tex.rgb, tex.rgb * vec3(0.92, 1.04, 0.86), 0.30);
        tex.rgb = gb_tint * (0.90 + 0.10 * lcd_mask) * scan;
    } else if (u_fx_mode == 2) {
        // UNIBOT Cyber-CRT shader: scanlines + soft cyan terminal vignette
        float scan = 0.92 + 0.08 * sin(uv.y * u_resolution.y * 1.2 + u_time * 4.0);
        float edge = length((uv - 0.5) * vec2(1.15, 1.0));
        float glow = smoothstep(0.45, 0.9, edge);
        tex.rgb = tex.rgb * scan + vec3(0.0, 0.08, 0.12) * glow * tex.a;
    } else if (u_fx_mode == 3) {
        // Anime Menacing shader: chromatic fringe + dramatic pulse vignette
        float pulse = 0.0022 * (0.6 + 0.4 * sin(u_time * 9.0));
        float r = texture(u_screen_tex, clamp(uv + vec2(pulse, 0.0), 0.0, 1.0)).r;
        float b = texture(u_screen_tex, clamp(uv - vec2(pulse, 0.0), 0.0, 1.0)).b;
        tex.r = mix(tex.r, r, 0.55);
        tex.b = mix(tex.b, b, 0.55);
        float vig = smoothstep(0.95, 0.38, length(uv - 0.5));
        tex.rgb *= mix(0.68, 1.05, vig);
    }

    // Scene transition overlay (0.0 = transparent, 1.0 = fully covered)
    if (u_transition > 0.001) {
        float mask = 0.0;
        if (u_trans_type == 1) {
            // Classic Pokemon horizontal alternating shutter blinds
            float stripe = floor(uv.y * 14.0);
            float dir = mod(stripe, 2.0) < 0.5 ? uv.x : (1.0 - uv.x);
            mask = step(dir, u_transition * 1.05);
            frag_color = mix(tex, vec4(0.04, 0.06, 0.05, 1.0), mask);
            return;
        } else if (u_trans_type == 2) {
            // Anime flash / diagonal slash wipe
            float d = abs((uv.x - 0.5) * 1.3) + abs(uv.y - 0.5);
            mask = step(1.2 - u_transition * 1.35, d);
            frag_color = mix(tex, vec4(0.98, 0.94, 0.80, 1.0), mask);
            return;
        } else {
            frag_color = mix(tex, vec4(0.03, 0.03, 0.06, 1.0), u_transition);
            return;
        }
    }

    frag_color = tex;
}
"""


class ShaderProgram:
    """Compiles, links, and caches uniforms for an OpenGL 4.6 GLSL program."""

    def __init__(
        self,
        vertex_src: str | None = None,
        fragment_src: str | None = None,
        *,
        compute_src: str | None = None,
    ) -> None:
        stages = (
            (vertex_src, GL_VERTEX_SHADER),
            (fragment_src, GL_FRAGMENT_SHADER),
            (compute_src, GL_COMPUTE_SHADER),
        )
        shader_ids = [self._compile(src, kind) for src, kind in stages if src]
        self.program_id = glCreateProgram()
        for sid in shader_ids:
            glAttachShader(self.program_id, sid)
        glLinkProgram(self.program_id)
        for sid in shader_ids:
            glDeleteShader(sid)

        if glGetProgramiv(self.program_id, GL_LINK_STATUS) == GL_FALSE:
            log = glGetProgramInfoLog(self.program_id).decode("utf-8", errors="replace")
            glDeleteProgram(self.program_id)
            raise RuntimeError(f"Shader link error: {log}")

        self._uniforms: dict[str, int] = {}

    @staticmethod
    def _compile(source: str, shader_type: int) -> int:
        sid = glCreateShader(shader_type)
        glShaderSource(sid, source)
        glCompileShader(sid)
        if glGetShaderiv(sid, GL_COMPILE_STATUS) == GL_FALSE:
            log = glGetShaderInfoLog(sid).decode("utf-8", errors="replace")
            glDeleteShader(sid)
            raise RuntimeError(f"Shader compile error ({shader_type}): {log}")
        return sid

    def use(self) -> None:
        glUseProgram(self.program_id)

    def _loc(self, name: str) -> int:
        loc = self._uniforms.get(name)
        if loc is None:
            loc = glGetUniformLocation(self.program_id, name)
            self._uniforms[name] = loc
        return loc

    def set_mat4(self, name: str, mat: np.ndarray) -> None:
        loc = self._loc(name)
        if loc >= 0:
            glUniformMatrix4fv(loc, 1, GL_TRUE, np.ascontiguousarray(mat, dtype=np.float32))

    def set_mat3(self, name: str, mat: np.ndarray) -> None:
        loc = self._loc(name)
        if loc >= 0:
            glUniformMatrix3fv(loc, 1, GL_TRUE, np.ascontiguousarray(mat, dtype=np.float32))

    def set_vec3(self, name: str, x: float, y: float, z: float) -> None:
        loc = self._loc(name)
        if loc >= 0:
            glUniform3f(loc, float(x), float(y), float(z))

    def set_float(self, name: str, val: float) -> None:
        loc = self._loc(name)
        if loc >= 0:
            glUniform1f(loc, float(val))

    def set_int(self, name: str, val: int) -> None:
        loc = self._loc(name)
        if loc >= 0:
            glUniform1i(loc, int(val))

    def delete(self) -> None:
        if self.program_id:
            glDeleteProgram(self.program_id)
            self.program_id = 0
