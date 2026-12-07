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
    vec4 u_sun_color;
    vec4 u_sh[9];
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
    sun_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sh9: np.ndarray | None = None,
) -> np.ndarray:
    mats = [np.asarray(m, dtype=np.float32).T.ravel() for m in (view, proj, light_vp)]
    vecs = [(*v, 0.0) for v in (cam_pos, sun_dir, point_pos, point_color)] + [(*fog_color, fog_density), (*sun_color, 0.0)]
    sh = np.zeros((9, 4), dtype=np.float32)
    if sh9 is not None:
        sh[:, :3] = sh9
    return np.concatenate([*mats, np.asarray(vecs, dtype=np.float32).ravel(), sh.ravel()])


class FrameUniforms:
    """std140 uniform buffer shared by every 3D program at binding FRAME_BINDING."""

    SIZE = 3 * 64 + 6 * 16 + 9 * 16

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
layout(location = 4) in vec4 a_tangent;
layout(location = 5) in vec2 a_uv1;
""" + FRAME_BLOCK + """
uniform mat4 u_model;
uniform mat3 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec4 v_light_pos;
out vec4 v_tangent;
out vec2 v_uv1;

void main() {
    vec4 world_pos = u_model * vec4(a_pos, 1.0);
    v_world_pos = world_pos.xyz;
    v_normal = normalize(u_normal_mat * a_normal);
    v_uv = a_uv;
    v_color = a_color;
    v_light_pos = u_light_vp * world_pos;
    v_tangent = vec4(mat3(u_model) * a_tangent.xyz, a_tangent.w);
    v_uv1 = a_uv1;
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
in vec4 v_tangent;
in vec2 v_uv1;
""" + FRAME_BLOCK + """
uniform vec3 u_tint;
uniform float u_emissive;
uniform int u_use_tex;
uniform int u_shading_mode;
uniform int u_use_pbr_maps;
uniform int u_use_lightmap;
uniform int u_use_env;
uniform float u_roughness;
uniform float u_metallic;
layout(binding = 0) uniform sampler2D u_tex;
layout(binding = 1) uniform sampler2DShadow u_shadow_map;
layout(binding = 2) uniform sampler2D u_albedo_map;
layout(binding = 3) uniform sampler2D u_normal_map;
layout(binding = 4) uniform sampler2D u_arm_map;
layout(binding = 5) uniform sampler2D u_lightmap;
layout(binding = 6) uniform samplerCube u_prefiltered;
layout(binding = 7) uniform sampler2D u_brdf_lut;
layout(binding = 8) uniform sampler2D u_shadow_depth;

struct PointLight {
    vec4 pos_radius;
    vec4 color_intensity;
};

layout(std430, binding = 2) readonly buffer PointLights {
    uvec4 u_point_count;
    PointLight u_points[];
};

const float PI = 3.14159265;
const float RGBM_RANGE = 8.0;
const uint MAX_POINT_LIGHTS = 32u;
const float SUN_PENUMBRA = 0.04;
const vec2 POISSON[32] = vec2[](
    vec2(-0.5241, 0.0885), vec2(-0.2601, 0.2078), vec2(0.2514, -0.8689), vec2(-0.4813, -0.5313),
    vec2(0.9913, -0.0595), vec2(0.6729, -0.0473), vec2(0.2697, 0.7361), vec2(0.0464, 0.4825),
    vec2(0.5165, 0.1822), vec2(-0.2101, 0.6018), vec2(-0.1108, 0.8712), vec2(0.2533, -0.3979),
    vec2(0.0145, -0.2283), vec2(-0.4301, -0.8731), vec2(-0.1791, -0.6985), vec2(-0.6052, -0.1841),
    vec2(-0.9599, 0.2316), vec2(0.2547, -0.0675), vec2(0.4139, 0.4761), vec2(0.6076, -0.5226),
    vec2(0.6136, 0.6770), vec2(-0.3073, -0.1662), vec2(0.8072, 0.3874), vec2(-0.4951, 0.7233),
    vec2(-0.7537, 0.6264), vec2(-0.8777, -0.3515), vec2(-0.5304, 0.4354), vec2(0.0552, 0.1367),
    vec2(0.8658, -0.3989), vec2(0.5321, -0.8149), vec2(-0.8904, -0.0355), vec2(0.5022, -0.2727)
);

float shadow_factor(vec3 N, vec3 L) {
    vec3 p = v_light_pos.xyz / v_light_pos.w * 0.5 + 0.5;
    if (p.z > 1.0) return 1.0;
    float cos_t = clamp(dot(N, L), 0.0, 1.0);
    float bias = clamp(0.0004 + 0.0006 * sqrt(1.0 - cos_t * cos_t) / max(cos_t, 0.05), 0.0004, 0.004);
    float ref = p.z - bias;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float a = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 2.0 * PI;
    mat2 rot = mat2(cos(a), sin(a), -sin(a), cos(a));
    float blocker = 0.0;
    float blockers = 0.0;
    for (int i = 0; i < 32; ++i) {
        float d = textureLod(u_shadow_depth, p.xy + rot * POISSON[i] * texel * 24.0, 0.0).r;
        if (d < ref) {
            blocker += d;
            blockers += 1.0;
        }
    }
    if (blockers < 1.0) return 1.0;
    float radius = clamp((ref - blocker / blockers) * SUN_PENUMBRA / texel.x, 1.5, 40.0);
    float lit = 0.0;
    for (int i = 0; i < 32; ++i)
        lit += texture(u_shadow_map, vec3(p.xy + rot * POISSON[i] * texel * radius, ref));
    return lit / 32.0;
}

vec3 to_linear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 sh_irradiance(vec3 n) {
    vec3 e = u_sh[0].rgb * 0.282095
        + u_sh[1].rgb * 0.488603 * n.y + u_sh[2].rgb * 0.488603 * n.z + u_sh[3].rgb * 0.488603 * n.x
        + u_sh[4].rgb * 1.092548 * n.x * n.y + u_sh[5].rgb * 1.092548 * n.y * n.z
        + u_sh[6].rgb * 0.315392 * (3.0 * n.z * n.z - 1.0) + u_sh[7].rgb * 1.092548 * n.x * n.z
        + u_sh[8].rgb * 0.546274 * (n.x * n.x - n.y * n.y);
    return max(e, vec3(0.0));
}

vec3 brdf_direct(vec3 N, vec3 V, vec3 L, vec3 albedo, vec3 F0, float rough, float metal) {
    float NdL = max(dot(N, L), 0.0);
    if (NdL <= 0.0) return vec3(0.0);
    vec3 H = normalize(V + L);
    float NdV = max(dot(N, V), 1e-4);
    float NdH = max(dot(N, H), 0.0);
    float a2 = pow(rough, 4.0);
    float dd = NdH * NdH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * dd * dd);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = NdV / (NdV * (1.0 - k) + k) * NdL / (NdL * (1.0 - k) + k);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    vec3 spec = D * G * F / (4.0 * NdV * NdL + 1e-4);
    vec3 kd = (1.0 - F) * (1.0 - metal);
    return (kd * albedo / PI + spec) * NdL;
}

vec4 pbr_shade() {
    vec3 albedo = to_linear(v_color * u_tint);
    if (u_use_tex == 1) albedo *= to_linear(texture(u_tex, v_uv).rgb);
    float ao = 1.0;
    float rough = u_roughness;
    float metal = u_metallic;
    vec3 Ng = normalize(v_normal);
    vec3 N = Ng;
    if (u_use_pbr_maps == 1) {
        albedo *= texture(u_albedo_map, v_uv).rgb;
        vec3 arm = texture(u_arm_map, v_uv).rgb;
        ao = arm.r;
        rough *= arm.g;
        metal *= arm.b;
        vec3 T = v_tangent.xyz;
        if (v_tangent.w != 0.0 && dot(T, T) > 1e-8) {
            T = normalize(T - Ng * dot(Ng, T));
            vec3 B = cross(Ng, T) * v_tangent.w;
            N = normalize(mat3(T, B, Ng) * (texture(u_normal_map, v_uv).xyz * 2.0 - 1.0));
        }
    }
    rough = clamp(rough, 0.045, 1.0);
    vec3 V = normalize(u_cam_pos.xyz - v_world_pos);
    vec3 L = normalize(-u_sun_dir.xyz);
    float NdV = max(dot(N, V), 1e-4);
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    float shadow = shadow_factor(Ng, L);

    vec3 direct = brdf_direct(N, V, L, albedo, F0, rough, metal) * u_sun_color.rgb * shadow;
    uint count = min(u_point_count.x, MAX_POINT_LIGHTS);
    for (uint i = 0u; i < count; ++i) {
        vec3 d = u_points[i].pos_radius.xyz - v_world_pos;
        float dist2 = dot(d, d);
        float r = u_points[i].pos_radius.w;
        float window = clamp(1.0 - pow(dist2 / (r * r), 2.0), 0.0, 1.0);
        vec3 radiance = u_points[i].color_intensity.rgb * u_points[i].color_intensity.w * window * window / (dist2 + 1.0);
        direct += brdf_direct(N, V, d * inversesqrt(max(dist2, 1e-8)), albedo, F0, rough, metal) * radiance;
    }

    vec3 Fr = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - NdV, 5.0);
    vec3 kd = (1.0 - Fr) * (1.0 - metal);
    vec3 irradiance = sh_irradiance(N);
    if (u_use_lightmap == 1) {
        vec4 lm = texture(u_lightmap, v_uv1);
        irradiance = lm.rgb * lm.a * RGBM_RANGE * mix(0.55, 1.0, shadow);
    }
    vec3 indirect = kd * albedo * irradiance * ao;
    if (u_use_env == 1) {
        vec3 R = reflect(-V, N);
        float lod = rough * float(textureQueryLevels(u_prefiltered) - 1);
        vec3 prefiltered = textureLod(u_prefiltered, R, lod).rgb;
        vec2 brdf = texture(u_brdf_lut, vec2(NdV, rough)).rg;
        vec3 energy = 1.0 + F0 * (1.0 / max(brdf.x + brdf.y, 1e-4) - 1.0);
        float spec_ao = clamp(pow(NdV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
        indirect += prefiltered * (F0 * brdf.x + brdf.y) * energy * spec_ao;
    }

    vec3 color = direct + indirect;
    color = mix(color, albedo * (1.0 + 2.6 * u_emissive), clamp(u_emissive, 0.0, 1.0));
    float dist = length(u_cam_pos.xyz - v_world_pos);
    float fog_factor = clamp(exp(-pow(dist * u_fog.w, 2.0)), 0.0, 1.0);
    return vec4(mix(to_linear(u_fog.rgb), color, fog_factor), 1.0);
}

out vec4 frag_color;

void main() {
    if (u_shading_mode == 0) {
        frag_color = pbr_shade();
        return;
    }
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
