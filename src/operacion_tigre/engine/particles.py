"""GPU particles: compute shader simulation in an SSBO, drawn as additive HDR point sprites."""

from __future__ import annotations

import numpy as np
from OpenGL.GL import (
    GL_ALL_BARRIER_BITS,
    GL_BLEND,
    GL_FALSE,
    GL_ONE,
    GL_POINTS,
    GL_PROGRAM_POINT_SIZE,
    GL_SHADER_STORAGE_BUFFER,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRUE,
    glBindBufferBase,
    glBindVertexArray,
    glBlendFunc,
    glCreateBuffers,
    glCreateVertexArrays,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDepthMask,
    glDisable,
    glDispatchCompute,
    glDrawArrays,
    glEnable,
    glMemoryBarrier,
    glNamedBufferStorage,
)

from operacion_tigre.engine.shader import FRAME_BLOCK, ShaderProgram, gl_create

MODE_OFF = 0
MODE_SPARKS = 1
MODE_CONFETTI = 2

PARTICLE_BLOCK = """
struct Particle { vec4 pos_life; vec4 vel_seed; };
layout(std430, binding = 1) buffer Particles { Particle particles[]; };
"""

PARTICLES_COMP = """
#version 460 core
layout(local_size_x = 128) in;
""" + PARTICLE_BLOCK + """
uniform float u_dt;
uniform float u_time;
uniform vec3 u_emitter;
uniform int u_mode;

float hash(float n) { return fract(sin(n) * 43758.5453); }

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= particles.length()) return;
    Particle p = particles[i];
    float seed = p.vel_seed.w;
    p.pos_life.w -= u_dt;

    if (p.pos_life.w <= 0.0) {
        if (u_mode == 0) { p.pos_life.w = 0.0; particles[i] = p; return; }
        float k = seed * 17.0 + u_time * 3.1;
        if (u_mode == 1) {
            float a = hash(k) * 6.2831853;
            float r = 0.15 + hash(k + 1.0) * 0.45;
            p.pos_life = vec4(u_emitter + vec3(cos(a) * r, hash(k + 2.0) * 0.4 - 0.2, sin(a) * r), 0.8 + hash(k + 3.0) * 1.0);
            p.vel_seed.xyz = vec3(cos(a) * 0.25, 0.9 + hash(k + 4.0) * 1.3, sin(a) * 0.25);
        } else {
            p.pos_life = vec4(hash(k) * 18.0 - 9.0, 5.0 + hash(k + 1.0) * 0.4, hash(k + 2.0) * 19.0 - 9.0, 3.0 + hash(k + 3.0) * 2.5);
            p.vel_seed.xyz = vec3(hash(k + 4.0) - 0.5, -1.1 - hash(k + 5.0) * 0.8, hash(k + 6.0) - 0.5);
        }
    }

    if (u_mode == 1) p.vel_seed.y -= 0.6 * u_dt;
    vec3 drift = u_mode == 2 ? vec3(sin(u_time * 3.0 + seed * 40.0), 0.0, cos(u_time * 2.3 + seed * 31.0)) * 0.6 : vec3(0.0);
    p.pos_life.xyz += (p.vel_seed.xyz + drift) * u_dt;
    if (p.pos_life.y < 0.02) p.pos_life.w = 0.0;
    particles[i] = p;
}
"""

PARTICLES_VERT = """
#version 460 core
""" + FRAME_BLOCK + PARTICLE_BLOCK + """
uniform int u_mode;
out vec4 v_color;
flat out int v_mode;

void main() {
    Particle p = particles[gl_VertexID];
    float life = p.pos_life.w;
    vec4 view_pos = u_view * vec4(p.pos_life.xyz, 1.0);
    gl_Position = u_proj * view_pos;
    float alive = step(0.001, life);
    float s = fract(p.vel_seed.w * 7.13);
    vec3 confetti = s < 0.25 ? vec3(2.4, 1.9, 0.3) : s < 0.5 ? vec3(2.4, 0.5, 0.6) : s < 0.75 ? vec3(0.4, 2.0, 2.4) : vec3(0.6, 2.4, 0.8);
    v_color = u_mode == 2 ? vec4(confetti, alive) : vec4(3.2, 2.4, 0.7, alive * clamp(life, 0.0, 1.0));
    gl_PointSize = alive * min((u_mode == 2 ? 70.0 : 46.0) / max(-view_pos.z, 0.5), 22.0);
    v_mode = u_mode;
}
"""

PARTICLES_FRAG = """
#version 460 core
in vec4 v_color;
flat in int v_mode;
out vec4 frag_color;

void main() {
    float d = length(gl_PointCoord - 0.5);
    float soft = v_mode == 2 ? 1.0 : smoothstep(0.5, 0.0, d);
    if (v_color.a * soft < 0.01) discard;
    frag_color = vec4(v_color.rgb, v_color.a * soft);
}
"""


class GpuParticles:
    def __init__(self, count: int = 2048) -> None:
        self.count = count
        seeds = np.zeros((count, 8), dtype=np.float32)
        rng = np.random.default_rng(7)
        seeds[:, 1] = 50.0
        seeds[:, 3] = rng.random(count, dtype=np.float32) * 2.0
        seeds[:, 7] = rng.random(count, dtype=np.float32)
        self.ssbo = gl_create(glCreateBuffers)
        glNamedBufferStorage(self.ssbo, seeds.nbytes, seeds, 0)
        self.sim = ShaderProgram(compute_src=PARTICLES_COMP)
        self.draw_prog = ShaderProgram(PARTICLES_VERT, PARTICLES_FRAG)
        self.empty_vao = gl_create(glCreateVertexArrays)
        self.mode = MODE_OFF

    def update(self, dt: float, time_sec: float, mode: int, emitter: tuple[float, float, float]) -> None:
        self.mode = mode
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, self.ssbo)
        self.sim.use()
        self.sim.set_float("u_dt", dt)
        self.sim.set_float("u_time", time_sec)
        self.sim.set_vec3("u_emitter", *emitter)
        self.sim.set_int("u_mode", mode)
        glDispatchCompute((self.count + 127) // 128, 1, 1)
        glMemoryBarrier(GL_ALL_BARRIER_BITS)

    def draw(self) -> None:
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, self.ssbo)
        glEnable(GL_PROGRAM_POINT_SIZE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE if self.mode == MODE_SPARKS else GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        self.draw_prog.use()
        self.draw_prog.set_int("u_mode", self.mode)
        glBindVertexArray(self.empty_vao)
        glDrawArrays(GL_POINTS, 0, self.count)
        glBindVertexArray(0)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)

    def delete(self) -> None:
        self.sim.delete()
        self.draw_prog.delete()
        glDeleteVertexArrays(1, [self.empty_vao])
        glDeleteBuffers(1, [self.ssbo])
