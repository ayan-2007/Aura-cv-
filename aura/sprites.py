"""GPU drawing of CPU-simulated things: motion-stretched HDR spark particles and glowing ribbons (lightning, trails)."""
from __future__ import annotations

import math

import moderngl
import numpy as np

from .glcore import GL

SPARK_VERT = """
#version 330
in vec2 in_corner;
in vec2 i_pos;
in vec2 i_vel;
in vec3 i_col;
in float i_size;
uniform vec2 u_vres;
uniform float u_streak;
out vec2 v_c;
out vec3 v_col;
void main() {
    float sp = length(i_vel);
    vec2 ax = sp > 1e-3 ? i_vel / sp : vec2(1.0, 0.0);
    vec2 ay = vec2(-ax.y, ax.x);
    float len = i_size + sp * u_streak;
    vec2 p = i_pos + ax * in_corner.x * len + ay * in_corner.y * i_size;
    gl_Position = vec4(p.x / u_vres.x * 2.0 - 1.0, 1.0 - p.y / u_vres.y * 2.0, 0.0, 1.0);
    v_c = in_corner;
    v_col = i_col;
}
"""

SPARK_FRAG = """
#version 330
in vec2 v_c;
in vec3 v_col;
out vec4 f_color;
void main() {
    float d = dot(v_c, v_c);
    float a = exp(-d * 3.5) - 0.03;
    if (a <= 0.0) discard;
    f_color = vec4(v_col * a, 1.0);
}
"""

RIBBON_VERT = """
#version 330
in vec2 in_pos;
in float in_across;
in vec3 in_col;
uniform vec2 u_vres;
out float v_x;
out vec3 v_col;
void main() {
    gl_Position = vec4(in_pos.x / u_vres.x * 2.0 - 1.0, 1.0 - in_pos.y / u_vres.y * 2.0, 0.0, 1.0);
    v_x = in_across;
    v_col = in_col;
}
"""

RIBBON_FRAG = """
#version 330
in float v_x;
in vec3 v_col;
out vec4 f_color;
void main() {
    float a = exp(-v_x * v_x * 4.0);
    float core = pow(a, 10.0);
    f_color = vec4(v_col * (a * 0.6 + core * 1.6), 1.0);
}
"""


class SparkRenderer:
    def __init__(self, gl: GL, cap: int = 12000):
        self.gl = gl
        ctx = gl.ctx
        self.cap = cap
        self.prog = ctx.program(vertex_shader=SPARK_VERT, fragment_shader=SPARK_FRAG)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4")
        self.qbuf = ctx.buffer(quad.tobytes())
        self.ibuf = ctx.buffer(reserve=cap * 8 * 4, dynamic=True)
        self.vao = ctx.vertex_array(self.prog, [
            (self.qbuf, "2f", "in_corner"),
            (self.ibuf, "2f 2f 3f 1f/i", "i_pos", "i_vel", "i_col", "i_size"),
        ])

    def draw(self, target_fbo, parts, streak=0.02, intensity=1.0, ramp=None, size_grow=0.0):
        n = min(len(parts), self.cap)
        if n == 0:
            return
        f = parts.frac()[-n:]
        if ramp is not None:
            col = ramp[(f * 255).astype(np.int32)] * (np.minimum(1.0, f * 3.0) * intensity)[:, None]
        else:
            col = parts.col[-n:] * (f * intensity)[:, None]
        size = parts.size[-n:] * (1.0 + (1.0 - f) * size_grow)
        data = np.empty((n, 8), np.float32)
        data[:, 0:2] = parts.pos[-n:]
        data[:, 2:4] = parts.vel[-n:]
        data[:, 4:7] = col
        data[:, 7] = size
        self.ibuf.write(data.tobytes())
        target_fbo.use()
        self.gl.blend("add")
        self.prog["u_vres"].value = (1280.0, 720.0)
        self.prog["u_streak"].value = streak
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)


class RibbonRenderer:
    """Accumulates polylines this frame and draws them as soft glowing quads (additive)."""

    def __init__(self, gl: GL, cap_segments: int = 60000):
        self.gl = gl
        ctx = gl.ctx
        self.cap = cap_segments
        self.prog = ctx.program(vertex_shader=RIBBON_VERT, fragment_shader=RIBBON_FRAG)
        self.buf = ctx.buffer(reserve=cap_segments * 6 * 6 * 4, dynamic=True)
        self.vao = ctx.vertex_array(self.prog, [(self.buf, "2f 1f 3f", "in_pos", "in_across", "in_col")])
        self.chunks: list[np.ndarray] = []

    def add(self, pts, width, color):
        pts = np.asarray(pts, np.float32)
        if len(pts) < 2:
            return
        p0, p1 = pts[:-1], pts[1:]
        d = p1 - p0
        ln = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
        d = d / ln
        n = np.stack([-d[:, 1], d[:, 0]], 1) * width
        ext = d * width * 0.5
        a0, a1 = p0 - ext, p1 + ext
        v = np.empty((len(p0), 6, 6), np.float32)
        corners = [(a0 + n, 1), (a0 - n, -1), (a1 + n, 1), (a1 + n, 1), (a0 - n, -1), (a1 - n, -1)]
        for k, (pos, s) in enumerate(corners):
            v[:, k, 0:2] = pos
            v[:, k, 2] = s
            v[:, k, 3:6] = color
        self.chunks.append(v.reshape(-1, 6))

    def flush(self, target_fbo):
        if not self.chunks:
            return
        data = np.concatenate(self.chunks)[: self.cap * 6]
        self.chunks.clear()
        self.buf.write(data.tobytes())
        target_fbo.use()
        self.gl.blend("add")
        self.prog["u_vres"].value = (1280.0, 720.0)
        self.vao.render(moderngl.TRIANGLES, vertices=len(data))


def bolt_points(p0, p1, rng, depth=6, rough=0.22):
    pts = np.array([p0, p1], np.float32)
    disp = float(np.linalg.norm(np.asarray(p1, np.float32) - np.asarray(p0, np.float32))) * rough
    for _ in range(depth):
        mids = (pts[:-1] + pts[1:]) * 0.5
        seg = pts[1:] - pts[:-1]
        nrm = np.stack([-seg[:, 1], seg[:, 0]], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6
        mids += nrm * rng.uniform(-disp, disp, (len(mids), 1)).astype(np.float32)
        out = np.empty((len(pts) + len(mids), 2), np.float32)
        out[0::2], out[1::2] = pts, mids
        pts = out
        disp *= 0.5
    return pts


def lightning(p0, p1, rng, depth=6, rough=0.22, branches=2):
    p0 = np.asarray(p0, np.float32)
    p1 = np.asarray(p1, np.float32)
    main = bolt_points(p0, p1, rng, depth, rough)
    paths = [(main, 1.0)]
    d = p1 - p0
    for _ in range(branches):
        if rng.random() < 0.75 and len(main) > 8:
            i = int(rng.integers(len(main) // 5, len(main) * 4 // 5))
            a = rng.uniform(-0.9, 0.9)
            ca, sa = math.cos(a), math.sin(a)
            v = np.array([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca], np.float32) * rng.uniform(0.18, 0.42)
            paths.append((bolt_points(main[i], main[i] + v, rng, max(2, depth - 2), rough * 1.2), 0.5))
    return paths


def draw_bolt(ribbons: RibbonRenderer, paths, color, width=1.0):
    """color: linear HDR RGB. Two passes: wide coloured halo + thin white-hot core."""
    c = np.asarray(color, np.float32)
    for pts, w in paths:
        ribbons.add(pts, 9.0 * width * w, c * 0.35)
        ribbons.add(pts, 2.2 * width * w, c * 0.6 + 2.5)
