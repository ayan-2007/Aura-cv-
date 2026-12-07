"""STARDUST: ~200k GPU-simulated stars assemble into a pointillist image of you; hands stir, fists gather, open = supernova."""
from __future__ import annotations

import math

import moderngl
import numpy as np

from ..glcore import CAM, MASK
from ..inputs import to_gl
from .base import Effect

PW, PH = 448, 448          # particle state texture -> 200,704 stars

SIM = MASK + """
uniform sampler2D u_state;
uniform vec4 u_pts[10];
uniform int u_n;
uniform vec4 u_gather;      // xy (GL uv), strength, swirl
uniform vec4 u_burst;       // xy, strength, 0
uniform float u_dt, u_form, u_flow;
uniform vec2 u_sres;
vec3 pickHome(vec2 seed) {
    for (int k = 0; k < 6; k++) {
        vec2 h = hash22(seed * 1.37 + float(k) * 17.31);
        float m = maskAt(h, 0.5);
        if (m > 0.5) return vec3(h, smoothstep(0.5, 0.8, m));
    }
    return vec3(hash22(seed * 1.37), 0.0);
}
vec2 curl(vec2 p) {
    float e = 0.02;
    float a = fbm3(p + vec2(0, e)), b = fbm3(p - vec2(0, e));
    float c = fbm3(p + vec2(e, 0)), d = fbm3(p - vec2(e, 0));
    return vec2(a - b, -(c - d)) / (2.0 * e);
}
void main() {
    ivec2 ij = ivec2(gl_FragCoord.xy);
    vec4 s = texelFetch(u_state, ij, 0);
    vec2 pos = s.xy, vel = s.zw;
    vec2 seed = vec2(ij) + 0.5;
    vec3 ph = pickHome(seed);
    vec2 home = ph.xy;
    float r1 = hash12(seed * 3.11);
    vec2 acc = vec2(0.0);
    // ambient nebula flow (slow curl noise)
    vec2 fl = curl(pos * vec2(2.2 * u_aspect, 2.2) + vec2(u_time * 0.03, -u_time * 0.02)) * 0.035 * u_flow;
    float atHome = ph.z * u_form * (1.0 - clamp(u_gather.z, 0.0, 1.0) * 0.92);
    acc += (fl - vel) * 0.9 * (1.0 - atHome);
    // stars whose home lies inside your silhouette fly home and hold the image of you
    vec2 dh = home - pos;
    acc += (dh * 38.0 - vel * 9.0) * atHome;
    // hands: fingertips push a glowing wake and swirl the stars around them
    for (int i = 0; i < 10; i++) {
        if (i >= u_n) break;
        vec2 d = asp(pos - u_pts[i].xy);
        float r2 = dot(d, d);
        float k = exp(-r2 / 0.0035);
        vec2 dn = d / sqrt(r2 + 1e-6);
        acc += u_pts[i].zw * k * 9.0;
        acc += (dn * 0.9 + vec2(-dn.y, dn.x) * 0.6) * k * 2.2 / vec2(u_aspect, 1.0);
    }
    // a fist becomes a gravity well with orbital swirl
    if (u_gather.z > 0.0) {
        vec2 d = asp(u_gather.xy - pos);
        float r = length(d) + 1e-4;
        vec2 dn = d / r;
        float g = u_gather.z * (0.35 + 0.65 * r1) / (r * 3.0 + 0.08);
        acc += (dn * g * 1.5 + vec2(-dn.y, dn.x) * g * u_gather.w) / vec2(u_aspect, 1.0);
        acc -= vel * 1.2 * u_gather.z;
    }
    // supernova impulse
    if (u_burst.z > 0.0) {
        vec2 d = asp(pos - u_burst.xy);
        float r = length(d) + 1e-4;
        vel += (d / r) / vec2(u_aspect, 1.0) * u_burst.z * (0.4 + r1 * 1.2) * exp(-r * 1.2);
    }
    vel += acc * u_dt;
    pos += vel * u_dt;
    // keep the universe on screen
    if (pos.x < -0.05) pos.x += 1.1; if (pos.x > 1.05) pos.x -= 1.1;
    if (pos.y < -0.05) pos.y += 1.1; if (pos.y > 1.05) pos.y -= 1.1;
    f_color = vec4(pos, vel);
}
"""

DRAW_VERT = """
#version 330
uniform sampler2D u_state;
uniform sampler2D u_cam;
uniform sampler2D u_mask;
uniform ivec2 u_size;
uniform float u_scale, u_form, u_time;
uniform vec3 u_c1, u_c2;
uniform float u_gain;
out vec3 v_col;
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec2 hash22(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
vec3 pickHome(vec2 seed) {
    for (int k = 0; k < 6; k++) {
        vec2 h = hash22(seed * 1.37 + float(k) * 17.31);
        float m = textureLod(u_mask, vec2(h.x, 1.0 - h.y), 0.5).r;
        if (m > 0.5) return vec3(h, smoothstep(0.5, 0.8, m));
    }
    return vec3(hash22(seed * 1.37), 0.0);
}
void main() {
    ivec2 ij = ivec2(gl_VertexID % u_size.x, gl_VertexID / u_size.x);
    vec4 s = texelFetch(u_state, ij, 0);
    vec2 seed = vec2(ij) + 0.5;
    vec3 ph = pickHome(seed);
    vec2 home = ph.xy;
    float r1 = hash12(seed * 3.11), r2 = hash12(seed * 7.7);
    float m = ph.z * u_form;
    float settle = m * exp(-length(s.xy - home) * 60.0);
    vec3 camc = pow(max(texture(u_cam, vec2(s.x, 1.0 - s.y)).bgr, 0.0), vec3(2.2));
    float sp = length(s.zw);
    float tw = 0.65 + 0.35 * sin(u_time * (2.0 + r2 * 5.0) + r1 * 40.0);
    vec3 star = mix(u_c1, u_c2, r2) * (0.13 + 0.9 * pow(r1, 6.0)) * tw;
    vec3 hot = vec3(1.0, 0.9, 0.8) * clamp(sp * 0.8, 0.0, 1.0);
    v_col = (mix(star, camc * 1.7 + u_c2 * 0.06, settle) + hot) * u_gain;
    gl_PointSize = u_scale * (mix(1.0 + 1.6 * pow(r1, 4.0), 1.9, settle) + min(sp * 6.0, 2.0));
    gl_Position = vec4(s.xy * 2.0 - 1.0, 0.0, 1.0);
}
"""

DRAW_FRAG = """
#version 330
in vec3 v_col;
out vec4 f_color;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float a = max(0.0, 1.0 - dot(c, c));
    f_color = vec4(v_col * a * a, 1.0);
}
"""

SPACE = CAM + MASK + """
uniform vec3 u_c1, u_c2;
uniform float u_cam_k;
uniform vec4 u_gather;
void main() {
    vec2 uv = v_uv;
    vec2 p = asp(uv);
    float n1 = fbm(p * 2.2 + vec2(u_time * 0.01, 0.0));
    float n2 = fbm(p * 3.7 - n1 * 1.5 + vec2(0.0, u_time * 0.015));
    vec3 neb = mix(u_c1, u_c2, n2) * pow(n2, 3.0) * 0.32 + vec3(0.003, 0.004, 0.010);
    vec3 col = neb + cam(uv) * u_cam_k * (0.4 + 0.6 * maskAt(uv, 2.0));
    if (u_gather.z > 0.0) {
        float r = length(asp(uv - u_gather.xy));
        col += mix(u_c2, vec3(1.0), 0.5) * u_gather.z * 0.06 / (r * r * 60.0 + 0.05);
    }
    f_color = vec4(col, 1.0);
}
"""


class Stardust(Effect):
    key = "stardust"
    title = "STARDUST"
    subtitle = "200,000 stars become you · sweep to scatter · fist to gather"
    tagline = "Become a living galaxy"
    accent = (0.7, 0.6, 1.0)
    needs = ("seg", "hands")
    hints = (("SWEEP", "scatter stars"), ("FIST", "gravity well"), ("OPEN", "supernova"), ("SPACE", "big bang"),
             ("P", "palette"))
    post = {"bloom": 1.15, "exposure": 1.05, "vig": 0.55, "ca": 0.7, "grain": 0.03, "thresh": 0.85}
    PALETTES = [((0.35, 0.45, 1.0), (1.0, 0.45, 0.85), "NEBULA"), ((0.2, 0.9, 1.0), (0.35, 0.4, 1.0), "AURORA"),
                ((1.0, 0.55, 0.2), (1.0, 0.2, 0.35), "SUPERNOVA"), ((0.7, 0.8, 1.0), (1.0, 0.95, 0.85), "WHITE DWARF")]

    def __init__(self, eng):
        super().__init__(eng)
        ctx = self.ctx
        self.state = [ctx.texture((PW, PH), 4, dtype="f4") for _ in range(2)]
        for t in self.state:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fbos = [ctx.framebuffer(color_attachments=[t]) for t in self.state]
        self.cur = 0
        self.sim = self.gl.prog(SIM)
        self.draw = ctx.program(vertex_shader=DRAW_VERT, fragment_shader=DRAW_FRAG)
        self.vao = ctx.vertex_array(self.draw, [])
        self.space = self.gl.prog(SPACE)
        self.gather = 0.0
        self.gather_pt = np.array([640.0, 360.0], np.float32)
        self.burst = None
        self.form = 0.0
        self.pal = 0
        self.reset()

    def reset(self):
        n = PW * PH
        st = np.zeros((n, 4), np.float32)
        st[:, 0:2] = self.rng.random((n, 2))
        self.state[self.cur].write(st.tobytes())

    def enter(self):
        self.reset()
        self.form = 0.0

    def on_key(self, k):
        if k == "p":
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.eng.toast("Palette: " + self.PALETTES[self.pal][2])
        elif k == " ":
            self.burst = (self.eng.inputs.body_center, 1.6)
            self.flash, self.flash_col, self.shake = 0.3, self.PALETTES[self.pal][1], 10
        elif k == "c":
            self.reset()
        else:
            return False
        return True

    def update(self, inp, dt, t):
        dt = min(dt, 1 / 30)
        self.form += ((1.0 if inp.body_present else 0.0) - self.form) * (1 - math.exp(-dt * 2.0))
        fists = [h for h in inp.hands if h.gesture == "fist"]
        if fists:
            p = np.mean([h.center for h in fists], 0)
            if self.gather < 0.05:
                self.gather_pt = p.astype(np.float32)
            self.gather_pt += (p - self.gather_pt) * (1 - math.exp(-dt * 12))
            self.gather = min(1.0 + 0.5 * (len(fists) - 1), self.gather + dt * 0.9)
            self.shake = max(self.shake, self.gather * 2.5)
        else:
            if self.gather > 0.45:
                self.burst = (tuple(self.gather_pt), 0.8 + self.gather)
                self.flash, self.flash_col, self.shake = 0.15 + 0.15 * self.gather, self.PALETTES[self.pal][1], 14
            self.gather = 0.0

        gl = self.gl
        gl.blend(None)
        pts, n = self.hand_points(inp, idx=(8, 12, 4, 0), max_n=10)
        pts[:, 2:4] *= 0.5
        g = to_gl(self.gather_pt)
        burst = (0.0, 0.0, 0.0, 0.0)
        if self.burst is not None:
            b = to_gl(self.burst[0])
            burst = (b[0], b[1], self.burst[1], 0.0)
            self.burst = None
        src, dst = self.cur, 1 - self.cur
        gl.run(self.sim, self.fbos[dst], {"u_state": self.state[src], "u_mask": inp.mask_tex}, u_pts=pts, u_n=n,
               u_gather=(g[0], g[1], self.gather, 2.4), u_burst=burst, u_dt=dt, u_form=self.form, u_flow=1.0)
        self.cur = dst

    def render(self, scene, inp, dt, t):
        gl = self.gl
        c1, c2, _ = self.PALETTES[self.pal]
        g = to_gl(self.gather_pt)
        gl.blend(None)
        gl.run(self.space, scene, self.textures(inp), u_c1=c1, u_c2=c2, u_cam_k=0.05,
               u_gather=(g[0], g[1], self.gather, 0.0))
        scene.fbo.use()
        gl.blend("add")
        d = self.draw
        self.state[self.cur].use(0)
        inp.cam_tex.use(1)
        inp.mask_tex.use(2)
        d["u_state"].value, d["u_cam"].value, d["u_mask"].value = 0, 1, 2
        d["u_size"].value = (PW, PH)
        d["u_scale"].value = scene.size[1] / 720.0
        d["u_form"].value = self.form
        d["u_time"].value = t
        d["u_gain"].value = 1.0 - 0.6 * min(1.0, self.gather)
        d["u_c1"].value, d["u_c2"].value = c1, c2
        self.vao.render(moderngl.POINTS, vertices=PW * PH)
        gl.blend(None)

    def draw_ui(self, ui, t):
        if not self.eng.inputs.body_present:
            ui.text("STEP INTO THE FRAME", 640, 600, 22, anchor=(0.5, 0.5), weight="SemiBold", spacing=6,
                    alpha=0.55 + 0.45 * math.sin(t * 3))
