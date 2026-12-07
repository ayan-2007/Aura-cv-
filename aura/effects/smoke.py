"""SPIRIT SMOKE: real-time GPU fluid simulation (stable fluids + vorticity) stirred by your hands and your body."""
from __future__ import annotations

import math

import numpy as np

from ..glcore import CAM, MASK, PingPong, Target
from ..inputs import to_gl
from .base import Effect

ADVECT = """
uniform sampler2D u_vel, u_src;
uniform vec2 u_vtexel;
uniform float u_dt, u_diss, u_floor;
void main() {
    vec2 coord = v_uv - u_dt * texture(u_vel, v_uv).xy * u_vtexel;
    vec4 c = texture(u_src, coord) / (1.0 + u_diss * u_dt);
    if (u_floor > 0.0) c = max(c - u_floor * u_dt, vec4(0.0));
    f_color = c;
}
"""

CURL = """
uniform sampler2D u_vel;
uniform vec2 u_texel;
void main() {
    float L = texture(u_vel, v_uv - vec2(u_texel.x, 0)).y, R = texture(u_vel, v_uv + vec2(u_texel.x, 0)).y;
    float T = texture(u_vel, v_uv + vec2(0, u_texel.y)).x, B = texture(u_vel, v_uv - vec2(0, u_texel.y)).x;
    f_color = vec4(0.5 * (R - L - T + B), 0, 0, 1);
}
"""

VORT = """
uniform sampler2D u_vel, u_curl;
uniform vec2 u_texel;
uniform float u_curlk, u_dt;
void main() {
    float L = texture(u_curl, v_uv - vec2(u_texel.x, 0)).x, R = texture(u_curl, v_uv + vec2(u_texel.x, 0)).x;
    float T = texture(u_curl, v_uv + vec2(0, u_texel.y)).x, B = texture(u_curl, v_uv - vec2(0, u_texel.y)).x;
    float C = texture(u_curl, v_uv).x;
    vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
    force /= length(force) + 1e-4;
    force *= u_curlk * C;
    force.y *= -1.0;
    vec2 v = texture(u_vel, v_uv).xy + force * u_dt;
    f_color = vec4(clamp(v, -1000., 1000.), 0, 1);
}
"""

DIV = """
uniform sampler2D u_vel;
uniform vec2 u_texel;
void main() {
    vec2 C = texture(u_vel, v_uv).xy;
    float L = texture(u_vel, v_uv - vec2(u_texel.x, 0)).x, R = texture(u_vel, v_uv + vec2(u_texel.x, 0)).x;
    float T = texture(u_vel, v_uv + vec2(0, u_texel.y)).y, B = texture(u_vel, v_uv - vec2(0, u_texel.y)).y;
    if (v_uv.x - u_texel.x < 0.) L = -C.x;
    if (v_uv.x + u_texel.x > 1.) R = -C.x;
    if (v_uv.y + u_texel.y > 1.) T = -C.y;
    if (v_uv.y - u_texel.y < 0.) B = -C.y;
    f_color = vec4(0.5 * (R - L + T - B), 0, 0, 1);
}
"""

SCALE = """
uniform sampler2D u_src;
uniform float u_k;
void main() { f_color = texture(u_src, v_uv) * u_k; }
"""

JACOBI = """
uniform sampler2D u_p, u_div;
uniform vec2 u_texel;
void main() {
    float L = texture(u_p, v_uv - vec2(u_texel.x, 0)).x, R = texture(u_p, v_uv + vec2(u_texel.x, 0)).x;
    float T = texture(u_p, v_uv + vec2(0, u_texel.y)).x, B = texture(u_p, v_uv - vec2(0, u_texel.y)).x;
    f_color = vec4((L + R + B + T - texture(u_div, v_uv).x) * 0.25, 0, 0, 1);
}
"""

GRAD = """
uniform sampler2D u_p, u_vel;
uniform vec2 u_texel;
void main() {
    float L = texture(u_p, v_uv - vec2(u_texel.x, 0)).x, R = texture(u_p, v_uv + vec2(u_texel.x, 0)).x;
    float T = texture(u_p, v_uv + vec2(0, u_texel.y)).x, B = texture(u_p, v_uv - vec2(0, u_texel.y)).x;
    f_color = vec4(texture(u_vel, v_uv).xy - vec2(R - L, T - B), 0, 1);
}
"""

SPLAT = """
uniform sampler2D u_target;
uniform vec4 u_pts[12];     // xy = GL uv, z = radius, w unused
uniform vec4 u_cols[12];    // rgb = value added
uniform int u_n;
void main() {
    vec4 base = texture(u_target, v_uv);
    vec3 add = vec3(0.);
    for (int i = 0; i < 12; i++) {
        if (i >= u_n) break;
        vec2 p = v_uv - u_pts[i].xy;
        p.x *= u_aspect;
        add += exp(-dot(p, p) / u_pts[i].z) * u_cols[i].rgb;
    }
    f_color = vec4(base.rgb + add, 1.0);
}
"""

BODY = MASK + """
uniform sampler2D u_target, u_mprev;
uniform float u_k;
uniform int u_dye;
uniform vec3 u_col;
float mp(vec2 uv) { return texture(u_mprev, vec2(uv.x, 1.0 - uv.y)).r; }
void main() {
    vec4 base = texture(u_target, v_uv);
    float m = maskAt(v_uv, 0.0);
    float d = m - mp(v_uv);
    vec2 e = vec2(1.0 / 480.0, 1.0 / 270.0) * 2.0;
    vec2 g = vec2(maskAt(v_uv + vec2(e.x, 0), 0.) - maskAt(v_uv - vec2(e.x, 0), 0.),
                  maskAt(v_uv + vec2(0, e.y), 0.) - maskAt(v_uv - vec2(0, e.y), 0.));
    if (u_dye == 1) {
        float edge = length(g);
        f_color = vec4(base.rgb + u_col * (abs(d) * u_k + edge * 0.02), 1.0);
    } else {
        f_color = vec4(base.xy - g * d * u_k + vec2(0.0, edge_lift(m, g)), 0.0, 1.0);
    }
}
"""
BODY = BODY.replace("edge_lift(m, g)", "length(g) * 7.0")

DISPLAY = CAM + MASK + """
uniform sampler2D u_dye;
uniform vec2 u_dtexel;
uniform float u_behind;
void main() {
    vec3 bg = cam(v_uv);
    vec3 c = texture(u_dye, v_uv).rgb;
    float lc = length(c);
    float dx = length(texture(u_dye, v_uv + vec2(u_dtexel.x, 0)).rgb) - length(texture(u_dye, v_uv - vec2(u_dtexel.x, 0)).rgb);
    float dy = length(texture(u_dye, v_uv + vec2(0, u_dtexel.y)).rgb) - length(texture(u_dye, v_uv - vec2(0, u_dtexel.y)).rgb);
    vec3 n = normalize(vec3(dx, dy, 0.35));
    float diff = clamp(dot(n, normalize(vec3(-0.4, 0.6, 1.0))) * 0.6 + 0.55, 0.45, 1.25);
    vec3 smoke = c / (1.0 + lc * 1.1) * diff * smoothstep(0.02, 0.4, lc);
    smoke = max(mix(vec3(luma(smoke)), smoke, 1.6), 0.0);
    vec3 dark = bg * mix(0.62, 0.45, clamp(lc, 0., 1.));
    vec3 col = dark * exp(-lc * 0.45) + smoke * 0.95;
    float m = maskAt(v_uv, 0.0) * u_behind;
    col = mix(col, bg * 0.95 + smoke * 0.25, m);
    f_color = vec4(col, 1.0);
}
"""


class Smoke(Effect):
    key = "smoke"
    title = "SPIRIT SMOKE"
    subtitle = "Sweep your hands through living smoke"
    tagline = "Real-time fluid you can touch"
    accent = (0.55, 0.75, 1.0)
    needs = ("hands", "seg")
    hints = (("MOVE HANDS", "stir"), ("PINCH", "burst"), ("BODY", "trails smoke"), ("B", "body smoke"),
             ("V", "front / behind"), ("C", "clear"))
    post = {"bloom": 1.1, "exposure": 1.05, "vig": 0.4, "ca": 0.5, "grain": 0.03, "thresh": 0.9}
    SIM = (256, 144)
    DYE = (768, 432)

    def __init__(self, eng):
        super().__init__(eng)
        ctx = self.ctx
        gl = self.gl
        self.vel = PingPong(ctx, self.SIM, 2, "f2")
        self.dye = PingPong(ctx, self.DYE, 4, "f2")
        self.prs = PingPong(ctx, self.SIM, 1, "f2")
        self.div = Target(ctx, self.SIM, 1, "f2")
        self.curl = Target(ctx, self.SIM, 1, "f2")
        self.p = {k: gl.prog(v) for k, v in dict(advect=ADVECT, curl=CURL, vort=VORT, div=DIV, scale=SCALE,
                                                  jacobi=JACOBI, grad=GRAD, splat=SPLAT, body=BODY,
                                                  display=DISPLAY).items()}
        self.body = True
        self.behind = 0.0
        self.hue = 0.0

    def enter(self):
        for pp in (self.vel, self.dye, self.prs):
            pp.clear()

    def on_key(self, k):
        if k == "b":
            self.body = not self.body
            self.eng.toast("Body smoke " + ("ON" if self.body else "OFF"))
        elif k == "v":
            self.behind = 1.0 - self.behind
            self.eng.toast("Smoke " + ("behind you" if self.behind else "in front"))
        elif k == "c":
            self.enter()
        else:
            return False
        return True

    def _splat(self, target: PingPong, pts, cols):
        n = min(len(pts), 12)
        if n == 0:
            return
        P = np.zeros((12, 4), np.float32)
        C = np.zeros((12, 4), np.float32)
        P[:n] = pts[:n]
        C[:n, :3] = cols[:n]
        self.gl.run(self.p["splat"], target.write, {"u_target": target.read.tex}, u_pts=P, u_cols=C, u_n=n)
        target.swap()

    def update(self, inp, dt, t):
        gl = self.gl
        gl.blend(None)
        dt = min(dt, 1 / 30)
        self.hue = (self.hue + dt * 0.06) % 1.0
        vt = (1.0 / self.SIM[0], 1.0 / self.SIM[1])

        # ---- input splats
        vpts, vcols, dpts, dcols = [], [], [], []
        import colorsys
        for hi, h in enumerate(inp.hands):
            for li, lm_i in enumerate((8, 12, 0)):
                p = h.lm[lm_i] if lm_i else h.center
                v = h.vel[lm_i] if lm_i else h.vel[[0, 5, 9, 13, 17]].mean(0)
                sp = float(np.linalg.norm(v))
                if sp < 25:
                    continue
                g = to_gl(p)
                vv = (v[0] / 1280 * self.SIM[0] * 1.7, -v[1] / 720 * self.SIM[1] * 1.7)
                vpts.append((g[0], g[1], 0.0022 if lm_i else 0.006, 0))
                vcols.append((vv[0], vv[1], 0))
                k = min(1.0, sp / 900.0) * (0.12 if lm_i else 0.065)
                hue = (self.hue + hi * 0.33 + li * 0.04) % 1.0
                r, gg, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
                dpts.append((g[0], g[1], 0.0018 if lm_i else 0.005, 0))
                dcols.append((r * k, gg * k, b * k))
            if h.pinch_down:
                c = to_gl(h.pinch_point)
                for j in range(8):
                    a = j * math.tau / 8
                    vpts.append((c[0] + math.cos(a) * 0.01, c[1] + math.sin(a) * 0.017, 0.003, 0))
                    vcols.append((math.cos(a) * 260, math.sin(a) * 260, 0))
                r, gg, b = colorsys.hsv_to_rgb((self.hue + 0.5) % 1, 0.7, 1.0)
                dpts.append((c[0], c[1], 0.006, 0))
                dcols.append((r * 2.2, gg * 2.2, b * 2.2))
        for i in range(0, len(vpts), 12):
            self._splat(self.vel, vpts[i:i + 12], vcols[i:i + 12])
        for i in range(0, len(dpts), 12):
            self._splat(self.dye, dpts[i:i + 12], dcols[i:i + 12])

        # ---- the body pushes and emits smoke where it moves
        if self.body and inp.mask_new:
            r, gg, b = colorsys.hsv_to_rgb((self.hue + 0.6) % 1, 0.75, 1.0)
            texs = {"u_target": self.vel.read.tex, "u_mask": inp.mask_tex, "u_mprev": inp.mask_prev}
            gl.run(self.p["body"], self.vel.write, texs, u_k=900.0, u_dye=0, u_col=(0.0, 0.0, 0.0))
            self.vel.swap()
            texs = {"u_target": self.dye.read.tex, "u_mask": inp.mask_tex, "u_mprev": inp.mask_prev}
            gl.run(self.p["body"], self.dye.write, texs, u_k=0.35, u_dye=1, u_col=(r, gg, b))
            self.dye.swap()

        # ---- fluid step
        gl.run(self.p["curl"], self.curl, {"u_vel": self.vel.read.tex}, u_texel=vt)
        gl.run(self.p["vort"], self.vel.write, {"u_vel": self.vel.read.tex, "u_curl": self.curl.tex}, u_texel=vt,
               u_curlk=22.0, u_dt=dt)
        self.vel.swap()
        gl.run(self.p["div"], self.div, {"u_vel": self.vel.read.tex}, u_texel=vt)
        gl.run(self.p["scale"], self.prs.write, {"u_src": self.prs.read.tex}, u_k=0.8)
        self.prs.swap()
        for _ in range(22):
            gl.run(self.p["jacobi"], self.prs.write, {"u_p": self.prs.read.tex, "u_div": self.div.tex}, u_texel=vt)
            self.prs.swap()
        gl.run(self.p["grad"], self.vel.write, {"u_p": self.prs.read.tex, "u_vel": self.vel.read.tex}, u_texel=vt)
        self.vel.swap()
        gl.run(self.p["advect"], self.vel.write, {"u_vel": self.vel.read.tex, "u_src": self.vel.read.tex},
               u_vtexel=vt, u_dt=dt, u_diss=0.5, u_floor=0.0)
        self.vel.swap()
        gl.run(self.p["advect"], self.dye.write, {"u_vel": self.vel.read.tex, "u_src": self.dye.read.tex},
               u_vtexel=vt, u_dt=dt, u_diss=1.1, u_floor=0.25)
        self.dye.swap()

    def render(self, scene, inp, dt, t):
        self.gl.blend(None)
        self.gl.run(self.p["display"], scene, self.textures(inp, u_dye=self.dye.read.tex),
                    u_dtexel=(1.0 / self.DYE[0], 1.0 / self.DYE[1]), u_behind=self.behind)
