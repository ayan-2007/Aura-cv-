"""LIQUID GLASS: the frame is a water surface (wave equation) you ripple with fingers and body; or turn yourself to chrome."""
from __future__ import annotations

import math

import numpy as np

from ..glcore import CAM, MASK, PingPong
from ..inputs import to_gl
from .base import Effect

WAVE = """
uniform sampler2D u_w, u_mask, u_mprev;
uniform vec4 u_drops[12];   // xy (GL uv), radius (uv-height), amplitude
uniform int u_nd;
uniform vec2 u_texel;
uniform float u_body, u_damp;
void main() {
    vec2 uv = v_uv;
    vec2 s = texture(u_w, uv).rg;
    float n = texture(u_w, uv + vec2(0.0, u_texel.y)).r + texture(u_w, uv - vec2(0.0, u_texel.y)).r
            + texture(u_w, uv + vec2(u_texel.x, 0.0)).r + texture(u_w, uv - vec2(u_texel.x, 0.0)).r;
    float nh = (n * 0.5 - s.g) * u_damp;
    for (int i = 0; i < 12; i++) {
        if (i >= u_nd) break;
        vec2 d = asp(uv - u_drops[i].xy);
        nh += u_drops[i].w * exp(-dot(d, d) / (u_drops[i].z * u_drops[i].z));
    }
    if (u_body != 0.0) {
        vec2 mu = vec2(uv.x, 1.0 - uv.y);
        nh += (texture(u_mask, mu).r - texture(u_mprev, mu).r) * u_body;
    }
    // soft edges so waves fade instead of ringing forever off the borders
    float edge = smoothstep(0.0, 0.03, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    f_color = vec4(clamp(nh, -6.0, 6.0) * edge, s.r, 0.0, 1.0);
}
"""

RENDER = CAM + MASK + """
uniform sampler2D u_w;
uniform vec2 u_wtexel;
uniform int u_mode;
uniform vec3 u_tint, u_metal;
uniform float u_refr;
float H(vec2 uv) { return texture(u_w, uv).r; }
void main() {
    vec2 uv = v_uv;
    vec2 e = u_wtexel;
    float h = H(uv);
    float hl = H(uv - vec2(e.x, 0.0)), hr = H(uv + vec2(e.x, 0.0));
    float hd = H(uv - vec2(0.0, e.y)), hu = H(uv + vec2(0.0, e.y));
    vec2 grad = vec2(hr - hl, hu - hd);
    float lap = hl + hr + hd + hu - 4.0 * h;
    vec3 N = normalize(vec3(-grad * 7.0, 1.0));
    vec3 L = normalize(vec3(-0.45, 0.6, 0.65));
    vec3 Hv = normalize(L + vec3(0.0, 0.0, 1.0));
    vec2 off = N.xy * u_refr;
    vec3 water;
    water.r = cam(uv + off * 1.00).r;
    water.g = cam(uv + off * 1.04).g;
    water.b = cam(uv + off * 1.08).b;
    water *= 1.0 + clamp(-lap * 9.0, -0.35, 1.8);
    float spec = pow(max(dot(N, Hv), 0.0), 260.0) * smoothstep(0.001, 0.006, length(grad));
    water = water * u_tint + vec3(1.0, 0.97, 0.92) * spec * 1.6;
    vec3 col = water;
    if (u_mode == 1) {
        float m = maskAt(uv, 0.5);
        if (m > 0.01) {
            float dx = 1.5 / 480.0, dy = 1.5 / 270.0;
            vec2 gm = vec2(maskAt(uv + vec2(dx, 0.0), 2.5) - maskAt(uv - vec2(dx, 0.0), 2.5),
                           maskAt(uv + vec2(0.0, dy), 2.5) - maskAt(uv - vec2(0.0, dy), 2.5));
            float lc = luma(camLod(uv, 1.0));
            vec2 gb = vec2(luma(camLod(uv + vec2(2.0 / 1280.0, 0.0), 1.0)) - luma(camLod(uv - vec2(2.0 / 1280.0, 0.0), 1.0)),
                           luma(camLod(uv + vec2(0.0, 2.0 / 720.0), 1.0)) - luma(camLod(uv - vec2(0.0, 2.0 / 720.0), 1.0)));
            vec3 Nm = normalize(vec3(-gm * 3.2 - gb * 2.5 - grad * 3.5, 1.0));
            vec3 R = reflect(vec3(0.0, 0.0, -1.0), Nm);
            vec3 env = camLod(uv + R.xy * 0.35, 4.5);
            float el = luma(env);
            vec3 metal = mix(vec3(el), env, 0.35);
            metal = pow(metal * 1.4, vec3(1.5)) * u_metal * 1.15;
            float fres = pow(1.0 - Nm.z, 2.0);
            float sp = pow(max(dot(Nm, Hv), 0.0), 90.0);
            float band = 0.5 + 0.5 * sin(R.y * 9.0 + R.x * 4.0 + u_time * 0.6);
            metal += u_metal * band * 0.08 + vec3(1.0) * (sp * 3.0 + fres * 0.6);
            metal += u_metal * lc * 0.18;
            col = mix(water, metal, smoothstep(0.3, 0.7, m));
        }
    }
    f_color = vec4(col, 1.0);
}
"""


class Glass(Effect):
    key = "glass"
    title = "LIQUID GLASS"
    subtitle = "The screen is water · touch it, splash it · or turn into liquid chrome"
    tagline = "Ripple reality like water"
    accent = (0.45, 0.95, 1.0)
    needs = ("seg", "hands")
    hints = (("FINGERS", "ripple"), ("PINCH", "splash"), ("MOVE", "body waves"), ("V", "water / chrome"),
             ("D", "rain drops"), ("SPACE", "big splash"))
    post = {"bloom": 0.8, "exposure": 1.0, "vig": 0.4, "ca": 0.4, "grain": 0.025, "thresh": 1.0}
    SIM = (480, 270)
    METALS = [((0.95, 0.97, 1.0), "SILVER"), ((1.0, 0.78, 0.42), "GOLD"), ((0.75, 0.55, 1.0), "IRIDIUM")]

    def __init__(self, eng):
        super().__init__(eng)
        self.w = PingPong(self.ctx, self.SIM, 2, "f4")
        self.p_wave = self.gl.prog(WAVE)
        self.p_render = self.gl.prog(RENDER)
        self.mode = 0
        self.metal = 0
        self.rain = True
        self.pending: list = []
        from studio.gfx import Particles
        self.glints = Particles(1200, self.rng)

    def enter(self):
        self.w.clear()

    def on_key(self, k):
        if k == "v":
            if self.mode == 0:
                self.mode = 1
            else:
                self.metal = (self.metal + 1) % len(self.METALS)
                if self.metal == 0:
                    self.mode = 0
            self.eng.toast("Water" if self.mode == 0 else "Liquid chrome: " + self.METALS[self.metal][1])
        elif k == "d":
            self.rain = not self.rain
            self.eng.toast("Rain drops " + ("ON" if self.rain else "OFF"))
        elif k == " ":
            c = to_gl(self.eng.inputs.body_center)
            self.pending.append((c[0], c[1], 0.05, 9.0))
            self.shake = 6
        elif k == "c":
            self.w.clear()
        else:
            return False
        return True

    def update(self, inp, dt, t):
        drops = list(self.pending)
        self.pending.clear()
        for h in inp.hands:
            for i in (8, 12, 4):
                sp = h.speed(i)
                if sp > 60:
                    g = to_gl(h.lm[i])
                    drops.append((g[0], g[1], 0.013, min(1.0, sp / 1600.0) * 0.5))
            if h.pinch_down:
                g = to_gl(h.pinch_point)
                drops.append((g[0], g[1], 0.018, 3.0))
                self.glints.emit(h.pinch_point, 40, speed=(80, 400), life=(0.2, 0.6), color=(2.5, 3.0, 3.2),
                                 size=(1.0, 2.0))
        if self.rain and self.rng.random() < dt * 3:
            drops.append((self.rng.random(), self.rng.random(), 0.009, self.rng.uniform(0.5, 1.4)))
        drops = drops[:12]
        D = np.zeros((12, 4), np.float32)
        if drops:
            D[:len(drops)] = drops
        gl = self.gl
        gl.blend(None)
        texel = (1.0 / self.SIM[0], 1.0 / self.SIM[1])
        body = 0.9 if inp.mask_new else 0.0
        for step in range(3):
            gl.run(self.p_wave, self.w.write, {"u_w": self.w.read.tex, "u_mask": inp.mask_tex,
                                               "u_mprev": inp.mask_prev},
                   u_drops=D, u_nd=len(drops) if step == 0 else 0, u_texel=texel,
                   u_body=body if step == 0 else 0.0, u_damp=0.986)
            self.w.swap()
        self.glints.update(dt, gravity=(0, 600), drag=1.0)

    def render(self, scene, inp, dt, t):
        gl = self.gl
        gl.blend(None)
        gl.run(self.p_render, scene, self.textures(inp, u_w=self.w.read.tex),
               u_wtexel=(1.0 / self.SIM[0], 1.0 / self.SIM[1]), u_mode=self.mode, u_tint=(0.93, 1.0, 1.04),
               u_metal=self.METALS[self.metal][0], u_refr=0.032)
        self.eng.sparks.draw(scene.fbo, self.glints, streak=0.015)
