"""POWER SURGE: an energy aura of flames rising off your silhouette. Clench fists to charge, open them to burst."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..glcore import CAM, MASK
from ..inputs import to_gl
from ..sprites import draw_bolt, lightning
from .base import Effect

AURA = CAM + MASK + """
uniform float u_charge, u_level;
uniform vec3 u_c1, u_c2;
uniform vec3 u_wave;     // center xy (GL uv), radius
uniform float u_wavek;
void main() {
    vec2 uv = v_uv;
    if (u_wavek > 0.001) {
        vec2 wp = asp(uv - u_wave.xy);
        float wr = length(wp);
        float k = exp(-pow((wr - u_wave.z) / 0.05, 2.0)) * u_wavek;
        uv -= (wp / max(wr, 1e-4)) / vec2(u_aspect, 1.0) * k * 0.06;
    }
    float lv = u_level;
    float m0 = maskAt(uv, 0.0);
    float h = 0.05 + 0.20 * lv;
    float flame = 0.0;
    float n0 = fbm3(vec2(uv.x * 7.0, uv.y * 3.0 - u_time * 2.4)) - 0.5;
    float n1 = vnoise(vec2(uv.x * 13.0, uv.y * 6.0 - u_time * 3.1)) - 0.5;
    for (int i = 0; i < 8; i++) {
        float k = (float(i) + 1.0) / 8.0;
        float n = n0 + n1 * (k - 0.5) * 0.8;
        vec2 off = vec2(n * 0.09 * k, -h * k);
        float m = maskAt(uv + off, 1.0 + k * 2.5);
        flame = max(flame, m * (1.0 - k * 0.9));
    }
    float soft = maskAt(uv, 3.5);
    float rimOut = clamp((soft - m0) * 3.0, 0.0, 1.0);
    float rimIn = clamp((m0 - maskAt(uv, 2.0)) * 4.0, 0.0, 1.0);
    float turb = fbm(vec2(uv.x * 11.0, uv.y * 5.0 - u_time * 4.2));
    float fire = flame * smoothstep(0.30, 0.9, turb + flame * 0.45) * (1.0 - m0);
    fire = max(fire, rimOut * 0.45);
    float rn = abs(vnoise(uv * vec2(22.0, 11.0) + vec2(u_time * 0.8, -u_time * 3.5)) * 2.0 - 1.0);
    float crack = pow(1.0 - rn, 22.0) * smoothstep(0.15, 0.5, flame) * (1.0 - m0 * 0.85) * (0.2 + u_charge * 1.5);
    vec2 haze = (vec2(vnoise(uv * 24.0 + u_time * 2.0), vnoise(uv * 24.0 - u_time * 2.0)) - 0.5) * 0.02 * fire;
    vec3 bg = cam(uv + haze) * (0.5 - 0.22 * u_charge);
    vec3 body = cam(uv) * (0.95 + 0.25 * u_charge) + u_c1 * rimIn * (0.35 + 0.9 * u_charge);
    vec3 col = mix(bg, body, m0);
    vec3 ac = mix(u_c1, u_c2, smoothstep(0.25, 1.0, fire));
    col += ac * fire * (0.7 + 2.1 * lv);
    col += u_c2 * crack * 3.5;
    // ground glow
    col += u_c1 * 0.12 * lv * smoothstep(0.35, 0.0, uv.y) * smoothstep(0.0, 0.2, soft + 0.1);
    f_color = vec4(col, 1.0);
}
"""


class Surge(Effect):
    key = "surge"
    title = "POWER SURGE"
    subtitle = "Clench your fists to charge · open them to release"
    tagline = "Charge up an energy aura"
    accent = (0.45, 0.8, 1.0)
    needs = ("seg", "hands")
    hints = (("FISTS", "charge"), ("OPEN", "release"), ("SPACE", "instant burst"), ("P", "energy type"))
    post = {"bloom": 1.1, "exposure": 1.0, "vig": 0.5, "ca": 0.8, "grain": 0.035, "thresh": 0.95}
    PALETTES = [((0.25, 0.55, 1.0), (0.85, 0.95, 1.0), "ION"), ((1.0, 0.65, 0.12), (1.0, 0.95, 0.6), "SOLAR"),
                ((1.0, 0.18, 0.15), (1.0, 0.7, 0.4), "CRIMSON"), ((0.6, 0.25, 1.0), (0.95, 0.75, 1.0), "VOID"),
                ((0.2, 1.0, 0.45), (0.85, 1.0, 0.75), "TOXIC")]

    def __init__(self, eng):
        super().__init__(eng)
        self.prog = self.gl.prog(AURA)
        self.charge = 0.0
        self.level = 0.2
        self.charging = False
        self.wave = None
        self.pal = 0
        from studio.gfx import Particles
        self.parts = Particles(4000, self.rng)
        self.edge_pts = np.zeros((0, 2), np.float32)

    def on_key(self, k):
        if k == "p":
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.eng.toast("Energy: " + self.PALETTES[self.pal][2])
        elif k == " ":
            self.charge = 1.0
            self._burst(self.eng.inputs, self.eng.t)
        else:
            return False
        return True

    def _burst(self, inp, t):
        c1, c2, _ = self.PALETTES[self.pal]
        self.wave = [inp.body_center, t, self.charge]
        self.flash = 0.18 + 0.3 * self.charge
        self.flash_col = c2
        self.shake = 8 + 22 * self.charge
        self.parts.emit(inp.body_center, int(250 + 400 * self.charge), speed=(300, 1400), life=(0.4, 1.3),
                        color=[np.array(c1) * 3, np.array(c2) * 3.5], size=(1.5, 3.5))
        self.level = 1.0
        self.charge = 0.0
        self.charging = False

    def update(self, inp, dt, t):
        fists = sum(1 for h in inp.hands if h.gesture == "fist")
        if fists:
            self.charge = min(1.0, self.charge + dt * (0.38 if fists == 1 else 0.7))
            self.charging = True
        else:
            if self.charging and self.charge > 0.3:
                self._burst(inp, t)
            self.charging = False
            self.charge = max(0.0, self.charge - dt * 0.6)
        target = 0.22 + 0.78 * self.charge
        self.level += (target - self.level) * (1 - math.exp(-dt * (6 if target > self.level else 1.5)))
        if self.charging:
            self.shake = max(self.shake, 1.5 + 9 * self.charge ** 2)
        c1, c2, _ = self.PALETTES[self.pal]
        # rising energy motes
        if inp.body_present:
            n = int((8 + 70 * self.level) * dt * 10)
            xs = self.rng.uniform(0, 1280, n)
            self.parts.emit(np.stack([xs, np.full(n, 735.0)], 1), n, speed=(0, 30), life=(0.8, 2.0),
                            color=[np.array(c1) * 1.5, np.array(c2) * 1.7], size=(1.0, 2.4),
                            vel=(0, -220 - 380 * self.level))
        if inp.mask_new:
            m = (inp.mask_np * 255).astype(np.uint8)
            edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            ys, xs = np.nonzero(edge > 100)
            if len(xs):
                pick = self.rng.integers(0, len(xs), min(len(xs), 400))
                self.edge_pts = np.stack([xs[pick] * 1280 / m.shape[1], ys[pick] * 720 / m.shape[0]], 1).astype(
                    np.float32)
        self.parts.update(dt, gravity=(0, -60), drag=0.8, turbulence=120, t=t)

    def render(self, scene, inp, dt, t):
        gl = self.gl
        gl.blend(None)
        c1, c2, _ = self.PALETTES[self.pal]
        wave, wk = (0.0, 0.0, 0.0), 0.0
        if self.wave is not None:
            age = t - self.wave[1]
            if age > 1.1:
                self.wave = None
            else:
                g = to_gl(self.wave[0])
                wave, wk = (g[0], g[1], age * 1.1), (1 - age / 1.1) ** 1.3 * (0.5 + self.wave[2])
        gl.run(self.prog, scene, self.textures(inp), u_charge=self.charge, u_level=self.level, u_c1=c1, u_c2=c2,
               u_wave=wave, u_wavek=wk)
        # electricity crawling over the silhouette while charged
        if len(self.edge_pts) > 10 and self.level > 0.45:
            nb = int(1 + 6 * (self.level - 0.45) / 0.55)
            for _ in range(nb):
                if self.rng.random() > 0.75:
                    continue
                a = self.edge_pts[self.rng.integers(len(self.edge_pts))]
                d = np.linalg.norm(self.edge_pts - a, axis=1)
                cand = np.nonzero((d > 25) & (d < 95))[0]
                if len(cand):
                    b = self.edge_pts[cand[self.rng.integers(len(cand))]]
                    draw_bolt(self.eng.ribbons, lightning(a, b, self.rng, 5, 0.3, 1), np.array(c2) * 2.5,
                              0.6 + self.level * 0.6)
            self.eng.ribbons.flush(scene.fbo)
        self.eng.sparks.draw(scene.fbo, self.parts, streak=0.03)

    def draw_ui(self, ui, t):
        if self.charge > 0.02:
            c1, c2, _ = self.PALETTES[self.pal]
            ui.ring(640, 640, 34, 5, 1.0, (1, 1, 1, 0.15))
            ui.ring(640, 640, 34, 5, self.charge, (*c2, 1.0))
            ui.text(f"{int(self.charge * 100)}%", 640, 640, 16, anchor=(0.5, 0.5), weight="Bold")
        elif not self.eng.inputs.body_present:
            ui.text("STEP INTO THE FRAME", 640, 600, 22, anchor=(0.5, 0.5), weight="SemiBold", spacing=6,
                    alpha=0.55 + 0.45 * math.sin(t * 3))
