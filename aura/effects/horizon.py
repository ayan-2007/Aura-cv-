"""EVENT HORIZON: a black hole between your hands - gravitational lensing of the camera, photon ring, accretion disk."""
from __future__ import annotations

import math

import numpy as np

from ..glcore import CAM
from ..inputs import to_gl
from .base import Effect

BH = CAM + """
uniform vec2 u_c;          // GL uv
uniform float u_rs;        // event horizon radius (in uv-height units)
uniform float u_spin, u_str;
uniform vec3 u_wave;       // x,y center (GL uv), z = radius (height units) ; strength in u_wavek
uniform float u_wavek;
uniform vec3 u_hot;
void main() {
    vec2 uv = v_uv;
    // shockwave after collapse
    if (u_wavek > 0.001) {
        vec2 wp = asp(uv - u_wave.xy);
        float wr = length(wp);
        float k = exp(-pow((wr - u_wave.z) / 0.035, 2.0)) * u_wavek;
        uv -= (wp / max(wr, 1e-4)) / vec2(u_aspect, 1.0) * k * 0.05;
    }
    vec2 p = asp(uv - u_c);
    float r = length(p) + 1e-5;
    float rs = max(u_rs, 1e-5);
    vec3 col;
    if (u_rs > 0.002) {
        float sw = u_spin * rs * rs / (r * r + rs * rs * 0.2) * 1.2;
        vec2 q = rot(sw) * p;
        float bend = rs * rs * 1.55 / r;
        q -= normalize(q) * bend;
        col = cam(u_c + q / vec2(u_aspect, 1.0));
        // gravitational dimming of nearby space + subtle blue shift ring
        col *= mix(1.0, 0.55, exp(-(r - rs) / (rs * 2.5)));
    } else {
        col = cam(uv);
    }
    if (u_rs > 0.002) {
        vec2 dir = p / r;
        float shadow = smoothstep(rs * 1.0, rs * 0.93, r);
        float pr = exp(-pow((r - rs * 1.035) / (rs * 0.03), 2.0));
        float pr2 = exp(-pow((r - rs * 1.1) / (rs * 0.09), 2.0));
        // accretion disk, tilted
        vec2 pd = rot(-0.22) * p;
        pd.y /= 0.23;
        float rd = length(pd);
        float th = atan(pd.y, pd.x);
        float band = smoothstep(rs * 1.25, rs * 1.6, rd) * (1.0 - smoothstep(rs * 2.4, rs * 3.8, rd));
        float sw2 = 0.0, streak = 0.0;
        if (band > 0.001) {
            sw2 = fbm(vec2(th * 2.0 - u_time * 1.8 + rs / rd * 6.0, rd / rs * 2.6));
            streak = fbm3(vec2(th * 9.0 - u_time * 3.0, rd / rs * 9.0));
        }
        float dop = 0.35 + 0.65 * (0.5 + 0.5 * cos(th + 0.3));
        float disk = band * (0.25 + sw2 * 1.4 + streak * 0.4) * dop;
        bool front = pd.y < 0.0;
        // lensed far side of the disk: halo arcing over/under the shadow
        float hr = smoothstep(rs * 1.06, rs * 1.18, r) * (1.0 - smoothstep(rs * 1.45, rs * 2.2, r));
        float hsw = hr > 0.001 ? fbm3(vec2(atan(p.y, p.x) * 2.0 - u_time * 1.3, r / rs * 4.0)) : 0.0;
        float halo = hr * (0.25 + hsw) * (0.35 + 0.65 * smoothstep(0.05, 0.85, abs(dir.y)));
        vec3 hot = u_hot;
        vec3 white = vec3(1.0, 0.94, 0.86);
        col *= 1.0 - shadow;
        col += mix(hot, white, 0.3) * halo * 1.6 * u_str;
        col += white * (pr * 2.6 + pr2 * 0.35) * u_str;
        float dm = front ? 1.0 : (1.0 - shadow);
        col += mix(hot, white, clamp(sw2 * 1.2 - 0.2, 0., 1.)) * disk * 3.0 * dm * u_str;
    }
    f_color = vec4(col, 1.0);
}
"""


class Horizon(Effect):
    key = "horizon"
    title = "EVENT HORIZON"
    subtitle = "Hold up both hands - or pinch - to summon a black hole"
    tagline = "Bend light with a black hole"
    accent = (1.0, 0.62, 0.3)
    needs = ("hands",)
    hints = (("TWO HANDS", "summon & resize"), ("PINCH", "pocket black hole"), ("LET GO", "collapse"),
             ("P", "color"))
    post = {"bloom": 1.25, "exposure": 1.0, "vig": 0.45, "ca": 0.9, "grain": 0.03, "thresh": 0.95}
    PALETTES = [((1.0, 0.55, 0.22), "STELLAR"), ((0.35, 0.6, 1.0), "QUASAR"), ((1.0, 0.3, 0.75), "MAGNETAR")]

    def __init__(self, eng):
        super().__init__(eng)
        self.prog = self.gl.prog(BH)
        self.c = np.array([640.0, 360.0], np.float32)
        self.rs = 0.0
        self.rs_v = 0.0
        self.peak = 0.0
        self.wave = None
        self.pal = 0
        from studio.gfx import Particles
        self.debris = Particles(2500, self.rng)

    def on_key(self, k):
        if k == "p":
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.eng.toast("Black hole: " + self.PALETTES[self.pal][1])
            return True
        return False

    def update(self, inp, dt, t):
        target_rs = 0.0
        tgt_c = None
        hands = inp.hands
        if len(hands) >= 2:
            a, b = hands[0].center, hands[1].center
            dist = float(np.linalg.norm(a - b))
            tgt_c = (a + b) * 0.5
            target_rs = float(np.clip(dist * 0.15, 26, 190))
        elif len(hands) == 1 and hands[0].pinching:
            tgt_c = hands[0].pinch_point
            target_rs = 70.0
        if tgt_c is not None:
            if self.rs < 2:
                self.c = tgt_c.astype(np.float32).copy()
            self.c += (tgt_c - self.c) * (1 - math.exp(-dt * 14))
        self.rs_v += ((target_rs - self.rs) * 60 - self.rs_v * 10) * dt
        self.rs = max(0.0, self.rs + self.rs_v * dt)
        self.peak = max(self.peak * math.exp(-dt * 0.5), self.rs)
        if target_rs == 0 and self.rs < 4 and self.peak > 45:
            self.wave = [self.c.copy(), t]
            self.flash = 0.5
            self.flash_col = self.PALETTES[self.pal][0]
            self.shake = 10
            self.peak = 0.0
            self.debris.emit(self.c, 200, speed=(200, 900), life=(0.3, 1.0), color=[(4, 3, 2), (6, 5, 4)],
                             size=(1.5, 3.0))

        # debris spiralling inward
        if self.rs > 6:
            n = int(self.rs * 0.6 * dt * 10) + 1
            ang = self.rng.uniform(0, math.tau, n)
            rad = self.rs * self.rng.uniform(3.0, 5.5, n)
            pos = self.c + np.stack([np.cos(ang), np.sin(ang) * 0.35], 1) * rad[:, None]
            tang = np.stack([-np.sin(ang), np.cos(ang) * 0.35], 1) * (200 + self.rs * 2)
            hot = np.array(self.PALETTES[self.pal][0], np.float32) * 3.5
            for i in range(n):
                self.debris.emit(pos[i], 1, speed=(0, 5), life=(0.8, 1.8), color=hot, size=(1.0, 2.2), vel=tang[i])
        if len(self.debris):
            d = self.c - self.debris.pos
            r2 = (d ** 2).sum(1, keepdims=True) + 400
            self.debris.vel += d / np.sqrt(r2) * (self.rs * 9000.0 / r2) * dt
            inside = r2[:, 0] < (self.rs * 0.95) ** 2
            self.debris.life[inside] = 0
        self.debris.update(dt, drag=0.05)

    def render(self, scene, inp, dt, t):
        gl = self.gl
        gl.blend(None)
        wave = (0.0, 0.0, 0.0)
        wk = 0.0
        if self.wave is not None:
            age = t - self.wave[1]
            if age > 1.0:
                self.wave = None
            else:
                g = to_gl(self.wave[0])
                wave = (g[0], g[1], age * 0.9)
                wk = (1 - age) ** 1.5
        g = to_gl(self.c)
        gl.run(self.prog, scene, {"u_cam": inp.cam_tex}, u_c=g, u_rs=self.rs / 720.0, u_spin=1.0,
               u_str=min(1.0, self.rs / 30.0), u_wave=wave, u_wavek=wk, u_hot=self.PALETTES[self.pal][0])
        self.eng.sparks.draw(scene.fbo, self.debris, streak=0.025)

    def draw_ui(self, ui, t):
        if self.rs < 3 and not self.eng.inputs.hands:
            a = 0.55 + 0.45 * math.sin(t * 3)
            ui.text("HOLD UP BOTH HANDS", 640, 600, 22, anchor=(0.5, 0.5), weight="SemiBold", spacing=6, alpha=a)
