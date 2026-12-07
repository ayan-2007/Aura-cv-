"""STORMCALLER: your room becomes a living storm. Lightning strikes your fingertip, arcs between palms, rain splashes off you."""
from __future__ import annotations

import math

import numpy as np

from ..glcore import CAM, MASK
from ..inputs import to_gl
from ..sprites import draw_bolt, lightning
from .base import Effect

STORM = CAM + MASK + """
uniform float u_flash, u_amb_flash, u_rain, u_wind;
uniform vec2 u_fpos;
uniform vec3 u_lc;
uniform vec4 u_orb;     // xy, radius, k
float rainLayer(vec2 uv, float scale, float speed, float seed) {
    vec2 p = asp(uv);
    p.x += p.y * u_wind;
    vec2 g = vec2(p.x * scale, p.y * scale * 0.06 + u_time * speed);
    vec2 c = floor(g);
    vec2 f = fract(g);
    float h = hash12(c + seed);
    float x = 0.5 + (h - 0.5) * 0.7;
    float on = step(0.72, hash12(c * 1.7 + seed + 3.0));
    float streak = smoothstep(0.06, 0.0, abs(f.x - x)) * smoothstep(0.0, 0.25, f.y) * smoothstep(0.95, 0.45, f.y);
    return streak * on;
}
void main() {
    vec2 uv = v_uv;
    float m = maskAt(uv, 0.5);
    // ---- storm sky
    vec2 p = asp(uv) * vec2(1.3, 2.2);
    float t = u_time;
    vec2 q = vec2(fbm(p + vec2(t * 0.05, 0.0)), fbm(p + vec2(3.1, 1.7) - vec2(0.0, t * 0.04)));
    float n = fbm(p + q * 1.9 + vec2(t * 0.09, 0.0));
    float n2 = fbm3(p * 2.3 + q * 2.4 - vec2(t * 0.13, 0.0));
    vec3 sky = mix(vec3(0.010, 0.012, 0.022), vec3(0.075, 0.085, 0.115), smoothstep(0.25, 0.85, n));
    sky *= 0.55 + 0.6 * uv.y;
    sky += vec3(0.05, 0.06, 0.08) * pow(n2, 3.0);
    vec2 fd = asp(uv - u_fpos);
    float lit = exp(-length(fd) * 2.6) * u_flash;
    sky += u_lc * (pow(n, 2.0) * 4.5 * lit + lit * 0.25) + vec3(0.7, 0.75, 0.9) * pow(n, 3.0) * u_amb_flash * 2.5;
    float fog = fbm3(vec2(asp(uv).x * 2.0 + t * 0.12, uv.y * 3.0)) * smoothstep(0.32, 0.0, uv.y);
    sky += vec3(0.09, 0.1, 0.13) * fog * (1.0 + 2.0 * (u_flash + u_amb_flash));
    // ---- you: cold, wet grade lit by the lightning
    vec3 c = cam(uv);
    c = mix(vec3(luma(c)), c, 0.7) * vec3(0.82, 0.92, 1.12) * 0.85;
    float soft = maskAt(uv, 3.0);
    float rim = clamp((soft - m) * 4.0 + (maskAt(uv, 1.5) - soft) * -3.0, 0.0, 1.0);
    float rimlit = smoothstep(0.0, 0.6, soft) * (1.0 - m * 0.6);
    float fl = u_flash + u_amb_flash * 0.6;
    c *= 1.0 + fl * 1.1;
    c += u_lc * rimlit * fl * 1.6 + vec3(0.6, 0.7, 0.9) * rim * 0.15;
    vec3 col = mix(sky, c, m);
    // ---- rain in front and behind
    float r = rainLayer(uv, 90.0, 2.6, 1.0) * 0.9 + rainLayer(uv, 55.0, 1.9, 7.0) * 0.7 + rainLayer(uv, 30.0, 1.4, 13.0) * 0.5;
    col += vec3(0.55, 0.62, 0.75) * r * u_rain * (0.22 + 0.8 * fl);
    // ---- plasma orb
    if (u_orb.w > 0.0) {
        vec2 op = asp(uv - u_orb.xy);
        float orr = length(op);
        float ang = atan(op.y, op.x);
        float sw = fbm(vec2(ang * 3.0 + t * 4.0, orr / u_orb.z * 3.0 - t * 5.0));
        float shell = exp(-pow((orr - u_orb.z) / (u_orb.z * 0.12), 2.0));
        float core = exp(-pow(orr / (u_orb.z * 0.35), 2.0));
        float inside = smoothstep(u_orb.z, u_orb.z * 0.8, orr);
        col = mix(col, col * 0.7 + u_lc * 0.15, inside * u_orb.w);
        col += (u_lc * (shell * 2.0 + inside * sw * 0.8) + vec3(1.0) * core * 5.0) * u_orb.w;
        col += u_lc * u_orb.w * 0.25 * exp(-orr / (u_orb.z * 3.0));
    }
    f_color = vec4(col, 1.0);
}
"""


class Stormcaller(Effect):
    key = "storm"
    title = "STORMCALLER"
    subtitle = "Point to call lightning · open both hands to arc · pinch a plasma orb"
    tagline = "Command lightning & rain"
    accent = (0.5, 0.75, 1.0)
    needs = ("seg", "hands")
    hints = (("POINT", "lightning strike"), ("BOTH PALMS", "arc"), ("PINCH", "plasma orb"), ("SPACE", "smite"),
             ("W", "weather"), ("P", "color"))
    post = {"bloom": 1.25, "exposure": 1.05, "vig": 0.55, "ca": 0.7, "grain": 0.045, "thresh": 0.9}
    PALETTES = [((0.45, 0.65, 1.0), "ELECTRIC"), ((0.75, 0.4, 1.0), "VIOLET"), ((1.0, 0.3, 0.25), "CRIMSON"),
                ((0.4, 1.0, 0.55), "TOXIC")]
    RAIN = [(1.0, "DOWNPOUR"), (0.45, "DRIZZLE"), (0.0, "DRY STORM")]

    def __init__(self, eng):
        super().__init__(eng)
        self.prog = self.gl.prog(STORM)
        self.bolts: list = []
        self.light = 0.0
        self.amb = 0.0
        self.fpos = (0.5, 1.0)
        self.next_amb = 2.0
        self.next_strike = {}
        self.orb = None
        self.pal = 0
        self.rain_i = 0
        self.tops = None
        from studio.gfx import Particles
        self.splash = Particles(3000, self.rng)
        self.sparks = Particles(2000, self.rng)

    def on_key(self, k):
        if k == "p":
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.eng.toast("Lightning: " + self.PALETTES[self.pal][1])
        elif k == "w":
            self.rain_i = (self.rain_i + 1) % len(self.RAIN)
            self.eng.toast("Weather: " + self.RAIN[self.rain_i][1])
        elif k == " ":
            self._smite()
        else:
            return False
        return True

    @property
    def lc(self):
        return np.array(self.PALETTES[self.pal][0], np.float32)

    def _strike(self, top, end, width=1.0, life=0.32, light=0.9, branches=3):
        paths = lightning(top, end, self.rng, 7, 0.24, branches)
        self.bolts.append({"paths": paths, "age": 0.0, "life": life, "w": width})
        self.light = max(self.light, light)
        self.fpos = to_gl(top)
        self.sparks.emit(end, int(40 * width), speed=(100, 600), life=(0.2, 0.7), color=[self.lc * 5, (5, 5, 5)],
                         size=(1.2, 2.6))

    def _smite(self):
        inp = self.eng.inputs
        x, y = inp.body_center
        target = (x, y - 160)
        if self.tops is not None:
            xs, ys = self.tops
            if len(xs):
                i = int(np.argmin(ys))
                target = (float(xs[i]), float(ys[i]))
        self._strike((target[0] + self.rng.uniform(-120, 120), -30), target, width=2.2, life=0.5, light=1.0,
                     branches=5)
        self.flash, self.flash_col, self.shake = 0.28, tuple(self.lc), 22

    def update(self, inp, dt, t):
        lc = self.lc
        # ---- ambient sheet lightning
        self.next_amb -= dt
        if self.next_amb <= 0:
            self.amb = self.rng.uniform(0.4, 1.0)
            self.next_amb = self.rng.uniform(2.5, 7.0)
        self.amb *= math.exp(-dt * (6 if self.rng.random() > 0.2 else 1))
        self.light *= math.exp(-dt * 9)

        opens = []
        orb_hand = None
        for h in inp.hands:
            if h.gesture == "point":
                nt = self.next_strike.get(h.label, 0.0)
                if t >= nt:
                    tip = h.index_tip
                    self._strike((tip[0] + self.rng.uniform(-260, 260), -30), tip, 1.0 + self.rng.random() * 0.6)
                    self.next_strike[h.label] = t + self.rng.uniform(0.18, 0.55)
                    self.shake = max(self.shake, 4)
            elif h.gesture == "open":
                opens.append(h)
            if h.pinching and orb_hand is None:
                orb_hand = h
        if orb_hand is not None:
            if self.orb is None:
                self.orb = {"p": orb_hand.pinch_point.copy(), "k": 0.0}
            self.orb["p"] += (orb_hand.pinch_point - self.orb["p"]) * (1 - math.exp(-dt * 25))
            self.orb["k"] = min(1.0, self.orb["k"] + dt * 3)
        elif self.orb is not None:
            self.orb["k"] -= dt * 3
            if self.orb["k"] <= 0:
                self.orb = None
        self._opens = opens

        # ---- rain splashing off your silhouette and the ground
        if inp.mask_new:
            m = inp.mask_np > 0.5
            has = m.any(0)
            cols = np.nonzero(has)[0]
            if len(cols):
                top = m[:, cols].argmax(0)
                self.tops = (cols * 1280.0 / m.shape[1], top * 720.0 / m.shape[0])
            else:
                self.tops = None
        rain = self.RAIN[self.rain_i][0]
        if rain > 0:
            if self.tops is not None and len(self.tops[0]):
                n = int(60 * rain * dt * 10)
                idx = self.rng.integers(0, len(self.tops[0]), n)
                pos = np.stack([self.tops[0][idx], self.tops[1][idx] + 2], 1)
                self.splash.emit(pos, n, speed=(40, 160), angle=-math.pi / 2, spread=2.2, life=(0.15, 0.4),
                                 color=(0.55, 0.62, 0.8), size=(0.8, 1.5))
            n = int(40 * rain * dt * 10)
            pos = np.stack([self.rng.uniform(0, 1280, n), np.full(n, 716.0)], 1)
            self.splash.emit(pos, n, speed=(40, 140), angle=-math.pi / 2, spread=2.0, life=(0.12, 0.3),
                             color=(0.45, 0.5, 0.65), size=(0.8, 1.4))
        self.splash.update(dt, gravity=(0, 900))
        self.sparks.update(dt, gravity=(0, 500), drag=1.5)
        for b in self.bolts:
            b["age"] += dt
        self.bolts = [b for b in self.bolts if b["age"] < b["life"]]

    def render(self, scene, inp, dt, t):
        gl = self.gl
        lc = self.lc
        orb = (0.0, 0.0, 0.05, 0.0)
        if self.orb is not None:
            g = to_gl(self.orb["p"])
            orb = (g[0], g[1], 62.0 / 720.0, max(0.0, self.orb["k"]))
        light = self.light + (0.25 if len(getattr(self, "_opens", [])) >= 2 else 0.0)
        gl.blend(None)
        gl.run(self.prog, scene, self.textures(inp), u_flash=light, u_amb_flash=self.amb,
               u_rain=self.RAIN[self.rain_i][0], u_wind=0.18, u_fpos=self.fpos, u_lc=tuple(lc), u_orb=orb)

        rib = self.eng.ribbons
        for b in self.bolts:
            a = b["age"] / b["life"]
            fl = 1.0 if a < 0.15 else (0.25 + 0.75 * self.rng.random()) * (1 - a)
            draw_bolt(rib, b["paths"], lc * 2.4 * fl, b["w"] * (0.6 + 0.4 * fl))
        opens = getattr(self, "_opens", [])
        if len(opens) >= 2:
            a, b = opens[0].center, opens[1].center
            for _ in range(2):
                draw_bolt(rib, lightning(a, b, self.rng, 6, 0.28, 2), lc * 2.2, 0.9)
            self.sparks.emit([a, b], 6, speed=(60, 300), life=(0.1, 0.4), color=lc * 4, size=(1.0, 2.0))
        if self.orb is not None and self.orb["k"] > 0.2:
            c = self.orb["p"]
            for _ in range(4):
                ang = self.rng.uniform(0, math.tau)
                rr = self.rng.uniform(70, 150)
                end = c + np.array([math.cos(ang), math.sin(ang)]) * rr
                draw_bolt(rib, lightning(c, end, self.rng, 5, 0.35, 1), lc * 1.8 * self.orb["k"], 0.55)
        rib.flush(scene.fbo)
        self.eng.sparks.draw(scene.fbo, self.splash, streak=0.012)
        self.eng.sparks.draw(scene.fbo, self.sparks, streak=0.02)

    def draw_ui(self, ui, t):
        if not self.eng.inputs.hands:
            ui.text("POINT AT THE SKY", 640, 600, 22, anchor=(0.5, 0.5), weight="SemiBold", spacing=6,
                    alpha=0.55 + 0.45 * math.sin(t * 3))
