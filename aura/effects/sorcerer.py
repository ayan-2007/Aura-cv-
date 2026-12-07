"""SORCERER: procedural rune circles on open palms, a summoning circle between both hands, spell trails, fireballs."""
from __future__ import annotations

import math

import numpy as np

from ..glcore import CAM
from ..inputs import to_gl
from ..sprites import draw_bolt, lightning
from .base import Effect

MAXC, MAXO = 4, 8

SORC = CAM + """
uniform vec4 u_circ[4];     // xy (GL uv), radius (uv-height), rotation
uniform vec4 u_cinf[4];     // reveal 0..1, kind, seed, brightness
uniform int u_nc;
uniform vec4 u_orbs[8];     // xy, radius, heat
uniform int u_no;
uniform vec3 u_c1, u_c2;
uniform float u_amb;

float sdSeg(vec2 p, vec2 a, vec2 b) { vec2 pa = p - a, ba = b - a; float h = clamp(dot(pa, ba) / dot(ba, ba), 0., 1.); return length(pa - ba * h); }
float sdTri(vec2 p, float r) {
    const float k = 1.7320508;
    p.x = abs(p.x) - r; p.y = p.y + r / k;
    if (p.x + k * p.y > 0.0) p = vec2(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}
float ln(float d, float w) { return smoothstep(w, w * 0.25, d) + 0.22 * exp(-d / (w * 3.5)); }

const vec2 GA[8] = vec2[](vec2(-.45, -.6), vec2(.45, -.6), vec2(0., -.6), vec2(-.45, 0.), vec2(-.45, -.6), vec2(-.45, .6), vec2(-.45, .6), vec2(-.45, -.6));
const vec2 GB[8] = vec2[](vec2(-.45, .6), vec2(.45, .6), vec2(0., .6), vec2(.45, 0.), vec2(.45, .6), vec2(.45, -.6), vec2(.45, .6), vec2(.45, -.6));
float glyph(vec2 gp, float id, float w) {
    float d = 1e3;
    for (int i = 0; i < 8; i++) {
        if (i == 2 || hash12(vec2(id, float(i) * 7.13)) < 0.42) d = min(d, sdSeg(gp, GA[i], GB[i]));
    }
    return ln(d, w);
}

float sigil(vec2 q, float t, float px, float seed, float kind) {
    float r = length(q);
    if (r > 1.3) return 0.0;
    float a = atan(q.y, q.x);
    float w = px * 1.4;
    float g = 0.0;
    g += ln(abs(r - 1.0), w * 1.7) * 1.3;
    g += ln(abs(r - 0.94), w) * 0.8;
    g += ln(abs(r - 0.73), w) * 0.9;
    g += ln(abs(r - 0.68), w) * 0.55;
    g += ln(abs(r - 0.28), w) * 0.9;
    g += ln(abs(r - 0.22), w) * 0.5;
    // rotating tick ring
    float a1 = a + t * 0.5;
    float nt = 90.0;
    float cell = floor(a1 / TAU * nt);
    float tk = abs(fract(a1 / TAU * nt) - 0.5) * TAU / nt * r;
    float big = step(0.5, fract(cell / 5.0 + 0.1));
    g += ln(tk, w * 0.8) * step(0.945 + 0.02 * (1.0 - big), r) * step(r, 0.997) * 0.8;
    // rune band, counter-rotating
    float a2 = a - t * 0.3;
    float nr = kind > 0.5 ? 36.0 : 22.0;
    float u = fract(a2 / TAU * nr);
    float id = floor(a2 / TAU * nr) + seed * 97.0;
    float v = (r - 0.745) / 0.17;
    if (v > 0.0 && v < 1.0) {
        float cw = TAU * 0.83 / nr;
        vec2 gp = vec2((u - 0.5) * cw / 0.17, v - 0.5) * 2.2;
        g += glyph(gp, id, w * 2.2 / 0.17) * 0.85;
    }
    // inner hexagram (or a heptagram ring of points on the big circle)
    vec2 qi = rot(t * 0.18) * q;
    float d1 = abs(sdTri(qi, 0.68 * 0.866));
    float d2 = abs(sdTri(-qi, 0.68 * 0.866));
    g += ln(min(d1, d2), w) * step(r, 0.7);
    if (kind > 0.5) {
        vec2 qk = rot(-t * 0.12) * q;
        float ak = atan(qk.y, qk.x);
        float sk = TAU / 7.0;
        float ck = (floor(ak / sk) + 0.5) * sk;
        vec2 c = vec2(cos(ck), sin(ck)) * 0.5;
        g += ln(abs(length(qk - c) - 0.11), w) * 0.8;
    }
    // orbiting motes
    for (int i = 0; i < 3; i++) {
        float ang = t * 1.4 + float(i) * TAU / 3.0;
        vec2 m = vec2(cos(ang), sin(ang)) * 1.1;
        g += exp(-dot(q - m, q - m) / (w * w * 8.0)) * 1.5;
    }
    g += exp(-r * r * 40.0) * 1.2;           // core
    g += 0.07 * smoothstep(1.0, 0.2, r);     // faint disc
    return g;
}

void main() {
    vec2 uv = v_uv;
    vec3 base = cam(uv);
    vec3 light = vec3(0.0);
    vec3 add = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        if (i >= u_nc) break;
        vec4 c = u_circ[i], f = u_cinf[i];
        vec2 p = asp(uv - c.xy);
        float R = c.z * (0.55 + 0.45 * f.x);
        float d = length(p);
        light += u_c1 * f.x * f.w * 0.9 * exp(-d / (R * 2.2 + 0.03));
        if (d > R * 1.35) continue;
        vec2 q = p / R;
        float a = atan(q.y, q.x);
        float rev = smoothstep(f.x * 1.15, f.x * 1.15 - 0.08, fract((a + PI * 0.5) / TAU + 1.0));
        float g = sigil(q, c.w, 1.0 / (u_res.y * R), f.z, f.y) * rev;
        float hot = clamp(g - 1.0, 0.0, 1.0);
        add += mix(u_c1, u_c2, 0.35 + 0.4 * hot) * g * 1.35 * f.w + vec3(1.0) * hot * 0.3 * f.w;
    }
    for (int i = 0; i < 8; i++) {
        if (i >= u_no) break;
        vec4 o = u_orbs[i];
        vec2 p = asp(uv - o.xy);
        float r = length(p);
        light += u_c1 * o.w * 0.8 * exp(-r / (o.z * 4.0 + 0.02));
        if (r > o.z * 5.0) continue;
        float ang = atan(p.y, p.x);
        float n = fbm(vec2(ang * 2.0, r / max(o.z, 1e-3) * 1.4 - u_time * 6.0) + float(i) * 3.3);
        float core = exp(-pow(r / (o.z * 0.55), 2.0));
        float corona = exp(-max(0.0, r - o.z * (0.55 + 0.75 * n)) / (o.z * 0.3)) * (0.4 + n);
        add += (u_c1 * corona * 1.5 + mix(u_c2, vec3(1.0), 0.5) * core * 3.5) * o.w;
    }
    vec3 col = base * (u_amb + light * 0.75) + add;
    f_color = vec4(col, 1.0);
}
"""


class Sorcerer(Effect):
    key = "sorcerer"
    title = "SORCERER"
    subtitle = "Open a palm for a rune circle · draw with a finger · pinch & throw fire"
    tagline = "Rune circles, spells & fireballs"
    accent = (1.0, 0.7, 0.3)
    needs = ("hands",)
    hints = (("OPEN PALM", "rune circle"), ("BOTH PALMS", "summon"), ("POINT", "draw spell"),
             ("PINCH > THROW", "fireball"), ("SPACE", "nova"), ("P", "element"))
    post = {"bloom": 1.25, "exposure": 1.0, "vig": 0.5, "ca": 0.6, "grain": 0.035, "thresh": 0.9}
    PALETTES = [((1.0, 0.5, 0.12), (1.0, 0.85, 0.5), "SOLAR GOLD"), ((0.15, 1.0, 0.45), (0.7, 1.0, 0.8), "EMERALD"),
                ((0.6, 0.25, 1.0), (0.9, 0.7, 1.0), "ARCANE"), ((0.25, 0.65, 1.0), (0.8, 0.95, 1.0), "FROST")]

    def __init__(self, eng):
        super().__init__(eng)
        self.prog = self.gl.prog(SORC)
        self.circles: dict = {}        # label -> state
        self.summon = {"e": 0.0, "p": np.array([640.0, 360.0]), "r": 120.0, "rot": 0.0}
        self.nova = None
        self.strokes: list = []        # [pts list, age, label, live]
        self.orbs: list = []
        self.pal = 0
        from studio.gfx import Particles
        self.embers = Particles(3500, self.rng)

    def enter(self):
        self.strokes.clear()
        self.orbs.clear()

    def on_key(self, k):
        if k == "p":
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.eng.toast("Element: " + self.PALETTES[self.pal][2])
        elif k == " ":
            self._nova(np.array(self.eng.inputs.body_center, np.float32))
        elif k == "c":
            self.strokes.clear()
        else:
            return False
        return True

    def _nova(self, c):
        self.nova = {"p": c.copy(), "age": 0.0}
        for i in range(8):
            a = i * math.tau / 8
            self.orbs.append({"p": c.copy(), "v": np.array([math.cos(a), math.sin(a)]) * 950.0, "r": 16.0,
                              "held": None, "life": 2.0})
        self.flash, self.flash_col, self.shake = 0.25, self.PALETTES[self.pal][1], 12

    def _explode(self, p, big=1.0):
        c1, c2, _ = self.PALETTES[self.pal]
        self.embers.emit(p, int(90 * big), speed=(150, 750 * big), life=(0.3, 1.0),
                         color=[np.array(c1) * 5, np.array(c2) * 6], size=(1.5, 3.0))
        self.shake = max(self.shake, 5 * big)

    def update(self, inp, dt, t):
        c1, c2, _ = self.PALETTES[self.pal]
        seen = set()
        opens = []
        for h in inp.hands:
            seen.add(h.label)
            st = self.circles.get(h.label)
            if st is None:
                st = self.circles[h.label] = {"e": 0.0, "p": h.center.copy(), "r": 80.0, "rot": 0.0,
                                              "seed": float(self.rng.random())}
            is_open = h.gesture == "open"
            st["e"] = min(1.0, st["e"] + dt * 2.2) if is_open else max(0.0, st["e"] - dt * 2.8)
            st["p"] += (h.center - st["p"]) * (1 - math.exp(-dt * 20))
            st["r"] += (h.palm_size * 1.45 - st["r"]) * (1 - math.exp(-dt * 8))
            st["rot"] += dt * (1.0 + h.speed(9) / 400.0)
            if is_open:
                opens.append(h)

            # ---- drawing spells with the index finger
            live = [s for s in self.strokes if s[3] and s[2] == h.label]
            if h.gesture == "point":
                tip = h.index_tip.copy()
                if not live:
                    self.strokes.append([[tip], 0.0, h.label, True])
                else:
                    s = live[0]
                    if np.linalg.norm(tip - s[0][-1]) > 4:
                        s[0].append(tip)
                        s[1] = 0.0
                    if len(s[0]) > 260:
                        s[0] = s[0][-260:]
                self.embers.emit(tip, 2, speed=(10, 60), life=(0.4, 0.9), color=np.array(c2) * 4, size=(1.0, 2.0),
                                 vel=(0, -40))
            else:
                for s in live:
                    s[3] = False

            # ---- fireballs: pinch to conjure, release to throw
            held = [o for o in self.orbs if o["held"] == h.label]
            if h.pinching:
                if not held:
                    self.orbs.append({"p": h.pinch_point.copy(), "v": np.zeros(2), "r": 2.0, "held": h.label,
                                      "life": 3.0})
                else:
                    o = held[0]
                    o["p"] = h.pinch_point.copy()
                    o["r"] = min(24.0, o["r"] + dt * 40)
            else:
                for o in held:
                    v = h.vel[9].astype(np.float64)
                    sp = float(np.linalg.norm(v))
                    if sp < 350:
                        d = o["p"] - np.array(inp.body_center)
                        v = d / (np.linalg.norm(d) + 1e-3) * 900.0
                    else:
                        v = v / sp * min(2200.0, sp * 1.6)
                    o["v"], o["held"], o["life"] = v, None, 2.5
        for lbl in list(self.circles):
            if lbl not in seen:
                st = self.circles[lbl]
                st["e"] -= dt * 2.8
                if st["e"] <= 0:
                    del self.circles[lbl]
        for o in self.orbs:
            if o["held"] is not None and o["held"] not in seen:
                o["held"] = None
                o["v"] = np.array([0.0, -700.0])

        # ---- summoning circle between two open palms
        sm = self.summon
        if len(opens) >= 2:
            a, b = opens[0].center, opens[1].center
            dist = float(np.linalg.norm(a - b))
            sm["p"] += ((a + b) / 2 - sm["p"]) * (1 - math.exp(-dt * 12))
            sm["r"] += (max(90.0, dist * 0.42) - sm["r"]) * (1 - math.exp(-dt * 8))
            if sm["e"] < 0.02:
                self.flash, self.flash_col = 0.18, c1
            sm["e"] = min(1.0, sm["e"] + dt * 1.4)
        else:
            sm["e"] = max(0.0, sm["e"] - dt * 1.8)
        sm["rot"] += dt * 0.7
        self._palms = opens

        # ---- orbs fly
        keep = []
        for o in self.orbs:
            if o["held"] is None:
                o["p"] = o["p"] + o["v"] * dt
                o["life"] -= dt
                n = 6
                self.embers.emit(o["p"], n, speed=(20, 120), life=(0.25, 0.7), color=[np.array(c1) * 4,
                                 np.array(c2) * 3], size=(1.2, 3.0), vel=-o["v"] * 0.15)
                x, y = o["p"]
                if x < -20 or x > 1300 or y < -20 or y > 740 or o["life"] <= 0:
                    self._explode(np.clip(o["p"], 0, (1280, 720)), 1.0 if o["life"] > 0 else 0.6)
                    continue
            keep.append(o)
        self.orbs = keep[-MAXO:]

        # ---- strokes fade
        for s in self.strokes:
            if not s[3]:
                s[1] += dt
        self.strokes = [s for s in self.strokes if s[1] < 3.0][-12:]
        if self.nova is not None:
            self.nova["age"] += dt
            if self.nova["age"] > 1.6:
                self.nova = None
        self.embers.update(dt, gravity=(0, -80), drag=1.2, turbulence=90, t=t)

    def render(self, scene, inp, dt, t):
        gl = self.gl
        c1, c2, _ = self.PALETTES[self.pal]
        circ = np.zeros((MAXC, 4), np.float32)
        cinf = np.zeros((MAXC, 4), np.float32)
        n = 0
        items = [(st, 0.0) for st in self.circles.values() if st["e"] > 0.01]
        if self.summon["e"] > 0.01:
            items.append((self.summon | {"seed": 0.37}, 1.0))
        if self.nova is not None:
            a = self.nova["age"]
            e = min(1.0, a * 3.0) * max(0.0, 1.0 - max(0.0, a - 1.0) / 0.6)
            items.append(({"p": self.nova["p"], "r": 200 + a * 140, "rot": a * 3.0, "e": e, "seed": 0.71}, 1.0))
        for st, kind in items[:MAXC]:
            g = to_gl(st["p"])
            circ[n] = (g[0], g[1], st["r"] / 720.0, st["rot"])
            cinf[n] = (min(1.0, st["e"]), kind, st["seed"], 1.0 if kind == 0 else 1.25)
            n += 1
        orbs = np.zeros((MAXO, 4), np.float32)
        no = 0
        for o in self.orbs[:MAXO]:
            g = to_gl(o["p"])
            orbs[no] = (g[0], g[1], o["r"] / 720.0, 1.0)
            no += 1
        gl.blend(None)
        gl.run(self.prog, scene, {"u_cam": inp.cam_tex}, u_circ=circ, u_cinf=cinf, u_nc=n, u_orbs=orbs, u_no=no,
               u_c1=c1, u_c2=c2, u_amb=0.62)

        rib = self.eng.ribbons
        col = np.array(c1, np.float32)
        for pts, age, _, live in self.strokes:
            if len(pts) < 2:
                continue
            a = 1.0 if live else max(0.0, 1.0 - age / 3.0) ** 1.5
            P = np.array(pts, np.float32)
            P = P + self.rng.normal(0, 0.6, P.shape).astype(np.float32)
            rib.add(P, 10.0, col * 0.3 * a)
            rib.add(P, 2.4, (col * 0.5 + 1.2) * a)
        palms = getattr(self, "_palms", [])
        if len(palms) >= 2 and self.summon["e"] > 0.3 and self.rng.random() < 0.7:
            draw_bolt(rib, lightning(palms[0].center, palms[1].center, self.rng, 6, 0.18, 2), np.array(c2) * 2.2,
                      0.9 * self.summon["e"])
        rib.flush(scene.fbo)
        self.eng.sparks.draw(scene.fbo, self.embers, streak=0.02)

    def draw_ui(self, ui, t):
        if not self.eng.inputs.hands:
            ui.text("RAISE AN OPEN PALM", 640, 600, 22, anchor=(0.5, 0.5), weight="SemiBold", spacing=6,
                    alpha=0.55 + 0.45 * math.sin(t * 3))
