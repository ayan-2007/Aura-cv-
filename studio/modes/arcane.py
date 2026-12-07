"""ARCANE HANDS: rotating spell circles projected onto your palms, pinch-casting and a two-hand energy orb."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import gfx
from .base import Mode

S = 512  # spell-circle texture size


def _glyph(rng):
    lat = [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    strokes = []
    for _ in range(int(rng.integers(2, 5))):
        a, b = rng.choice(9, 2, replace=False)
        strokes.append((lat[a], lat[b]))
    dot = lat[int(rng.integers(0, 9))] if rng.random() < 0.45 else None
    return strokes, dot


def _draw_glyph(img, g, cx, cy, size, ang, th=2):
    strokes, dot = g
    ca, sa = math.cos(ang), math.sin(ang)

    def tr(p):
        x, y = p[0] * size, p[1] * size
        return int(cx + x * ca - y * sa), int(cy + x * sa + y * ca)

    for a, b in strokes:
        cv2.line(img, tr(a), tr(b), 255, th, cv2.LINE_AA)
    if dot is not None:
        cv2.circle(img, tr(dot), max(2, int(size * 0.28)), 255, th, cv2.LINE_AA)


def _build_layers(seed=7):
    rng = np.random.default_rng(seed)
    c, R = S // 2, S / 2
    layers = []

    def circ(img, r, th):
        cv2.circle(img, (c, c), int(r * R), 255, th, cv2.LINE_AA)

    # outer runic ring
    a = np.zeros((S, S), np.uint8)
    circ(a, 0.975, 4); circ(a, 0.945, 2); circ(a, 0.80, 3); circ(a, 0.775, 1)
    for k in range(144):
        ang = k / 144 * math.tau
        r1 = 0.945 if k % 6 else 0.905
        p0 = (int(c + 0.945 * R * math.cos(ang)), int(c + 0.945 * R * math.sin(ang)))
        p1 = (int(c + r1 * R * math.cos(ang)), int(c + r1 * R * math.sin(ang)))
        if k % 6 == 0:
            cv2.line(a, p0, p1, 255, 2, cv2.LINE_AA)
    n = 26
    for k in range(n):
        ang = k / n * math.tau
        _draw_glyph(a, _glyph(rng), c + 0.862 * R * math.cos(ang), c + 0.862 * R * math.sin(ang),
                    0.032 * R, ang + math.pi / 2, 2)
    layers.append((a, 0.35))

    # hexagram + satellites
    b = np.zeros((S, S), np.uint8)
    circ(b, 0.70, 3)
    for off in (0, math.pi):
        pts = [(int(c + 0.70 * R * math.cos(off + i * math.tau / 3 - math.pi / 2)),
                int(c + 0.70 * R * math.sin(off + i * math.tau / 3 - math.pi / 2))) for i in range(3)]
        cv2.polylines(b, [np.array(pts, np.int32)], True, 255, 3, cv2.LINE_AA)
    for i in range(6):
        ang = i * math.tau / 6 - math.pi / 2
        p = (int(c + 0.70 * R * math.cos(ang)), int(c + 0.70 * R * math.sin(ang)))
        cv2.circle(b, p, int(0.055 * R), 255, 2, cv2.LINE_AA)
        cv2.circle(b, p, int(0.02 * R), 255, -1, cv2.LINE_AA)
    layers.append((b, -0.55))

    # inner mechanism
    i_ = np.zeros((S, S), np.uint8)
    circ(i_, 0.42, 4); circ(i_, 0.355, 2); circ(i_, 0.12, 2); circ(i_, 0.05, -1)
    for k in range(36):
        ang = k / 36 * math.tau
        r0 = 0.355
        r1 = 0.42
        cv2.line(i_, (int(c + r0 * R * math.cos(ang)), int(c + r0 * R * math.sin(ang))),
                 (int(c + r1 * R * math.cos(ang)), int(c + r1 * R * math.sin(ang))), 255, 1 if k % 3 else 2, cv2.LINE_AA)
    sq = [(int(c + 0.355 * R * math.cos(ang)), int(c + 0.355 * R * math.sin(ang)))
          for ang in (math.pi / 4 + j * math.pi / 2 for j in range(4))]
    cv2.polylines(i_, [np.array(sq, np.int32)], True, 255, 2, cv2.LINE_AA)
    sq2 = [(int(c + 0.355 * R * math.cos(ang)), int(c + 0.355 * R * math.sin(ang)))
           for ang in (j * math.pi / 2 for j in range(4))]
    cv2.polylines(i_, [np.array(sq2, np.int32)], True, 255, 1, cv2.LINE_AA)
    for k in range(10):
        ang = k / 10 * math.tau
        _draw_glyph(i_, _glyph(rng), c + 0.235 * R * math.cos(ang), c + 0.235 * R * math.sin(ang),
                    0.022 * R, ang + math.pi / 2, 2)
    layers.append((i_, 1.1))

    # broken outer arcs (fast)
    o = np.zeros((S, S), np.uint8)
    for k in range(3):
        st = k * 120
        cv2.ellipse(o, (c, c), (int(0.995 * R) - 2, int(0.995 * R) - 2), 0, st, st + 70, 255, 2, cv2.LINE_AA)
        cv2.ellipse(o, (c, c), (int(0.62 * R), int(0.62 * R)), 0, st + 40, st + 95, 255, 2, cv2.LINE_AA)
    layers.append((o, -1.6))
    return layers


class Arcane(Mode):
    key = "arcane"
    title = "ARCANE HANDS"
    subtitle = "Open a palm to summon a spell circle"
    tagline = "Spell circles on your palms"
    needs = ("hands",)
    accent = (40, 165, 255)
    hints = (("OPEN PALM", "summon"), ("PINCH", "cast"), ("TWO HANDS", "energy orb"), ("P", "palette"))
    PALETTES = [  # (base, highlight) BGR
        ((30, 140, 255), (150, 230, 255)),
        ((255, 170, 40), (255, 240, 200)),
        ((90, 255, 120), (210, 255, 220)),
        ((255, 80, 210), (255, 210, 255)),
    ]
    NAMES = ["EMBER", "FROST", "VERDANT", "ARCANA"]

    def __init__(self, app):
        super().__init__(app)
        self.layers = _build_layers()
        self.parts = gfx.Particles(4000, self.rng)
        self.state: dict[str, dict] = {}
        self.waves: list = []
        self.pal = 0
        self.orb = 0.0
        self.orb_v = 0.0
        self.orb_pos = np.array([self.W / 2, self.H / 2], np.float32)
        self.orb_r = 60.0
        self._luts = {}

    def on_key(self, k):
        if k == ord("p"):
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.app.toast(f"Palette: {self.NAMES[self.pal]}")
            return True
        return False

    def _lut(self):
        if self.pal not in self._luts:
            base, hi = self.PALETTES[self.pal]
            ramp = gfx.ramp_lut([(0, (0, 0, 0)), (0.4, gfx.scale_col(base, 0.35)), (0.85, gfx.scale_col(base, 0.85)),
                                 (1.0, gfx.mix_col(base, hi, 0.5))])
            self._luts[self.pal] = np.clip(ramp, 0, 255).astype(np.uint8).reshape(1, 256, 3)
        return self._luts[self.pal]

    def _texture(self, t):
        acc = np.zeros((S, S), np.uint8)
        for tex, w in self.layers:
            M = cv2.getRotationMatrix2D((S / 2, S / 2), math.degrees(t * w), 1.0)
            cv2.max(acc, cv2.warpAffine(tex, M, (S, S), flags=cv2.INTER_LINEAR), dst=acc)
        return cv2.LUT(cv2.merge([acc, acc, acc]), self._lut())

    @staticmethod
    def _place(light, tex3, C, U, V, R, gain=1.0):
        if R < 3 or abs(U[0] * V[1] - U[1] * V[0]) < 0.04:
            return
        k = R / (S / 2)
        A = np.array([[k * U[0], k * V[0]], [k * U[1], k * V[1]]], np.float32)
        b = np.asarray(C, np.float32) - A @ np.array([S / 2, S / 2], np.float32)
        corners = A @ np.array([[0, S, 0, S], [0, 0, S, S]], np.float32) + b[:, None]
        H, W = light.shape[:2]
        x0, y0 = np.floor(corners.min(1)).astype(int)
        x1, y1 = np.ceil(corners.max(1)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        M = np.hstack([A, (b - np.array([x0, y0], np.float32))[:, None]])
        warped = cv2.warpAffine(tex3, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        if gain != 1.0:
            warped = cv2.convertScaleAbs(warped, alpha=gain)
        roi = light[y0:y1, x0:x1]
        cv2.add(roi, warped, dst=roi)

    @staticmethod
    def _frame_of(hand):
        lm = hand.lm
        across = lm[5] - lm[17]
        up = lm[9] - lm[0]
        la, lu = float(np.linalg.norm(across)), float(np.linalg.norm(up))
        L = max(lu, la * 1.25, 1.0)
        U = across / (0.8 * L)
        V = -up / L
        for vec in (U, V):
            n = float(np.linalg.norm(vec))
            if n < 0.3:
                vec *= 0.3 / max(n, 1e-3)
        C = hand.center + up * 0.12
        return C, U, V, L

    def render(self, frame, d, dt, t):
        base_c, hi_c = self.PALETTES[self.pal]
        light = np.zeros_like(frame)
        tex = self._texture(t)
        seen = set()

        for h in d.hands:
            seen.add(h.label)
            st = self.state.setdefault(h.label, {"s": 0.0, "v": 0.0})
            C, U, V, L = self._frame_of(h)
            st.update(C=C, U=U, V=V, L=L)
            st["target"] = 1.0 if h.gesture == "open" else (0.35 if sum(h.up[1:]) >= 3 else 0.0)
            if h.pinch_down:
                p = h.pinch_point
                self.waves.append([p.copy(), t, base_c, hi_c])
                self.parts.emit(p, 160, speed=(160, 560), life=(0.35, 1.0), color=[base_c, hi_c, (255, 255, 255)],
                                size=(1.5, 3.5))
        for label, st in list(self.state.items()):
            if label not in seen:
                st["target"] = 0.0
            # damped spring for a satisfying "pop"
            st["v"] += ((st["target"] - st["s"]) * 140 - st["v"] * 13) * dt
            st["s"] = max(0.0, st["s"] + st["v"] * dt)
            s = st["s"]
            if "C" not in st or s < 0.02:
                if label not in seen and s < 0.02:
                    del self.state[label]
                continue
            C, U, V, L = st["C"], st["U"], st["V"], st["L"]
            R = L * 1.65 * s
            pulse = 0.85 + 0.15 * math.sin(t * 6.0)
            self._place(light, tex, C, U, V, R, gain=min(1.0, s) * pulse)
            gfx.add_glow(light, C, R * 0.45, base_c, 0.18 * min(1.0, s))
            # embers flung tangentially off the rim
            n = int(70 * dt * min(1.0, s) * 3)
            if n:
                ang = self.rng.uniform(0, math.tau, n)
                ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
                pts = C + R * 0.97 * (ca * U + sa * V)
                tang = (-sa * U + ca * V)
                tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6
                for i in range(n):
                    self.parts.emit(pts[i], 1, speed=(10, 40), life=(0.4, 1.0), color=[base_c, hi_c],
                                    size=(1.0, 2.6), vel=tang[i] * self.rng.uniform(60, 160))

        # ---------------- two-hand energy orb
        target = 0.0
        if len(d.hands) == 2:
            c1, c2 = d.hands[0].center, d.hands[1].center
            dist = float(np.linalg.norm(c1 - c2))
            if dist < self.W * 0.75:
                target = 1.0
                self.orb_pos = self.orb_pos * 0.5 + (c1 + c2) * 0.25
                self.orb_r = self.orb_r * 0.7 + max(30.0, min(230.0, dist * 0.27)) * 0.3
        self.orb_v += ((target - self.orb) * 90 - self.orb_v * 11) * dt
        self.orb = max(0.0, self.orb + self.orb_v * dt)
        if self.orb > 0.03:
            o, r = self.orb_pos, self.orb_r * min(self.orb, 1.3)
            k = min(1.0, self.orb)
            gfx.add_glow(light, o, r * 1.9, base_c, 0.3 * k)
            gfx.add_glow(light, o, r * 0.85, hi_c, 0.55 * k)
            gfx.add_glow(light, o, r * 0.32, (255, 255, 255), 0.9 * k)
            for _ in range(5):
                a1, a2 = self.rng.uniform(0, math.tau, 2)
                p0 = o + np.array([math.cos(a1), math.sin(a1)]) * r * 0.15
                p1 = o + np.array([math.cos(a2), math.sin(a2)]) * r * self.rng.uniform(0.6, 0.95)
                gfx.draw_lightning(light, gfx.lightning(p0, p1, self.rng, 4, 0.35, 0), hi_c, 0.55)
            if target and len(d.hands) == 2:
                for h in d.hands:
                    if self.rng.random() < 0.6:
                        gfx.draw_lightning(light, gfx.lightning(o, h.center, self.rng, 5, 0.25, 1), base_c, 0.7)
            ang = self.rng.uniform(0, math.tau, 6)
            for a in ang:
                p = o + np.array([math.cos(a), math.sin(a)], np.float32) * r
                tv = np.array([-math.sin(a), math.cos(a)], np.float32) * 220
                self.parts.emit(p, 1, speed=(5, 20), life=(0.3, 0.7), color=hi_c, size=(1.5, 2.5), vel=tv)

        # ---------------- casting shockwaves
        inner = self.layers[2][0]
        for w in list(self.waves):
            age = t - w[1]
            if age > 0.75:
                self.waves.remove(w)
                continue
            k = 1 - age / 0.75
            rad = 25 + age * 520
            cv2.circle(light, (int(w[0][0]), int(w[0][1])), int(rad), gfx.scale_col(w[2], k),
                       max(1, int(9 * k)), cv2.LINE_AA)
            M = cv2.getRotationMatrix2D((S / 2, S / 2), math.degrees(age * 4), 1.0)
            spin = cv2.warpAffine(inner, M, (S, S))
            tex3 = cv2.LUT(cv2.merge([spin, spin, spin]), self._lut())
            self._place(light, tex3, w[0], np.array([1, 0], np.float32), np.array([0, 1], np.float32),
                        40 + age * 260, gain=k)

        self.parts.update(dt, gravity=(0, -50), drag=1.6, turbulence=60, t=t)
        self.parts.render(light, gain=3.5)
        base = cv2.convertScaleAbs(frame, alpha=0.7)
        return gfx.glow_add(base, light, 0.75)
