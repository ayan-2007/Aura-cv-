"""STORM FINGERS: lightning arcs between your fingertips, chain lightning between hands, charged thunderbolts."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import gfx
from .base import Mode


class Storm(Mode):
    key = "storm"
    title = "STORM FINGERS"
    subtitle = "Spread your fingers · bring two hands together"
    tagline = "Lightning between your fingers"
    needs = ("hands",)
    accent = (255, 185, 80)
    hints = (("SPREAD", "arcs"), ("TWO HANDS", "chain lightning"), ("PINCH + RELEASE", "thunderbolt"), ("P", "color"))
    PALETTES = [((255, 170, 70), (255, 90, 190)), ((80, 80, 255), (40, 200, 255)),
                ((120, 255, 80), (255, 255, 120)), ((255, 90, 220), (255, 160, 120))]
    NAMES = ["ION BLUE", "CRIMSON", "TOXIC", "PLASMA"]

    def __init__(self, app):
        super().__init__(app)
        self.prev = None
        self.parts = gfx.Particles(3000, self.rng)
        self.charge: dict[str, float] = {}
        self.bolts: list = []  # [p0, p1, ttl, color, width]
        self.flash = 0.0
        self.shake = 0.0
        self.pal = 0

    def enter(self):
        self.prev = None

    def on_key(self, k):
        if k == ord("p"):
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.app.toast(f"Color: {self.NAMES[self.pal]}")
            return True
        return False

    def _col(self):
        a, b = self.PALETTES[self.pal]
        return a if self.rng.random() < 0.6 else b

    def render(self, frame, d, dt, t):
        rng = self.rng
        light = np.zeros_like(frame) if self.prev is None else cv2.convertScaleAbs(self.prev, alpha=0.42)
        W, H = self.W, self.H

        for h in d.hands:
            tips = h.tips
            ps = h.palm_size
            for i, p in enumerate(tips):
                if h.up[i] or i == 0:
                    gfx.add_glow(light, p, 16 + 6 * math.sin(t * 20 + i), self.PALETTES[self.pal][0], 0.55)
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)):
                if (h.up[a] or a == 0) and h.up[b]:
                    dd = float(np.linalg.norm(tips[a] - tips[b]))
                    if dd > 0.22 * ps and rng.random() < 0.8:
                        gfx.draw_lightning(light, gfx.lightning(tips[a], tips[b], rng, 5, 0.32, 1), self._col(), 0.75)
                        if rng.random() < 0.3:
                            self.parts.emit(tips[b], 4, speed=(60, 220), life=(0.15, 0.4), color=(255, 240, 200),
                                            size=(1, 2))
            # charging a thunderbolt by pinching
            c = self.charge.get(h.label, 0.0)
            if h.pinching:
                c = min(1.0, c + dt * 0.9)
                p = h.pinch_point
                gfx.add_glow(light, p, 20 + 70 * c, self.PALETTES[self.pal][0], 0.6 + 0.6 * c)
                gfx.add_glow(light, p, 8 + 22 * c, (255, 255, 255), 1.0)
                for _ in range(int(2 + 7 * c)):
                    a = rng.uniform(0, math.tau)
                    q = p + np.array([math.cos(a), math.sin(a)], np.float32) * rng.uniform(25, 40 + 120 * c)
                    gfx.draw_lightning(light, gfx.lightning(p, q, rng, 4, 0.4, 0), self._col(), 0.5 + 0.4 * c)
                self.shake = max(self.shake, 4 * c)
            elif h.pinch_up and c > 0.15:
                p = h.pinch_point
                direction = p - h.lm[0]
                end = gfx.ray_to_edge(p, direction, W, H)
                self.bolts.append([p.copy(), end, 0.32, self._col(), 1.2 + 1.8 * c])
                self.flash = max(self.flash, 0.35 + 0.5 * c)
                self.shake = max(self.shake, 10 + 14 * c)
                self.parts.emit(end, int(80 + 160 * c), speed=(150, 700), life=(0.2, 0.8),
                                color=[(255, 255, 255), self.PALETTES[self.pal][0]], size=(1.5, 3.5))
                self.parts.emit(p, 60, speed=(80, 300), life=(0.2, 0.5), color=(255, 255, 255), size=(1, 2.5))
                c = 0.0
            else:
                c = max(0.0, c - dt * 1.5)
            self.charge[h.label] = c

        # chain lightning between two hands
        if len(d.hands) == 2:
            h1, h2 = d.hands
            for i in range(5):
                if (h1.up[i] or i == 0) and (h2.up[i] or i == 0):
                    p, q = h1.tips[i], h2.tips[i]
                    dd = float(np.linalg.norm(p - q))
                    if dd < W * 0.85 and rng.random() < 0.85:
                        close = 1 - dd / (W * 0.85)
                        gfx.draw_lightning(light, gfx.lightning(p, q, rng, 6, 0.2, 2), self._col(), 0.6 + 1.2 * close)
                        if rng.random() < 0.4:
                            self.parts.emit([p, q], 6, speed=(80, 260), life=(0.15, 0.45),
                                            color=(255, 240, 210), size=(1, 2.2))
                        self.flash = max(self.flash, 0.06 * close)

        for b in list(self.bolts):
            b[2] -= dt
            if b[2] <= 0:
                self.bolts.remove(b)
                continue
            gfx.draw_lightning(light, gfx.lightning(b[0], b[1], rng, 7, 0.16, 4), b[3], b[4] * (0.5 + b[2] * 2))

        self.parts.update(dt, gravity=(0, 380), drag=1.2)
        self.parts.render(light, streak=0.02)
        self.prev = light.copy()

        base = gfx.tint(frame, (255, 150, 60), 0.35, 0.55)
        out = gfx.glow_add(base, light, 1.5, 1.1)
        if self.flash > 0.01:
            k = self.flash
            out = cv2.add(out, (120.0 * k, 90.0 * k, 70.0 * k, 0.0))
            self.flash *= math.exp(-dt * 9)
        if self.shake > 0.5:
            out = gfx.shake(out, self.shake, rng)
            self.shake *= math.exp(-dt * 10)
        return out
