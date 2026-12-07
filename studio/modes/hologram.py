"""HOLOGRAM: you, beamed as a flickering sci-fi projection over a neon grid world."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import gfx
from .base import Mode


class Hologram(Mode):
    key = "holo"
    title = "HOLOGRAM"
    subtitle = "Beam yourself into a sci-fi projection"
    tagline = "Sci-fi projection of you"
    needs = ("seg",)
    accent = (255, 220, 60)
    hints = (("MOVE", "you are a hologram"), ("G", "glitch burst"), ("P", "color"), ("B", "backdrop"))
    PALETTES = [((255, 215, 60), "AZURE"), ((60, 190, 255), "AMBER"), ((130, 255, 110), "MATRIX"),
                ((230, 110, 255), "ROSE")]

    def __init__(self, app):
        super().__init__(app)
        self.pal = 0
        self.show_room = True
        self.glitch = 0.0
        self.next_glitch = 2.0
        self.z_phase = 0.0
        self.parts = gfx.Particles(1500, self.rng)
        W, H = self.W, self.H
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        top = np.array([40, 16, 8], np.float32)
        bot = np.array([10, 4, 2], np.float32)
        room = np.broadcast_to(top * (1 - yy) + bot * yy, (H, W, 3))
        self.room = (room * gfx.vignette_mask(W, H, 0.6)[..., None]).astype(np.uint8)
        self.rows = np.arange(H, dtype=np.float32)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.signal = 97.0

    def on_key(self, k):
        if k == ord("g"):
            self.glitch = 0.6
        elif k == ord("p"):
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.app.toast("Hologram: " + self.PALETTES[self.pal][1])
        elif k == ord("b"):
            self.show_room = not self.show_room
            self.app.toast("Backdrop: " + ("GRID WORLD" if self.show_room else "CAMERA"))
        else:
            return False
        return True

    def _grid(self, light, col, dt):
        W, H = self.W, self.H
        hz = int(H * 0.6)
        vp = (W // 2, hz)
        dim = gfx.scale_col(col, 0.35)
        for i in range(-14, 15):
            xb = W // 2 + i * W // 9
            p0 = (int(vp[0] + (xb - vp[0]) * 0.04), int(hz + (H - hz) * 0.04))
            cv2.line(light, p0, (xb, H), dim, 1, cv2.LINE_AA)
        self.z_phase = (self.z_phase + dt * 0.9) % 1.0
        for k in range(14):
            z = 14 - k - self.z_phase + 0.6
            y = int(hz + (H - hz) * 0.9 / z)
            fade = min(1.0, 2.2 / z)
            cv2.line(light, (0, y), (W, y), gfx.scale_col(col, 0.5 * fade), 1, cv2.LINE_AA)
        cv2.line(light, (0, hz), (W, hz), gfx.scale_col(col, 0.8), 2, cv2.LINE_AA)

    def render(self, frame, d, dt, t):
        W, H = self.W, self.H
        col = self.PALETTES[self.pal][0]
        mask = d.mask if d.mask is not None else np.zeros((H, W), np.float32)
        light = np.zeros_like(frame)

        if self.show_room:
            base = self.room.copy()
            self._grid(light, col, dt)
        else:
            base = cv2.convertScaleAbs(gfx.tint(frame, col, 0.6), alpha=0.35)

        # ---- glitch scheduling
        self.next_glitch -= dt
        if self.next_glitch <= 0:
            self.glitch = self.rng.uniform(0.12, 0.3)
            self.next_glitch = self.rng.uniform(1.5, 4.5)
        g_on = self.glitch > 0
        self.glitch = max(0.0, self.glitch - dt)

        # ---- hologram body (image work at half res, scanlines at full res)
        w2, h2 = W // 2, H // 2
        gray = cv2.cvtColor(cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 120)
        lum = cv2.addWeighted(gray, 0.85, edges, 0.6, 0)
        holo = cv2.merge([cv2.convertScaleAbs(lum, alpha=min(1.0, col[i] / 255.0 + 0.12)) for i in range(3)])
        holo = cv2.resize(holo, (W, H), interpolation=cv2.INTER_LINEAR)

        scan = 0.72 + 0.28 * np.sin(self.rows * 1.6 + t * 9.0)
        band_y = (t * 160) % (H + 200) - 100
        band = np.exp(-((self.rows - band_y) / 26.0) ** 2) * 0.9
        flicker = 0.82 + 0.1 * math.sin(t * 37) + 0.08 * math.sin(t * 13.3)
        rowf = np.clip((scan + band) * flicker, 0, 1.6).astype(np.float32)
        msmall = cv2.resize(mask, (w2, h2), interpolation=cv2.INTER_AREA)
        a_small = cv2.resize(msmall, (w2, H), interpolation=cv2.INTER_LINEAR) * rowf[:, None]
        alpha = cv2.resize(np.clip(a_small * 160, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)

        if g_on:
            for _ in range(7):
                y0 = int(self.rng.integers(0, H - 10))
                hh = int(self.rng.integers(6, 50))
                dx = int(self.rng.integers(-45, 45))
                holo[y0:y0 + hh] = np.roll(holo[y0:y0 + hh], dx, axis=1)
                alpha[y0:y0 + hh] = np.roll(alpha[y0:y0 + hh], dx, axis=1)
            holo = gfx.chroma_split(holo, 9)
        body = cv2.multiply(holo, cv2.merge([alpha, alpha, alpha]), scale=1 / 160.0)

        # rim light
        edge = cv2.morphologyEx((msmall * 255).astype(np.uint8), cv2.MORPH_GRADIENT, self.kernel)
        rim = cv2.merge([cv2.convertScaleAbs(edge, alpha=c / 255.0) for c in col])
        cv2.add(light, cv2.resize(rim, (W, H), interpolation=cv2.INTER_LINEAR), dst=light)

        # projector cone + rising particles
        bx = W // 2
        cols = np.where(msmall.max(0) > 0.5)[0]
        if len(cols):
            bx = int(cols.mean()) * 2
        gfx.add_glow(light, (bx, H + 10), 230, col, 0.55)
        cv2.ellipse(light, (bx, H - 14), (200, 22), 0, 0, 360, col, 2, cv2.LINE_AA)
        cv2.ellipse(light, (bx, H - 14), (150, 15), 0, 0, 360, gfx.scale_col(col, 0.6), 1, cv2.LINE_AA)
        self.parts.emit((bx, H - 14), 4, speed=(0, 10), life=(1.0, 2.2), color=col, size=(1, 2.2), vel=(0, -140),
                        jitter=80)
        self.parts.update(dt, drag=0.2)
        self.parts.render(light, gain=4.0)

        out = cv2.add(base, body)
        out = gfx.glow_add(out, light, 1.0)

        # floating data label near the head
        rows_on = np.where(msmall.max(1) > 0.5)[0]
        if len(rows_on):
            ty = int(rows_on[0]) * 2
            xs = np.where(msmall[min(h2 - 1, ty // 2 + 4)] > 0.5)[0]
            tx = int(xs.mean()) * 2 if len(xs) else bx
            self.signal += (self.rng.uniform(94, 99.9) - self.signal) * 0.05
            ax, ay = min(W - 260, tx + 120), max(40, ty - 30)
            cv2.line(out, (tx + 10, ty + 10), (ax, ay + 20), col, 1, cv2.LINE_AA)
            cv2.line(out, (ax, ay + 20), (ax + 200, ay + 20), col, 1, cv2.LINE_AA)
            cv2.circle(out, (tx + 10, ty + 10), 4, col, -1, cv2.LINE_AA)
            gfx.blit(out, gfx.text_sprite("SUBJECT_01", 18, col, "monob"), ax + 4, ay - 2)
            gfx.blit(out, gfx.text_sprite(f"SIGNAL {self.signal:4.1f}%  ·  SYNC OK", 14, (230, 230, 230), "mono"),
                     ax + 4, ay + 26)
        return out
