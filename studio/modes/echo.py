"""TIME ECHO: rainbow ghost trails that follow your motion, plus a 3-second timer to clone yourself."""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from .. import gfx
from .base import Mode


class Echo(Mode):
    key = "echo"
    title = "TIME ECHO"
    subtitle = "Move to leave ghosts · hold a peace sign to clone yourself"
    tagline = "Ghost trails & clone army"
    needs = ("seg",)  # hands still tracked at half rate for the peace-sign trigger
    accent = (255, 240, 70)
    hints = (("MOVE", "ghost trail"), ("PEACE / SPACE", "clone (3s timer)"), ("C", "clear clones"),
             ("T", "trails"), ("B", "backdrop"))
    LAGS = [27, 22, 17, 12, 7, 3]
    BACKDROPS = ["LIVE", "NOIR", "VOID"]

    def __init__(self, app):
        super().__init__(app)
        self.w2, self.h2 = self.W // 2, self.H // 2
        self.hist = deque(maxlen=max(self.LAGS) + 1)
        self.clones: list[dict] = []
        self.trails = True
        self.backdrop = 0
        self.countdown = -1.0
        self.peace_t = 0.0
        self.flash = 0.0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def enter(self):
        self.hist.clear()

    def on_key(self, k):
        if k == ord(" "):
            self._start_countdown()
        elif k == ord("c"):
            self.clones.clear()
            self.app.toast("Clones cleared")
        elif k == ord("t"):
            self.trails = not self.trails
            self.app.toast("Ghost trails " + ("ON" if self.trails else "OFF"))
        elif k == ord("b"):
            self.backdrop = (self.backdrop + 1) % len(self.BACKDROPS)
            self.app.toast("Backdrop: " + self.BACKDROPS[self.backdrop])
        else:
            return False
        return True

    def _start_countdown(self):
        if self.countdown < 0:
            self.countdown = 3.0

    def _backdrop(self, frame):
        if self.backdrop == 0:
            return frame
        if self.backdrop == 1:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            return gfx.tint(g, (255, 160, 90), 0.45, 0.55)
        out = np.zeros_like(frame)
        out[:] = (18, 10, 8)
        for x in range(0, self.W, 64):
            cv2.line(out, (x, 0), (x, self.H), (40, 26, 18), 1)
        for y in range(0, self.H, 64):
            cv2.line(out, (0, y), (self.W, y), (40, 26, 18), 1)
        return out

    def render(self, frame, d, dt, t):
        mask = d.mask if d.mask is not None else np.zeros((self.H, self.W), np.float32)

        # ---------------- clone trigger (peace sign held)
        if any(h.gesture == "peace" for h in d.hands) and self.countdown < 0:
            self.peace_t += dt
            if self.peace_t > 0.6:
                self._start_countdown()
                self.peace_t = 0.0
        else:
            self.peace_t = 0.0
        if self.countdown >= 0:
            self.countdown -= dt
            if self.countdown < 0:
                self.clones.append({"img": frame.copy(), "mask": mask.copy(), "born": t})
                if len(self.clones) > 6:
                    self.clones.pop(0)
                self.flash = 1.0
                self.app.toast(f"Clone #{len(self.clones)} captured - move somewhere else!")

        small = cv2.resize(frame, (self.w2, self.h2), interpolation=cv2.INTER_AREA)
        msmall = cv2.resize(mask, (self.w2, self.h2), interpolation=cv2.INTER_AREA)
        self.hist.append((small, msmall))

        out = self._backdrop(frame)

        # ---------------- frozen clones (full res)
        for c in self.clones:
            age = t - c["born"]
            m = c["mask"]
            if age < 0.6:
                reveal = int(self.H * age / 0.6)
                m = m.copy()
                m[reveal:] = 0
                cv2.line(out, (0, reveal), (self.W, reveal), self.accent, 2, cv2.LINE_AA)
            src = c["img"] if self.backdrop != 1 else self._backdrop(c["img"])
            out = cv2.blendLinear(out, src, 1.0 - m, m)

        # ---------------- rainbow ghost trail (half res, native colour-matrix tints)
        if self.trails and len(self.hist) > self.LAGS[-1]:
            comp = cv2.resize(out, (self.w2, self.h2), interpolation=cv2.INTER_AREA)
            A = np.zeros((self.h2, self.w2), np.float32)
            n = len(self.LAGS)
            lumw = np.array([0.114, 0.587, 0.299], np.float32)
            for j, lag in enumerate(self.LAGS):
                if lag >= len(self.hist):
                    continue
                gf, gm = self.hist[-1 - lag]
                col = np.array(gfx.hsv(t * 0.12 + j / n, 0.85, 1.0), np.float32) / 255.0
                M = np.outer(col, lumw) * 1.3 + np.eye(3, dtype=np.float32) * 0.15
                tinted = cv2.transform(gf, M)
                a = gm * (0.18 + 0.42 * (j + 1) / n)
                comp = cv2.blendLinear(comp, tinted, 1.0 - a, a)
                A = A + a - A * a
            ghost = cv2.resize(comp, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            A = cv2.resize(A * (1.0 - msmall), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            out = cv2.blendLinear(out, ghost, 1.0 - A, A)

        # ---------------- the live you, with a neon rim
        out = cv2.blendLinear(out, frame, 1.0 - mask, mask)
        edge = cv2.morphologyEx((msmall * 255).astype(np.uint8), cv2.MORPH_GRADIENT, self.kernel)
        edge = cv2.GaussianBlur(edge, (0, 0), 2.0)
        rim_col = gfx.hsv(t * 0.12 + 0.95, 0.7, 1.0)
        rim = cv2.merge([cv2.convertScaleAbs(edge, alpha=1.6 * rim_col[i] / 255.0) for i in range(3)])
        cv2.add(out, cv2.resize(rim, (self.W, self.H), interpolation=cv2.INTER_LINEAR), dst=out)

        # ---------------- countdown UI
        if self.countdown >= 0:
            n = int(math.ceil(self.countdown))
            frac = self.countdown - math.floor(self.countdown)
            cx, cy = self.W // 2, self.H // 2
            gfx.ring_progress(out, (cx, cy), 92, frac, self.accent, 6)
            spr = gfx.text_sprite(str(max(1, n)), 120, (255, 255, 255), "title", "Bold", glow=6, glow_color=self.accent)
            gfx.blit(out, spr, cx, cy, anchor=(0.5, 0.5), scale=1.0 + 0.25 * frac)
            hint = gfx.text_sprite("STRIKE A POSE", 26, (255, 255, 255), "title", "SemiBold", spacing=4)
            gfx.blit(out, hint, cx, cy + 120, anchor=(0.5, 0))
        elif self.peace_t > 0.05:
            for h in d.hands:
                if h.gesture == "peace":
                    gfx.ring_progress(out, h.lm[8], 30, self.peace_t / 0.6, self.accent, 4)
        if self.flash > 0.01:
            out = cv2.addWeighted(out, 1.0, np.full_like(out, 255), self.flash * 0.8, 0)
            self.flash *= math.exp(-dt * 6)
        return out
