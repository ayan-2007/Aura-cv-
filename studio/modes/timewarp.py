"""TIME WARP SCAN: a glowing scan line sweeps the screen, freezing each row of time as it passes."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import gfx
from .base import Mode


class TimeWarp(Mode):
    key = "warp"
    title = "TIME WARP SCAN"
    subtitle = "Pinch to start · the line freezes time as it passes"
    tagline = "Freeze time line by line"
    needs = ("hands",)
    accent = (255, 210, 0)
    hints = (("PINCH / SPACE", "start scan"), ("D", "direction"), ("+ / -", "speed"), ("S", "save"))
    DURATIONS = [3.0, 5.0, 7.0, 10.0]

    def __init__(self, app):
        super().__init__(app)
        self.state = "idle"
        self.frozen = None
        self.pos = 0.0
        self.timer = 0.0
        self.vertical = True
        self.dur_i = 1

    def enter(self):
        self.state = "idle"

    def on_key(self, k):
        if k == ord(" "):
            self._start()
        elif k == ord("d"):
            self.vertical = not self.vertical
            self.app.toast("Scan direction: " + ("TOP > BOTTOM" if self.vertical else "LEFT > RIGHT"))
        elif k in (ord("+"), ord("=")):
            self.dur_i = max(0, self.dur_i - 1)
            self.app.toast(f"Scan time {self.DURATIONS[self.dur_i]:.0f}s")
        elif k in (ord("-"), ord("_")):
            self.dur_i = min(len(self.DURATIONS) - 1, self.dur_i + 1)
            self.app.toast(f"Scan time {self.DURATIONS[self.dur_i]:.0f}s")
        else:
            return False
        return True

    def _start(self):
        if self.state in ("idle", "done"):
            self.state = "countdown"
            self.timer = 3.0

    def render(self, frame, d, dt, t):
        W, H = self.W, self.H
        if any(h.pinch_down for h in d.hands):
            self._start()
        out = frame.copy()
        light = np.zeros_like(frame)
        limit = H if self.vertical else W

        if self.state == "countdown":
            self.timer -= dt
            n = int(math.ceil(self.timer))
            frac = self.timer - math.floor(self.timer)
            gfx.ring_progress(out, (W // 2, H // 2), 80, frac, self.accent, 5)
            gfx.blit(out, gfx.text_sprite(str(max(1, n)), 110, (255, 255, 255), "title", "Bold", glow=6,
                                          glow_color=self.accent), W // 2, H // 2, anchor=(0.5, 0.5),
                     scale=1 + 0.2 * frac)
            if self.timer <= 0:
                self.state = "scan"
                self.pos = 0.0
                self.frozen = frame.copy()
            return out

        if self.state == "scan":
            prev = int(self.pos)
            self.pos = min(limit, self.pos + limit / self.DURATIONS[self.dur_i] * dt)
            cur = int(self.pos)
            if self.vertical:
                self.frozen[prev:cur + 1] = frame[prev:cur + 1]
                out[:cur] = self.frozen[:cur]
            else:
                self.frozen[:, prev:cur + 1] = frame[:, prev:cur + 1]
                out[:, :cur] = self.frozen[:, :cur]
            if self.vertical:
                cv2.line(light, (0, cur), (W, cur), self.accent, 4, cv2.LINE_AA)
                cv2.line(light, (0, cur), (W, cur), (255, 255, 255), 1, cv2.LINE_AA)
                band = light[max(0, cur - 40):cur]
                if len(band):
                    ramp = np.linspace(0, 0.25, len(band), dtype=np.float32)[:, None, None]
                    band[:] = np.clip(band + ramp * np.array(self.accent, np.float32), 0, 255).astype(np.uint8)
            else:
                cv2.line(light, (cur, 0), (cur, H), self.accent, 4, cv2.LINE_AA)
                cv2.line(light, (cur, 0), (cur, H), (255, 255, 255), 1, cv2.LINE_AA)
                band = light[:, max(0, cur - 40):cur]
                if band.shape[1]:
                    ramp = np.linspace(0, 0.25, band.shape[1], dtype=np.float32)[None, :, None]
                    band[:] = np.clip(band + ramp * np.array(self.accent, np.float32), 0, 255).astype(np.uint8)
            if cur >= limit:
                self.state = "done"
                self.app.toast("Scan complete - press S to save it")
            return gfx.glow_add(out, light, 1.2)

        if self.state == "done" and self.frozen is not None:
            out = self.frozen.copy()
            a = 0.55 + 0.45 * math.sin(t * 3)
            gfx.blit(out, gfx.text_sprite("PINCH TO SCAN AGAIN", 22, (255, 255, 255), "title", "SemiBold",
                                          glow=3, glow_color=self.accent, spacing=3), W // 2, H - 120,
                     anchor=(0.5, 0.5), alpha=a)
            return out

        a = 0.55 + 0.45 * math.sin(t * 3)
        gfx.blit(out, gfx.text_sprite("PINCH OR PRESS SPACE TO START THE SCAN", 24, (255, 255, 255), "title",
                                      "SemiBold", glow=3, glow_color=self.accent, spacing=2), W // 2, H // 2,
                 anchor=(0.5, 0.5), alpha=a)
        return out
