"""NEON AIR CANVAS: draw glowing strokes in the air with your index finger, with a mandala symmetry mode."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import gfx
from .base import Mode


class Canvas(Mode):
    key = "canvas"
    title = "NEON AIR CANVAS"
    subtitle = "Point to draw · two fingers to hover & pick colors"
    tagline = "Paint light in the air"
    needs = ("hands",)
    accent = (220, 70, 255)
    hints = (("POINT", "draw"), ("2 FINGERS", "hover / pick"), ("FIST", "clear"), ("K", "mandala"),
             ("Z", "undo"), ("[ ]", "brush"))
    COLORS = [("CYAN", (255, 230, 40)), ("PINK", (200, 60, 255)), ("LIME", (60, 255, 140)),
              ("GOLD", (40, 200, 255)), ("FIRE", (30, 110, 255)), ("WHITE", (255, 255, 255)), ("RAINBOW", None)]

    def __init__(self, app):
        super().__init__(app)
        self.strokes: list[dict] = []
        self.active: dict[str, dict] = {}
        self.ink = np.zeros((self.H, self.W, 3), np.uint8)
        self.dirty = False
        self.color_i = 0
        self.width = 7
        self.sym = 1
        self.fist_t: dict[str, float] = {}
        self.hover_t = 0.0
        self.hover_i = -1
        self.parts = gfx.Particles(6000, self.rng)
        self.hue = 0.0
        self.ui = min(self.W / 1280, self.H / 720)
        sw = int(58 * self.ui)
        x = self.W - int(52 * self.ui)
        y0 = int(150 * self.ui)
        self.swatches = [(x, y0 + i * sw) for i in range(len(self.COLORS))]

    # ------------------------------------------------------------- helpers
    def _new_stroke(self, p):
        name, col = self.COLORS[self.color_i]
        return {"pts": [p.copy()], "color": col, "width": self.width, "rainbow": col is None, "hue0": self.hue}

    def _sym_pts(self, pts):
        pts = np.asarray(pts, np.float32)
        if self.sym == 1:
            return [pts]
        c = np.array([self.W / 2, self.H / 2], np.float32)
        out = []
        for k in range(self.sym):
            a = k * math.tau / self.sym
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
            q = (pts - c) @ R.T + c
            out.append(q)
            out.append(np.stack([2 * c[0] - q[:, 0], q[:, 1]], 1))  # mirrored copy -> kaleidoscope
        return out

    def _draw_stroke(self, layer, s):
        if len(s["pts"]) < 2:
            if s["pts"]:
                p = s["pts"][0]
                col = s["color"] or gfx.hsv(s["hue0"])
                for q in self._sym_pts([p]):
                    cv2.circle(layer, (int(q[0, 0]), int(q[0, 1])), s["width"] // 2 + 1, col, -1, cv2.LINE_AA)
            return
        w = s["width"]
        for pts in self._sym_pts(s["pts"]):
            if not s["rainbow"]:
                gfx.neon_polyline(layer, pts, s["color"], w)
            else:
                ip = pts.astype(np.int32)
                for j in (0, 1):
                    for i in range(len(ip) - 1):
                        col = gfx.hsv(s["hue0"] + i * 0.012)
                        if j == 0:
                            cv2.line(layer, tuple(ip[i]), tuple(ip[i + 1]), gfx.scale_col(col, 0.5), int(w * 2.2),
                                     cv2.LINE_AA)
                        else:
                            cv2.line(layer, tuple(ip[i]), tuple(ip[i + 1]), col, w, cv2.LINE_AA)
                cv2.polylines(layer, [ip.reshape(-1, 1, 2)], False, (255, 255, 255), max(1, w // 3), cv2.LINE_AA)

    def _rebuild(self):
        self.ink[:] = 0
        for s in self.strokes:
            self._draw_stroke(self.ink, s)
        self.dirty = False

    def _commit(self, label):
        s = self.active.pop(label, None)
        if s and len(s["pts"]) >= 1:
            self.strokes.append(s)
            self._draw_stroke(self.ink, s)

    def clear(self):
        pts, cols = [], []
        for s in self.strokes + list(self.active.values()):
            for P in self._sym_pts(s["pts"]):
                for i, p in enumerate(P[::2]):
                    pts.append(p)
                    cols.append(s["color"] or gfx.hsv(s["hue0"] + i * 0.024))
        if pts:
            P = np.array(pts, np.float32)
            n = len(P)
            v = self.rng.normal(0, 90, (n, 2)).astype(np.float32)
            v[:, 1] -= self.rng.uniform(40, 220, n)
            self.parts.add(P, v, self.rng.uniform(0.8, 1.8, n), np.array(cols, np.float32), np.full(n, 2.5))
        self.strokes.clear()
        self.active.clear()
        self.ink[:] = 0
        self.app.toast("Canvas cleared")

    def on_key(self, k):
        if k == ord("c"):
            self.clear()
        elif k == ord("z"):
            if self.strokes:
                self.strokes.pop()
                self._rebuild()
        elif k == ord("k"):
            self.sym = 6 if self.sym == 1 else 1
            self._rebuild()
            self.app.toast("Mandala symmetry ON" if self.sym > 1 else "Mandala symmetry OFF")
        elif k == ord("["):
            self.width = max(2, self.width - 2)
        elif k == ord("]"):
            self.width = min(30, self.width + 2)
        else:
            return False
        return True

    # ------------------------------------------------------------- frame
    def render(self, frame, d, dt, t):
        self.hue = (self.hue + dt * 0.25) % 1.0
        seen = set()
        hovering = None
        for h in d.hands:
            seen.add(h.label)
            tip = h.index_tip
            if h.gesture == "point":
                s = self.active.get(h.label)
                if s is None:
                    self.active[h.label] = self._new_stroke(tip)
                else:
                    last = s["pts"][-1]
                    if float(np.linalg.norm(tip - last)) > 2.5:
                        s["pts"].append(tip.copy())
                col = self.COLORS[self.color_i][1] or gfx.hsv(self.hue)
                self.parts.emit(tip, 3, speed=(20, 90), life=(0.3, 0.8), color=col, size=(1, 2.2))
            else:
                self._commit(h.label)
            if h.gesture == "peace" and hovering is None:
                hovering = tip
            if h.gesture == "fist":
                self.fist_t[h.label] = self.fist_t.get(h.label, 0.0) + dt
                if self.fist_t[h.label] > 0.9 and (self.strokes or self.active):
                    self.clear()
                    self.fist_t[h.label] = -1.0
            else:
                self.fist_t[h.label] = 0.0
        for label in list(self.active):
            if label not in seen:
                self._commit(label)

        # palette hover
        hi = -1
        if hovering is not None:
            for i, (sx, sy) in enumerate(self.swatches):
                if (hovering[0] - sx) ** 2 + (hovering[1] - sy) ** 2 < (34 * self.ui) ** 2:
                    hi = i
        if hi >= 0 and hi == self.hover_i:
            self.hover_t += dt
            if self.hover_t > 0.35 and self.color_i != hi:
                self.color_i = hi
                self.app.toast(f"Brush: {self.COLORS[hi][0]}")
        else:
            self.hover_t = 0.0
        self.hover_i = hi

        if self.dirty:
            self._rebuild()
        pulse = 0.88 + 0.12 * math.sin(t * 2.4)
        light = cv2.convertScaleAbs(self.ink, alpha=pulse)
        for s in self.active.values():
            self._draw_stroke(light, s)
        self.parts.update(dt, gravity=(0, 160), drag=0.8, turbulence=40, t=t)
        self.parts.render(light, gain=5.0)

        base = cv2.convertScaleAbs(frame, alpha=0.6)
        out = gfx.glow_add(base, light, 1.1)

        # cursors + fist progress
        for h in d.hands:
            tip = h.index_tip
            col = self.COLORS[self.color_i][1] or gfx.hsv(self.hue)
            r = self.width // 2 + 7
            if h.gesture == "point":
                cv2.circle(out, (int(tip[0]), int(tip[1])), max(3, self.width // 2), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (int(tip[0]), int(tip[1])), r, col, 2, cv2.LINE_AA)
            ft = self.fist_t.get(h.label, 0.0)
            if ft > 0.1:
                gfx.ring_progress(out, h.center, 46, ft / 0.9, (80, 80, 255), 5)
        # palette
        for i, (sx, sy) in enumerate(self.swatches):
            name, col = self.COLORS[i]
            sel = i == self.color_i
            r = int((22 if sel else 16) * self.ui)
            if col is None:
                for k in range(12):
                    cv2.ellipse(out, (sx, sy), (r, r), 0, k * 30 + t * 90, k * 30 + 31 + t * 90, gfx.hsv(k / 12), -1,
                                cv2.LINE_AA)
            else:
                cv2.circle(out, (sx, sy), r, col, -1, cv2.LINE_AA)
            cv2.circle(out, (sx, sy), r + 3, (255, 255, 255) if sel else (90, 90, 90), 2, cv2.LINE_AA)
            if i == self.hover_i and self.hover_t > 0:
                gfx.ring_progress(out, (sx, sy), r + 9, self.hover_t / 0.35, (255, 255, 255), 3)
        lbl = gfx.text_sprite(f"{self.COLORS[self.color_i][0]}  ·  {self.width}px" +
                              ("  ·  MANDALA" if self.sym > 1 else ""), int(16 * self.ui) + 2, (235, 235, 235), "semi")
        sx, sy = self.swatches[self.color_i]
        gfx.blit(out, lbl, sx - int(36 * self.ui), sy, anchor=(1, 0.5))
        return out
