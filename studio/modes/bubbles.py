"""BUBBLE POP: a 45-second arcade game - pop iridescent bubbles with your fingertips, dodge the bombs."""
from __future__ import annotations

import functools
import math

import cv2
import numpy as np

from .. import gfx
from ..tracking import TIPS
from .base import Mode

ROUND = 45.0


def _bubble_base(D=192, gold=False):
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    c = (D - 1) / 2
    nx, ny = (xx - c) / (D / 2), (yy - c) / (D / 2)
    r = np.sqrt(nx ** 2 + ny ** 2)
    ang = np.arctan2(ny, nx)
    inside = np.clip((1 - r) * D / 2, 0, 1)
    rim = np.clip((r - 0.62) / 0.38, 0, 1) ** 2.4
    if gold:
        hue = np.full_like(r, 0.11) + 0.03 * np.sin(ang * 3)
        sat = np.full_like(r, 0.75)
    else:
        hue = (ang / math.tau + r * 0.45 + 0.5) % 1.0
        sat = np.full_like(r, 0.6)
    hsv = np.stack([hue * 180, sat * 255, np.full_like(r, 255)], -1).astype(np.uint8)
    col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    alpha = (0.07 + 0.85 * rim) * inside
    if gold:
        alpha = (0.25 + 0.7 * rim) * inside
    spec = np.exp(-(((nx + 0.36) / 0.2) ** 2 + ((ny + 0.42) / 0.12) ** 2))
    spec += 0.6 * np.exp(-(((nx - 0.45) / 0.09) ** 2 + ((ny - 0.5) / 0.06) ** 2))
    spec *= inside
    rgb = col * alpha[..., None] + 255.0 * spec[..., None]
    a = np.clip(alpha + spec, 0, 1)
    return np.clip(rgb, 0, 255).astype(np.float32), a.astype(np.float32)


def _bomb_base(D=192):
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    c = (D - 1) / 2
    nx, ny = (xx - c) / (D / 2), (yy - c) / (D / 2)
    r = np.sqrt(nx ** 2 + ny ** 2)
    body_r = 0.72
    inside = np.clip((body_r - r) * D / 2, 0, 1)
    shade = np.clip(1 - ((nx + 0.25) ** 2 + (ny + 0.3) ** 2) * 0.9, 0.15, 1)
    rgb = np.zeros((D, D, 3), np.float32)
    rgb[...] = np.array([40, 30, 60], np.float32) * shade[..., None]
    spikes = np.zeros((D, D), np.uint8)
    for k in range(10):
        a = k * math.tau / 10
        p0 = (int(c + math.cos(a) * D * 0.3), int(c + math.sin(a) * D * 0.3))
        p1 = (int(c + math.cos(a) * D * 0.48), int(c + math.sin(a) * D * 0.48))
        cv2.line(spikes, p0, p1, 255, int(D * 0.07), cv2.LINE_AA)
    sp = spikes.astype(np.float32) / 255.0 * (1 - inside)
    glow = np.exp(-((r - body_r) / 0.08) ** 2) * 0.9
    spec = np.exp(-(((nx + 0.3) / 0.14) ** 2 + ((ny + 0.32) / 0.1) ** 2)) * inside
    a = np.clip(inside + sp + glow * 0.8, 0, 1)
    rgb = rgb * inside[..., None] + np.array([50, 40, 200], np.float32) * sp[..., None]
    rgb += np.array([60, 60, 255], np.float32) * glow[..., None] + 230 * spec[..., None]
    return np.clip(rgb, 0, 255).astype(np.float32), a.astype(np.float32)


_BASES = {}


@functools.lru_cache(maxsize=512)
def _sprite(kind: str, d: int):
    if kind not in _BASES:
        _BASES[kind] = _bomb_base() if kind == "bomb" else _bubble_base(gold=(kind == "gold"))
    rgb, a = _BASES[kind]
    return (cv2.resize(rgb, (d, d), interpolation=cv2.INTER_AREA),
            cv2.resize(a, (d, d), interpolation=cv2.INTER_AREA))


class BubblePop(Mode):
    key = "bubbles"
    title = "BUBBLE POP"
    subtitle = "Pop bubbles with your fingertips · dodge the bombs"
    tagline = "45-second arcade game"
    needs = ("hands",)
    accent = (230, 140, 255)
    hints = (("FINGERTIPS", "pop"), ("GOLD", "+50"), ("BOMB", "-30"), ("SPACE", "start"))

    def __init__(self, app):
        super().__init__(app)
        self.parts = gfx.Particles(5000, self.rng)
        self.best = int(app.settings.get("bubble_best", 0))
        self.reset()

    def reset(self):
        self.state = "ready"
        self.bubbles: list[dict] = []
        self.popups: list = []
        self.score = 0
        self.time_left = ROUND
        self.spawn_t = 0.0
        self.combo = 0
        self.last_pop = -9.0
        self.flash = 0.0
        self.shake = 0.0
        self.over_t = 0.0
        self.new_best = False
        self.start_bubble = {"x": self.W / 2, "y": self.H / 2 + 20, "r": 105.0}
        self.trails: dict = {}

    def enter(self):
        if self.state != "play":
            self.reset()

    def on_key(self, k):
        if k == ord(" ") and self.state in ("ready", "over"):
            self._begin()
            return True
        return False

    def _begin(self):
        self.reset()
        self.state = "play"
        self.popups.append([self.W / 2, self.H / 2, "GO!", 0.0, (255, 255, 255), 64])

    def _spawn(self, elapsed):
        r = self.rng
        roll = r.random()
        kind = "bomb" if roll < min(0.18, 0.06 + elapsed * 0.003) else ("gold" if roll > 0.93 else "normal")
        rad = r.uniform(30, 62) if kind == "normal" else (r.uniform(26, 38) if kind == "gold" else r.uniform(36, 48))
        speed = r.uniform(90, 170) * (1 + elapsed / 50) * (1.35 if kind == "gold" else 1.0)
        self.bubbles.append({"x0": r.uniform(rad, self.W - rad), "y": self.H + rad, "r": rad, "vy": -speed,
                             "ph": r.uniform(0, math.tau), "amp": r.uniform(10, 40), "kind": kind, "x": 0.0})

    def _pop(self, b, t, silent=False):
        r = self.rng
        n = int(b["r"] * 2.2)
        ang = r.uniform(0, math.tau, n)
        pts = np.stack([b["x"] + np.cos(ang) * b["r"], b["y"] + np.sin(ang) * b["r"]], 1)
        if b["kind"] == "bomb":
            self.parts.emit((b["x"], b["y"]), 220, speed=(120, 650), life=(0.3, 1.0),
                            color=[(40, 120, 255), (40, 40, 255), (120, 220, 255), (255, 255, 255)], size=(2, 4))
            self.score = max(0, self.score - 30)
            self.combo = 0
            self.flash = 0.6
            self.shake = 18
            self.popups.append([b["x"], b["y"], "-30", t, (80, 80, 255), 40])
            return
        cols = [gfx.hsv(h, 0.6, 1.0) for h in np.linspace(0, 1, 8)] if b["kind"] == "normal" else \
            [(60, 210, 255), (140, 240, 255), (255, 255, 255)]
        vel = (pts - np.array([b["x"], b["y"]])) / b["r"]
        for i in range(n):
            self.parts.emit(pts[i], 1, speed=(0, 30), life=(0.3, 0.7), color=cols, size=(1.5, 3.0),
                            vel=vel[i] * r.uniform(80, 260))
        if silent:
            return
        self.combo = self.combo + 1 if t - self.last_pop < 0.9 else 1
        self.last_pop = t
        mult = min(5, 1 + self.combo // 3)
        pts_val = (50 if b["kind"] == "gold" else 10) * mult
        self.score += pts_val
        label = f"+{pts_val}" + (f"  x{mult}" if mult > 1 else "")
        self.popups.append([b["x"], b["y"], label, t, (140, 240, 255) if b["kind"] == "gold" else (255, 255, 255),
                            34 if mult == 1 else 40])

    def _tips(self, d):
        pts = []
        for h in d.hands:
            pts.extend(list(h.lm[TIPS]))
        return pts

    def render(self, frame, d, dt, t):
        W, H = self.W, self.H
        out = frame.copy()
        light = np.zeros_like(frame)
        tips = self._tips(d)
        for p in tips:
            gfx.add_glow(light, p, 18, self.accent, 0.7)

        if self.state in ("ready", "over"):
            if self.state == "over":
                self.over_t += dt
            sb = self.start_bubble
            sb["y"] = H / 2 + 40 + math.sin(t * 2) * 8
            can_start = self.state == "ready" or self.over_t > 1.5
            if can_start:
                d_ = int(sb["r"] * 2)
                gfx.blit(out, _sprite("normal", d_), sb["x"], sb["y"], anchor=(0.5, 0.5))
                gfx.blit(out, gfx.text_sprite("POP", 34, (255, 255, 255), "title", "Bold", glow=3,
                                              glow_color=self.accent, spacing=4), sb["x"], sb["y"] - 14,
                         anchor=(0.5, 0.5))
                gfx.blit(out, gfx.text_sprite("TO START", 16, (255, 255, 255), "title", "SemiBold", spacing=3),
                         sb["x"], sb["y"] + 20, anchor=(0.5, 0.5))
                for p in tips:
                    if (p[0] - sb["x"]) ** 2 + (p[1] - sb["y"]) ** 2 < sb["r"] ** 2:
                        self._pop({"x": sb["x"], "y": sb["y"], "r": sb["r"], "kind": "normal"}, t)
                        self._begin()
                        break
            if self.state == "over":
                gfx.blit(out, gfx.text_sprite("TIME'S UP", 64, (255, 255, 255), "title", "Bold", glow=6,
                                              glow_color=self.accent, spacing=4), W / 2, 140, anchor=(0.5, 0.5))
                gfx.blit(out, gfx.text_sprite(f"SCORE  {self.score}", 36, (255, 255, 255), "title", "SemiBold"),
                         W / 2, 210, anchor=(0.5, 0.5))
                msg = "NEW BEST!" if self.new_best else f"BEST  {self.best}"
                gfx.blit(out, gfx.text_sprite(msg, 24, (140, 240, 255) if self.new_best else (210, 210, 210),
                                              "title", "SemiBold", spacing=3), W / 2, 252, anchor=(0.5, 0.5))
            elif self.state == "ready":
                gfx.blit(out, gfx.text_sprite(f"BEST  {self.best}", 22, (220, 220, 220), "title", "SemiBold",
                                              spacing=3), W / 2, H / 2 - 110, anchor=(0.5, 0.5))

        if self.state == "play":
            elapsed = ROUND - self.time_left
            self.time_left -= dt
            self.spawn_t -= dt
            if self.spawn_t <= 0:
                self._spawn(elapsed)
                self.spawn_t = max(0.22, 0.75 - elapsed * 0.011) * self.rng.uniform(0.6, 1.3)
            if self.time_left <= 0:
                self.state = "over"
                self.over_t = 0.0
                self.time_left = 0
                if self.score > self.best:
                    self.best = self.score
                    self.new_best = True
                    self.app.settings["bubble_best"] = self.best
                    self.app.save_settings()
                for b in self.bubbles:
                    if b["kind"] != "bomb":
                        self._pop(b, t, silent=True)
                self.bubbles.clear()

        # ---- bubbles
        for b in list(self.bubbles):
            b["y"] += b["vy"] * dt
            b["x"] = b["x0"] + math.sin(t * 1.6 + b["ph"]) * b["amp"]
            if b["y"] < -b["r"] - 10:
                self.bubbles.remove(b)
                continue
            hit = any((p[0] - b["x"]) ** 2 + (p[1] - b["y"]) ** 2 < (b["r"] * 0.95) ** 2 for p in tips)
            if hit and self.state == "play":
                self._pop(b, t)
                self.bubbles.remove(b)
                continue
            dd = int(b["r"] * 2 * (1 + 0.03 * math.sin(t * 5 + b["ph"]))) // 2 * 2
            gfx.blit(out, _sprite(b["kind"], dd), b["x"], b["y"], anchor=(0.5, 0.5))
            if b["kind"] == "gold":
                gfx.add_glow(light, (b["x"], b["y"]), b["r"] * 1.8, (40, 180, 255), 0.35)
                if self.rng.random() < 0.3:
                    self.parts.emit((b["x"], b["y"]), 1, speed=(10, 40), life=(0.3, 0.6), color=(150, 240, 255),
                                    jitter=b["r"] * 0.6)
            elif b["kind"] == "bomb":
                gfx.add_glow(light, (b["x"], b["y"]), b["r"] * 1.6, (30, 30, 255), 0.3 + 0.25 * math.sin(t * 10))

        self.parts.update(dt, gravity=(0, 300), drag=1.4)
        self.parts.render(light, gain=5.0)
        out = gfx.glow_add(out, light, 1.0)

        # ---- floating score popups
        for p in list(self.popups):
            age = t - p[3] if p[3] else 0.0
            if p[3] == 0.0:
                p[3] = t
            if age > 0.9:
                self.popups.remove(p)
                continue
            a = 1.0 - max(0.0, (age - 0.5) / 0.4)
            gfx.blit(out, gfx.text_sprite(p[2], p[5], p[4], "title", "Bold", glow=3, glow_color=self.accent),
                     p[0], p[1] - age * 80, anchor=(0.5, 0.5), alpha=a, scale=1 + 0.3 * max(0, 0.15 - age) / 0.15)

        # ---- score HUD (top-center)
        if self.state == "play":
            cx = W // 2
            gfx.blit(out, gfx.text_sprite(f"{self.score}", 48, (255, 255, 255), "title", "Bold", glow=4,
                                          glow_color=self.accent), cx - 40, 34, anchor=(1, 0))
            tc = (80, 80, 255) if self.time_left < 10 else self.accent
            cv2.circle(out, (cx + 10, 64), 26, (60, 60, 60), 3, cv2.LINE_AA)
            gfx.ring_progress(out, (cx + 10, 64), 26, self.time_left / ROUND, tc, 4)
            gfx.blit(out, gfx.text_sprite(f"{int(math.ceil(self.time_left))}", 20, (255, 255, 255), "title", "Bold"),
                     cx + 10, 64, anchor=(0.5, 0.5))
            mult = min(5, 1 + self.combo // 3)
            if mult > 1 and t - self.last_pop < 0.9:
                gfx.blit(out, gfx.text_sprite(f"COMBO x{mult}", 22, (140, 240, 255), "title", "Bold", spacing=2),
                         cx + 50, 52, anchor=(0, 0))

        if self.flash > 0.01:
            out = cv2.addWeighted(out, 1.0, np.full_like(out, (40, 40, 255)), self.flash * 0.6, 0)
            self.flash *= math.exp(-dt * 6)
        if self.shake > 0.5:
            out = gfx.shake(out, self.shake, self.rng)
            self.shake *= math.exp(-dt * 10)
        return out
