"""On-screen UI: title block, gesture hints, toasts, title cards, hot-corner menu button and the hand-driven menu."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import gfx

DWELL_TILE = 0.8
DWELL_BTN = 0.8


def _rgb(c, a=255):
    return int(c[2]), int(c[1]), int(c[0]), a


def _ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


class HUD:
    def __init__(self, app):
        self.app = app
        self.W, self.H = app.W, app.H
        self.s = min(self.W / 1280, self.H / 720)
        s = self.s
        th, bh = int(130 * s), int(110 * s)
        y = np.arange(th, dtype=np.float32) / th
        self.top_shade = (1 - 0.6 * (1 - y) ** 1.6)[:, None, None]
        y2 = np.arange(bh, dtype=np.float32) / bh
        self.bot_shade = (1 - 0.65 * y2 ** 1.6)[:, None, None]
        self.btn = (self.W - int(52 * s), int(52 * s))
        self.btn_r = int(24 * s)
        self.btn_dwell = 0.0
        self.cool = 0.0
        self.toasts: list[list] = []
        self.visible = True
        self.menu_open = False
        self.menu_t = 0.0
        self.dwell: dict[int, float] = {}
        self._hints: dict[str, tuple] = {}
        self._tiles: dict[tuple, tuple] = {}
        self.rects = self._layout()

    # ------------------------------------------------------------------ toasts
    def toast(self, msg: str):
        self.toasts.append([msg, time.perf_counter()])
        self.toasts = self.toasts[-3:]

    # ------------------------------------------------------------------ cached sprites
    def _hint_sprite(self, m):
        if m.key in self._hints:
            return self._hints[m.key]
        ss = 2
        s = self.s * ss
        fk = gfx.font("title", int(13 * s), "Bold")
        fv = gfx.font("body", int(14 * s))
        pad, gap, h, inner = int(11 * s), int(8 * s), int(30 * s), int(7 * s)
        items, x = [], 0
        for k, v in m.hints:
            wk, wv = fk.getlength(k), fv.getlength(v)
            w = int(pad + wk + inner + wv + pad)
            items.append((x, w, k, v, wk))
            x += w + gap
        total = max(1, x - gap)
        im = Image.new("RGBA", (total + 4, h + 4), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        for x0, w, k, v, wk in items:
            dr.rounded_rectangle([x0, 0, x0 + w, h], h // 2, fill=(10, 10, 16, 175), outline=(255, 255, 255, 38),
                                 width=ss)
            kb = fk.getbbox(k)
            dr.text((x0 + pad, (h - (kb[3] - kb[1])) / 2 - kb[1]), k, font=fk, fill=_rgb(m.accent))
            vb = fv.getbbox(v)
            dr.text((x0 + pad + wk + inner, (h - (vb[3] - vb[1])) / 2 - vb[1]), v, font=fv, fill=(225, 225, 232, 255))
        im = im.resize((im.width // ss, im.height // ss), Image.LANCZOS)
        spr = gfx.sprite_from_rgba(np.asarray(im))
        self._hints[m.key] = spr
        return spr

    def _layout(self):
        s = self.s
        n = len(self.app.modes)
        cols = 3
        rows = math.ceil(n / cols)
        tw, th, gx, gy = int(345 * s), int(122 * s), int(22 * s), int(18 * s)
        total_w = cols * tw + (cols - 1) * gx
        total_h = rows * th + (rows - 1) * gy
        x0 = (self.W - total_w) // 2
        y0 = max(int(180 * s), (self.H - total_h) // 2 + int(40 * s))
        y0 = min(y0, self.H - total_h - int(24 * s))
        return [(x0 + (i % cols) * (tw + gx), y0 + (i // cols) * (th + gy),
                 x0 + (i % cols) * (tw + gx) + tw, y0 + (i // cols) * (th + gy) + th) for i in range(n)]

    def _tile_sprite(self, i, hover, active):
        key = (i, hover, active)
        if key in self._tiles:
            return self._tiles[key]
        m = self.app.modes[i]
        x0, y0, x1, y1 = self.rects[i]
        ss = 2
        tw, th = (x1 - x0) * ss, (y1 - y0) * ss
        s = self.s * ss
        acc = _rgb(m.accent)
        im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        fill = (30, 30, 44, 230) if hover else (12, 12, 20, 200)
        outline = acc if (hover or active) else (acc[0] // 2, acc[1] // 2, acc[2] // 2, 220)
        dr.rounded_rectangle([ss, ss, tw - ss, th - ss], int(16 * s), fill=fill, outline=outline,
                             width=int((3 if hover else 2) * ss))
        dr.text((int(20 * s), int(14 * s)), f"{i + 1:02d}", font=gfx.font("monob", int(17 * s)), fill=acc)
        if active:
            dr.text((int(58 * s), int(16 * s)), "ACTIVE", font=gfx.font("title", int(12 * s), "Bold"),
                    fill=(255, 255, 255, 200))
        dr.text((int(20 * s), int(40 * s)), m.title, font=gfx.font("title", int(26 * s), "Bold"),
                fill=(255, 255, 255, 255))
        dr.text((int(20 * s), int(80 * s)), m.tagline, font=gfx.font("body", int(15 * s)), fill=(185, 185, 198, 255))
        bx = tw - int(18 * s)
        dr.rounded_rectangle([bx - int(4 * s), int(18 * s), bx, th - int(18 * s)], int(2 * s),
                             fill=acc[:3] + ((255,) if hover else (150,)))
        im = im.resize((tw // ss, th // ss), Image.LANCZOS)
        spr = gfx.sprite_from_rgba(np.asarray(im))
        self._tiles[key] = spr
        return spr

    # ------------------------------------------------------------------ pieces
    def _shade(self, img):
        th, bh = len(self.top_shade), len(self.bot_shade)
        img[:th] = (img[:th].astype(np.float32) * self.top_shade).astype(np.uint8)
        img[-bh:] = (img[-bh:].astype(np.float32) * self.bot_shade).astype(np.uint8)

    def _title_block(self, img, m, age):
        s = self.s
        e = _ease(age / 0.5)
        dx = int((1 - e) * -30 * s)
        x, y = int(26 * s) + dx, int(24 * s)
        cv2.rectangle(img, (x, y + int(4 * s)), (x + max(2, int(4 * s)), y + int(52 * s)), m.accent, -1)
        gfx.blit(img, gfx.text_sprite(m.title, int(28 * s), (255, 255, 255), "title", "Bold", spacing=2),
                 x + int(14 * s), y, alpha=e)
        gfx.blit(img, gfx.text_sprite(m.subtitle, int(16 * s), (200, 200, 210), "body"),
                 x + int(14 * s), y + int(36 * s), alpha=e)

    def _title_card(self, img, m, age):
        if age > 1.6:
            return
        env = min(_ease(age / 0.25), 1.0 - max(0.0, (age - 1.05) / 0.55))
        if env <= 0:
            return
        s = self.s
        cx, cy = self.W // 2, self.H // 2 - int(20 * s)
        big = gfx.text_sprite(m.title, int(78 * s), (255, 255, 255), "title", "Bold", glow=8 * s,
                              glow_color=m.accent, spacing=int(6 * s))
        gfx.blit(img, big, cx, cy, anchor=(0.5, 0.5), alpha=env, scale=1.0 + 0.06 * (1 - _ease(age / 0.6)))
        L = int(280 * s * _ease(age / 0.5))
        ly = cy + int(56 * s)
        col = gfx.scale_col(m.accent, env)
        cv2.line(img, (cx - L - int(20 * s), ly), (cx - int(20 * s), ly), col, 2, cv2.LINE_AA)
        cv2.line(img, (cx + int(20 * s), ly), (cx + L + int(20 * s), ly), col, 2, cv2.LINE_AA)
        cv2.circle(img, (cx, ly), max(2, int(4 * s)), col, -1, cv2.LINE_AA)
        gfx.blit(img, gfx.text_sprite(m.subtitle, int(21 * s), (235, 235, 240), "body"), cx, ly + int(18 * s),
                 anchor=(0.5, 0), alpha=env)

    def _toasts(self, img, now):
        s = self.s
        y = self.H - int(70 * s)
        for msg, t0 in reversed(self.toasts):
            age = now - t0
            if age > 2.4:
                continue
            a = min(_ease(age / 0.2), 1.0 - max(0.0, (age - 1.9) / 0.5))
            spr = gfx.text_sprite(msg, int(17 * s), (255, 255, 255), "semi")
            w, h = gfx.sprite_size(spr)
            pad = int(14 * s)
            pill = gfx.sprite_from_rgba(gfx.rounded_rect_rgba(w + 2 * pad, h + pad, (h + pad) // 2, (12, 12, 18, 210),
                                                              (255, 255, 255, 60), 1))
            yy = y - int((1 - _ease(age / 0.25)) * -12 * s)
            gfx.blit(img, pill, self.W // 2, yy, anchor=(0.5, 1), alpha=a)
            gfx.blit(img, spr, self.W // 2, yy - (h + pad) // 2, anchor=(0.5, 0.5), alpha=a)
            y -= h + pad + int(8 * s)
        self.toasts = [x for x in self.toasts if now - x[1] < 2.4]

    def _button(self, img, dt, hands, click):
        bx, by = self.btn
        r = self.btn_r
        self.cool = max(0.0, self.cool - dt)
        hover = any((h.index_tip[0] - bx) ** 2 + (h.index_tip[1] - by) ** 2 < (r * 1.9) ** 2 for h in hands)
        if hover and self.cool <= 0:
            self.btn_dwell += dt
        else:
            self.btn_dwell = max(0.0, self.btn_dwell - dt * 2)
        toggled = False
        if click is not None and (click[0] - bx) ** 2 + (click[1] - by) ** 2 < (r * 1.6) ** 2:
            toggled = True
        if self.btn_dwell >= DWELL_BTN:
            toggled = True
            self.btn_dwell = 0.0
        overlay = img[by - r - 4:by + r + 5, bx - r - 4:bx + r + 5]
        if overlay.size:
            overlay[:] = (overlay.astype(np.float32) * 0.45).astype(np.uint8)
        col = (255, 255, 255) if hover else (220, 220, 220)
        cv2.circle(img, (bx, by), r, col, 2, cv2.LINE_AA)
        k = int(9 * self.s)
        if self.menu_open:
            cv2.line(img, (bx - k, by - k), (bx + k, by + k), col, 2, cv2.LINE_AA)
            cv2.line(img, (bx - k, by + k), (bx + k, by - k), col, 2, cv2.LINE_AA)
        else:
            for dy in (-k + 2, 0, k - 2):
                cv2.line(img, (bx - k, by + dy), (bx + k, by + dy), col, 2, cv2.LINE_AA)
        if self.btn_dwell > 0:
            gfx.ring_progress(img, (bx, by), r + 7, self.btn_dwell / DWELL_BTN, (255, 255, 255), 3)
        lbl = gfx.text_sprite("CLOSE" if self.menu_open else "MENU", int(11 * self.s), (220, 220, 220), "title", "Bold",
                              spacing=2)
        gfx.blit(img, lbl, bx, by + r + int(8 * self.s), anchor=(0.5, 0))
        if toggled:
            self.cool = 1.0
        return toggled

    def _stats(self, img, idx, n, fps, rec_t):
        s = self.s
        txt = f"{idx + 1}/{n}   {fps:4.1f} FPS"
        gfx.blit(img, gfx.text_sprite(txt, int(13 * s), (190, 190, 200), "mono"), self.W - int(22 * s),
                 self.H - int(22 * s), anchor=(1, 1))
        if rec_t is not None:
            on = int(time.perf_counter() * 2) % 2 == 0
            x, y = self.W - int(190 * s), int(44 * s)
            if on:
                cv2.circle(img, (x, y), max(4, int(7 * s)), (40, 40, 255), -1, cv2.LINE_AA)
            mm, ss = divmod(int(rec_t), 60)
            gfx.blit(img, gfx.text_sprite(f"REC {mm:02d}:{ss:02d}", int(15 * s), (255, 255, 255), "monob"),
                     x + int(14 * s), y, anchor=(0, 0.5))

    # ------------------------------------------------------------------ menu
    def open_menu(self, t):
        self.menu_open = True
        self.menu_t = t
        self.dwell.clear()

    def _menu(self, img, t, dt, hands, click, current):
        s = self.s
        W, H = self.W, self.H
        small = cv2.resize(img, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 1.6)
        img[:] = cv2.convertScaleAbs(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), alpha=0.42)
        age = t - self.menu_t
        e = _ease(age / 0.35)
        gfx.blit(img, gfx.text_sprite("CHOOSE YOUR EFFECT", int(40 * s), (255, 255, 255), "title", "Bold", glow=5 * s,
                                      glow_color=(255, 160, 80), spacing=int(8 * s)),
                 W // 2, int(80 * s) - (1 - e) * 20, anchor=(0.5, 0.5), alpha=e)
        gfx.blit(img, gfx.text_sprite("point and hold on a tile   ·   or press 1-9   ·   or click",
                                      int(17 * s), (200, 200, 215), "body"), W // 2, int(122 * s), anchor=(0.5, 0.5),
                 alpha=e)
        tips = [h.index_tip for h in hands]
        hovered = set()
        for p in tips:
            for i, (x0, y0, x1, y1) in enumerate(self.rects):
                if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                    hovered.add(i)
        chosen = None
        for i in range(len(self.rects)):
            if i in hovered:
                self.dwell[i] = self.dwell.get(i, 0.0) + dt
                if self.dwell[i] >= DWELL_TILE and age > 0.4:
                    chosen = i
            else:
                self.dwell[i] = 0.0
        if click is not None:
            for i, (x0, y0, x1, y1) in enumerate(self.rects):
                if x0 <= click[0] <= x1 and y0 <= click[1] <= y1:
                    chosen = i
        for i, (x0, y0, x1, y1) in enumerate(self.rects):
            ei = _ease((age - i * 0.035) / 0.3)
            spr = self._tile_sprite(i, i in hovered, i == current)
            gfx.blit(img, spr, x0, y0 + (1 - ei) * 34 * s, alpha=ei)
            if self.dwell.get(i, 0) > 0:
                frac = self.dwell[i] / DWELL_TILE
                cv2.line(img, (x0 + int(18 * s), y1 - int(10 * s)),
                         (x0 + int(18 * s) + int((x1 - x0 - 36 * s) * min(1, frac)), y1 - int(10 * s)),
                         self.app.modes[i].accent, max(2, int(4 * s)), cv2.LINE_AA)
        for p in tips:
            light = np.zeros((int(70 * s), int(70 * s), 3), np.uint8)
            c = (light.shape[1] // 2, light.shape[0] // 2)
            gfx.add_glow(light, c, int(30 * s), (255, 200, 120), 0.9)
            gfx.blit(img, (light.astype(np.float32), np.zeros(light.shape[:2], np.float32)), p[0], p[1],
                     anchor=(0.5, 0.5), additive=True)
            cv2.circle(img, (int(p[0]), int(p[1])), int(9 * s), (255, 255, 255), 2, cv2.LINE_AA)
        return chosen

    # ------------------------------------------------------------------ main entry
    def draw(self, img, mode, idx, n, d, dt, t, fps, rec_t, switch_age, click):
        """Draws the UI. Returns ("menu", None) / ("select", i) / (None, None)."""
        action = (None, None)
        now = time.perf_counter()
        hands = d.hands
        if self.menu_open:
            chosen = self._menu(img, t, dt, hands, click, idx)
            if chosen is not None:
                self.menu_open = False
                self.cool = 1.2
                action = ("select", chosen)
                click = None
        elif self.visible:
            self._shade(img)
            self._title_block(img, mode, switch_age)
            hs = self._hint_sprite(mode)
            gfx.blit(img, hs, int(24 * self.s), self.H - int(20 * self.s), anchor=(0, 1))
            self._title_card(img, mode, switch_age)
            self._stats(img, idx, n, fps, rec_t)
        if self.visible or self.menu_open:
            if self._button(img, dt, hands, click):
                action = ("menu", None)
        self._toasts(img, now)
        return action
