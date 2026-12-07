"""CODE RAIN: you are rendered as glowing glyphs while code streams down the screen."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import gfx
from .base import Mode


def _atlas(cell: int):
    if gfx.has_font("jp"):
        chars = [chr(c) for c in range(0xFF66, 0xFF9E)] + list("0123456789")
        f = gfx.font("jp", int(cell * 0.95))
    else:
        chars = list("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ<>=+*:")
        f = gfx.font("mono", int(cell * 0.95))
    tiles = []
    for ch in chars:
        im = Image.new("L", (cell, cell), 0)
        dr = ImageDraw.Draw(im)
        l, t, r, b = f.getbbox(ch)
        dr.text(((cell - (r - l)) / 2 - l, (cell - (b - t)) / 2 - t), ch, font=f, fill=255)
        a = np.asarray(im, np.float32) / 255.0
        if np.random.random() < 0.5:
            a = a[:, ::-1]
        tiles.append(a)
    return np.stack(tiles).astype(np.float32)


class CodeRain(Mode):
    key = "rain"
    title = "CODE RAIN"
    subtitle = "You, rendered in falling glyphs"
    tagline = "Become living code"
    needs = ("seg",)
    accent = (110, 255, 120)
    hints = (("MOVE", "you are the code"), ("P", "palette"), ("V", "reveal camera"), ("+ / -", "glyph size"))
    PALETTES = [((110, 255, 120), "EMERALD"), ((255, 220, 60), "CYAN"), ((40, 180, 255), "AMBER"),
                ((230, 90, 255), "NEON PINK"), ((255, 255, 255), "MONO")]
    CELLS = [10, 12, 16, 20]
    LEVELS = 24

    def _colormap(self):
        if self._lut is None or self._lut_pal != self.pal:
            col = self.PALETTES[self.pal][0]
            ramp = gfx.ramp_lut([(0, (0, 0, 0)), (100 / 255, gfx.scale_col(col, 0.55)), (200 / 255, col),
                                 (215 / 255, gfx.mix_col(col, (255, 255, 255), 0.35)), (225 / 255, (255, 255, 255)),
                                 (1.0, (255, 255, 255))])
            self._lut = np.clip(ramp, 0, 255).astype(np.uint8).reshape(256, 1, 3)
            self._lut_pal = self.pal
        return self._lut

    def __init__(self, app):
        super().__init__(app)
        self.pal = 0
        self.cell_i = 1
        self.reveal = False
        self._setup()

    def _setup(self):
        c = self.CELLS[self.cell_i]
        self.cell = c
        self.atlas = _atlas(c)
        L = self.LEVELS
        lv = np.linspace(0, 215, L, dtype=np.float32)[:, None, None, None]
        a8 = np.concatenate([self.atlas[None] * lv, self.atlas[None] * 255.0], 0)  # last level = white head
        self.atlas8 = np.clip(a8, 0, 255).astype(np.uint8)
        self._lut = None
        self.rows, self.cols = self.H // c, self.W // c
        r = self.rng
        self.glyph = r.integers(0, len(self.atlas), (self.rows, self.cols))
        self.trail = np.zeros((self.rows, self.cols), np.float32)
        nd = 2
        self.head = r.uniform(-self.rows, self.rows, (nd, self.cols)).astype(np.float32)
        self.speed = r.uniform(8, 26, (nd, self.cols)).astype(np.float32)

    def on_key(self, k):
        if k == ord("p"):
            self.pal = (self.pal + 1) % len(self.PALETTES)
            self.app.toast("Palette: " + self.PALETTES[self.pal][1])
        elif k == ord("v"):
            self.reveal = not self.reveal
        elif k in (ord("+"), ord("=")):
            self.cell_i = max(0, self.cell_i - 1)
            self._setup()
        elif k in (ord("-"), ord("_")):
            self.cell_i = min(len(self.CELLS) - 1, self.cell_i + 1)
            self._setup()
        else:
            return False
        return True

    def render(self, frame, d, dt, t):
        r = self.rng
        rows, cols, c = self.rows, self.cols, self.cell
        # ---- rain simulation
        self.head += self.speed * dt
        done = self.head > rows + 6
        if done.any():
            self.head[done] = r.uniform(-rows * 0.8, -2, done.sum())
            self.speed[done] = r.uniform(8, 26, done.sum())
        self.trail *= 0.88 ** (dt * 60)
        heads = np.zeros((rows, cols), np.float32)
        hr = self.head.astype(np.int32)
        ci = np.broadcast_to(np.arange(cols), hr.shape)
        ok = (hr >= 0) & (hr < rows)
        self.trail[hr[ok], ci[ok]] = 1.0
        heads[hr[ok], ci[ok]] = 1.0
        self.glyph[hr[ok], ci[ok]] = r.integers(0, len(self.atlas), ok.sum())
        flip = r.random((rows, cols)) < 0.02
        self.glyph[flip] = r.integers(0, len(self.atlas), flip.sum())

        # ---- you, as brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if d.mask is not None:
            m = cv2.resize(d.mask, (cols, rows), interpolation=cv2.INTER_AREA)
        else:
            m = np.zeros_like(g)
        if (m > 0.5).any():
            vals = g[m > 0.5]
            lo, hi = np.percentile(vals, 3), np.percentile(vals, 97)
            g = np.clip((g - lo) / max(hi - lo, 1e-3), 0, 1) ** 0.85
        person = m * (0.10 + 0.95 * g)
        b = np.maximum(self.trail * (0.62 - 0.35 * m), person + self.trail * m * 0.25)
        # glyphs inside the silhouette shimmer faster
        flip2 = (r.random((rows, cols)) < 0.06) & (m > 0.5)
        self.glyph[flip2] = r.integers(0, len(self.atlas), flip2.sum())

        lv = np.clip(b * (self.LEVELS - 1), 0, self.LEVELS - 1).astype(np.intp)
        lv[(heads > 0) & (m < 0.5)] = self.LEVELS  # white heads (outside the body)
        img = self.atlas8[lv, self.glyph].transpose(0, 2, 1, 3).reshape(rows * c, cols * c)
        out = np.zeros((self.H, self.W, 3), np.uint8)
        out[:rows * c, :cols * c] = cv2.applyColorMap(img, self._colormap())
        if self.reveal:
            out = cv2.add(out, cv2.convertScaleAbs(frame, alpha=0.35))
        return cv2.add(out, gfx.bloom_layer(out, 0.8))
