"""Graphics toolkit: bloom/glow, crisp text sprites, particles, lightning, misc drawing helpers."""
from __future__ import annotations

import colorsys
import functools
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TAU = math.tau

# --------------------------------------------------------------------------- colour helpers

def hsv(h: float, s: float = 1.0, v: float = 1.0) -> tuple[int, int, int]:
    """HSV (0..1) -> BGR int tuple."""
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(b * 255), int(g * 255), int(r * 255)


def scale_col(c, k: float) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, x * k))) for x in c)


def mix_col(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def ramp_lut(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Build a (256,3) float32 colour ramp from [(pos, bgr), ...]."""
    lut = np.zeros((256, 3), np.float32)
    xs = np.linspace(0, 1, 256)
    pos = [p for p, _ in stops]
    for c in range(3):
        lut[:, c] = np.interp(xs, pos, [col[c] for _, col in stops])
    return lut


# --------------------------------------------------------------------------- fonts & text

_FONT_CANDIDATES = {
    "title": ["bahnschrift.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"],
    "body": ["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf", "arial.ttf"],
    "semi": ["seguisb.ttf", "segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"],
    "light": ["segoeuil.ttf", "segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"],
    "mono": ["consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"],
    "monob": ["consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf", "courbd.ttf"],
    "jp": ["msgothic.ttc", "YuGothM.ttc", "NotoSansCJK-Regular.ttc", "Hiragino Sans GB.ttc"],
}
_FONT_DIRS = [
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/opentype/noto",
    "/Library/Fonts",
    "/System/Library/Fonts",
    os.path.expanduser("~/.fonts"),
]


@functools.lru_cache(maxsize=128)
def font(kind: str, size: int, weight: str | None = None):
    for name in _FONT_CANDIDATES.get(kind, _FONT_CANDIDATES["body"]):
        for d in _FONT_DIRS + [""]:
            path = os.path.join(d, name) if d else name
            try:
                f = ImageFont.truetype(path, size)
            except OSError:
                continue
            if weight:
                try:
                    f.set_variation_by_name(weight)
                except Exception:
                    pass
            return f
    return ImageFont.load_default(size)


def has_font(kind: str) -> bool:
    for name in _FONT_CANDIDATES.get(kind, []):
        for d in _FONT_DIRS:
            if os.path.exists(os.path.join(d, name)):
                return True
    return False


Sprite = tuple  # (premultiplied bgr float32 HxWx3, alpha float32 HxW)


@functools.lru_cache(maxsize=2048)
def text_sprite(text: str, size: int, color=(255, 255, 255), kind: str = "title",
                weight: str | None = None, glow: float = 0.0, glow_color=None, spacing: int = 0) -> Sprite:
    f = font(kind, size, weight)
    if spacing:
        widths = [f.getlength(ch) + spacing for ch in text]
        total = int(sum(widths) - spacing) if text else 1
        _, t, _, b = f.getbbox(text or " ")
        l = 0
        r = total
    else:
        l, t, r, b = f.getbbox(text or " ")
    pad = int(glow * 3) + 2
    w, h = max(1, r - l + 2 * pad), max(1, b - t + 2 * pad)
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    if spacing:
        x = pad
        for ch, cw in zip(text, widths):
            dr.text((x, pad - t), ch, font=f, fill=255)
            x += cw
    else:
        dr.text((pad - l, pad - t), text, font=f, fill=255)
    a = np.asarray(im, np.float32) / 255.0
    rgb = a[..., None] * np.array(color, np.float32)
    alpha = a
    if glow > 0:
        g = np.clip(cv2.GaussianBlur(a, (0, 0), glow) * 1.6, 0, 1)
        gc = np.array(glow_color or color, np.float32)
        rgb = rgb + (g * (1 - a) * 0.85)[..., None] * gc
        alpha = np.clip(a + g * (1 - a) * 0.85, 0, 1)
    return rgb.astype(np.float32), alpha.astype(np.float32)


def sprite_from_rgba(rgba: np.ndarray) -> Sprite:
    """PIL-style RGBA uint8 -> premultiplied BGR sprite."""
    a = rgba[..., 3].astype(np.float32) / 255.0
    bgr = rgba[..., 2::-1].astype(np.float32) * a[..., None]
    return bgr, a


def blit(dst: np.ndarray, sprite: Sprite, x: float, y: float, alpha: float = 1.0,
         anchor=(0.0, 0.0), additive: bool = False, scale: float = 1.0) -> None:
    rgb, a = sprite
    if alpha <= 0.003:
        return
    if scale != 1.0:
        nw, nh = max(1, int(a.shape[1] * scale)), max(1, int(a.shape[0] * scale))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    h, w = a.shape
    x = int(round(x - anchor[0] * w))
    y = int(round(y - anchor[1] * h))
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    sr = rgb[y0 - y:y1 - y, x0 - x:x1 - x]
    sa = a[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = dst[y0:y1, x0:x1].astype(np.float32)
    if additive:
        roi += sr * alpha
    else:
        roi = roi * (1.0 - sa[..., None] * alpha) + sr * alpha
    dst[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def sprite_size(sprite: Sprite) -> tuple[int, int]:
    return sprite[1].shape[1], sprite[1].shape[0]


# --------------------------------------------------------------------------- glow / bloom

def bloom_layer(light: np.ndarray, strength: float = 1.0, radius: float = 1.0) -> np.ndarray:
    """Soft multi-scale glow of an additive light layer (returns uint8, full res)."""
    h, w = light.shape[:2]
    s1 = cv2.resize(light, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    s2 = cv2.resize(s1, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(s1, (0, 0), 2.2 * radius)
    b2 = cv2.GaussianBlur(s2, (0, 0), 2.2 * radius)
    b2 = cv2.resize(b2, (w // 4, h // 4), interpolation=cv2.INTER_LINEAR)
    g = cv2.addWeighted(b1, 1.7 * strength, b2, 2.6 * strength, 0)
    g8 = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.resize(g8, (w, h), interpolation=cv2.INTER_LINEAR)


def glow_add(base: np.ndarray, light: np.ndarray, strength: float = 1.0, radius: float = 1.0) -> np.ndarray:
    out = cv2.add(base, light)
    return cv2.add(out, bloom_layer(light, strength, radius))


@functools.lru_cache(maxsize=8)
def _radial(size: int = 256, power: float = 2.0) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    return np.clip(np.exp(-(r ** power) * 4.0) - math.exp(-4.0), 0, 1).astype(np.float32)


@functools.lru_cache(maxsize=256)
def _glow_sprite(radius: int, power: float) -> np.ndarray:
    spr = cv2.resize(_radial(256, power), (2 * radius, 2 * radius), interpolation=cv2.INTER_LINEAR)
    s8 = np.clip(spr * 255, 0, 255).astype(np.uint8)
    return cv2.merge([s8, s8, s8])


def add_glow(layer: np.ndarray, center, radius: float, color, intensity: float = 1.0, power: float = 2.0) -> None:
    """Additive radial glow blob (uint8, native ops, cached sprites)."""
    if radius < 2 or intensity <= 0:
        return
    radius = max(2, int(round(radius / 3.0)) * 3)
    cx, cy = int(center[0]), int(center[1])
    H, W = layer.shape[:2]
    x0, y0, x1, y1 = cx - radius, cy - radius, cx + radius, cy + radius
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    spr = _glow_sprite(radius, power)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = 2 * radius - max(0, x1 - W), 2 * radius - max(0, y1 - H)
    k = intensity
    tmp = cv2.multiply(spr[sy0:sy1, sx0:sx1], (color[0] * k, color[1] * k, color[2] * k, 0.0), scale=1 / 255.0)
    roi = layer[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    cv2.add(roi, tmp, dst=roi)


def splat_add(layer: np.ndarray, pts: np.ndarray, cols: np.ndarray, scale: float = 0.5,
              blur: float = 1.0, gain: float = 4.0) -> None:
    """Accumulate many points additively (vectorised, only over their bounding box), soften, add to layer."""
    if len(pts) == 0:
        return
    H, W = layer.shape[:2]
    inb = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
    if not inb.any():
        return
    p = pts[inb]
    c = cols[inb]
    pad = int(6 * (blur + 1) / scale) + 4
    x0 = max(0, int(p[:, 0].min()) - pad)
    y0 = max(0, int(p[:, 1].min()) - pad)
    x1 = min(W, int(p[:, 0].max()) + pad + 1)
    y1 = min(H, int(p[:, 1].max()) + pad + 1)
    rw, rh = x1 - x0, y1 - y0
    w, h = max(1, int(rw * scale)), max(1, int(rh * scale))
    x = np.minimum(((p[:, 0] - x0) * scale).astype(np.int32), w - 1)
    y = np.minimum(((p[:, 1] - y0) * scale).astype(np.int32), h - 1)
    idx = y * w + x
    buf = np.empty((h, w, 3), np.float32)
    for ch in range(3):
        buf[..., ch] = np.bincount(idx, weights=c[:, ch], minlength=h * w).reshape(h, w)
    if blur > 0:
        buf = cv2.GaussianBlur(buf, (0, 0), blur)
    up = cv2.resize(cv2.convertScaleAbs(buf, alpha=gain), (rw, rh), interpolation=cv2.INTER_LINEAR)
    roi = layer[y0:y1, x0:x1]
    cv2.add(roi, up, dst=roi)


# --------------------------------------------------------------------------- particles

class Particles:
    """Vectorised additive particle system."""

    def __init__(self, cap: int = 5000, rng=None):
        self.cap = cap
        self.rng = rng or np.random.default_rng()
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.max = np.zeros(0, np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.size = np.zeros(0, np.float32)

    def __len__(self):
        return len(self.life)

    def clear(self):
        self.__init__(self.cap, self.rng)

    def emit(self, pos, n, speed=(40, 160), angle=0.0, spread=TAU, life=(0.4, 1.0),
             color=(255, 255, 255), size=(1.0, 2.5), vel=(0, 0), jitter=0.0):
        n = int(n)
        if n <= 0:
            return
        r = self.rng
        P = np.asarray(pos, np.float32).reshape(-1, 2)
        P = np.repeat(P, n, 0) if len(P) == 1 else P[r.integers(0, len(P), n)]
        if jitter:
            P = P + r.normal(0, jitter, (n, 2)).astype(np.float32)
        a = angle + r.uniform(-spread / 2, spread / 2, n)
        s = r.uniform(speed[0], speed[1], n)
        V = np.stack([np.cos(a) * s, np.sin(a) * s], 1).astype(np.float32) + np.asarray(vel, np.float32)
        L = r.uniform(life[0], life[1], n).astype(np.float32)
        C = np.asarray(color, np.float32)
        if C.ndim == 1:
            C = np.repeat(C[None], n, 0)
        elif len(C) != n:
            C = C[r.integers(0, len(C), n)]
        S = r.uniform(size[0], size[1], n).astype(np.float32)
        self.pos = np.concatenate([self.pos, P])[-self.cap:]
        self.vel = np.concatenate([self.vel, V])[-self.cap:]
        self.life = np.concatenate([self.life, L])[-self.cap:]
        self.max = np.concatenate([self.max, L])[-self.cap:]
        self.col = np.concatenate([self.col, C])[-self.cap:]
        self.size = np.concatenate([self.size, S])[-self.cap:]

    def add(self, pos, vel, life, col, size):
        """Append explicit per-particle arrays."""
        life = np.asarray(life, np.float32)
        for name, arr in (("pos", pos), ("vel", vel), ("life", life), ("max", life), ("col", col), ("size", size)):
            setattr(self, name, np.concatenate([getattr(self, name), np.asarray(arr, np.float32)])[-self.cap:])

    def update(self, dt, gravity=(0, 0), drag=0.0, turbulence=0.0, t=0.0):
        if not len(self):
            return
        self.vel += np.asarray(gravity, np.float32) * dt
        if turbulence:
            ph = self.pos * 0.012
            self.vel[:, 0] += np.sin(ph[:, 1] + t * 2.1) * turbulence * dt
            self.vel[:, 1] += np.cos(ph[:, 0] + t * 1.7) * turbulence * dt
        if drag:
            self.vel *= math.exp(-drag * dt)
        self.pos += self.vel * dt
        self.life -= dt
        alive = self.life > 0
        if not alive.all():
            for name in ("pos", "vel", "life", "max", "col", "size"):
                setattr(self, name, getattr(self, name)[alive])

    def frac(self):
        return np.clip(self.life / np.maximum(self.max, 1e-4), 0, 1)

    def render(self, layer, streak: float = 0.0, ramp: np.ndarray | None = None,
               scale: float = 0.5, blur: float = 0.9, gain: float = 4.0, intensity: float = 1.0):
        if not len(self):
            return
        f = self.frac()
        if ramp is not None:
            cols = ramp[(f * 255).astype(np.int32)] * (intensity * np.minimum(1.0, f * 3))[:, None]
        else:
            cols = self.col * (f * intensity)[:, None]
        if streak > 0:
            p0 = self.pos.astype(np.int32)
            p1 = (self.pos - self.vel * streak).astype(np.int32)
            for i in range(len(self)):
                c = cols[i]
                cv2.line(layer, (int(p0[i, 0]), int(p0[i, 1])), (int(p1[i, 0]), int(p1[i, 1])),
                         (float(c[0]), float(c[1]), float(c[2])), max(1, int(self.size[i])), cv2.LINE_AA)
        else:
            splat_add(layer, self.pos, cols * (self.size / 1.5)[:, None], scale=scale, blur=blur, gain=gain)


# --------------------------------------------------------------------------- lightning

def _bolt_points(p0, p1, rng, depth=6, rough=0.22):
    pts = np.array([p0, p1], np.float32)
    disp = float(np.linalg.norm(np.asarray(p1, np.float32) - np.asarray(p0, np.float32))) * rough
    for _ in range(depth):
        mids = (pts[:-1] + pts[1:]) * 0.5
        seg = pts[1:] - pts[:-1]
        nrm = np.stack([-seg[:, 1], seg[:, 0]], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6
        mids += nrm * rng.uniform(-disp, disp, (len(mids), 1)).astype(np.float32)
        out = np.empty((len(pts) + len(mids), 2), np.float32)
        out[0::2] = pts
        out[1::2] = mids
        pts = out
        disp *= 0.5
    return pts


def lightning(p0, p1, rng, depth=6, rough=0.22, branches=2):
    """Return [(points, weight), ...] for a forked bolt from p0 to p1."""
    p0 = np.asarray(p0, np.float32)
    p1 = np.asarray(p1, np.float32)
    main = _bolt_points(p0, p1, rng, depth, rough)
    paths = [(main, 1.0)]
    d = p1 - p0
    for _ in range(branches):
        if rng.random() < 0.75 and len(main) > 8:
            i = int(rng.integers(len(main) // 5, len(main) * 4 // 5))
            a = rng.uniform(-0.9, 0.9)
            ca, sa = math.cos(a), math.sin(a)
            v = np.array([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca], np.float32) * rng.uniform(0.18, 0.42)
            paths.append((_bolt_points(main[i], main[i] + v, rng, max(2, depth - 2), rough * 1.2), 0.45))
    return paths


def draw_lightning(layer, paths, color, width: float = 1.0, core=(255, 255, 255)):
    dim = scale_col(color, 0.45)
    for pts, w in paths:
        p = [pts.astype(np.int32).reshape(-1, 1, 2)]
        cv2.polylines(layer, p, False, dim, max(1, int(8 * width * w)), cv2.LINE_AA)
        cv2.polylines(layer, p, False, color, max(1, int(3.2 * width * w)), cv2.LINE_AA)
        cv2.polylines(layer, p, False, core, max(1, int(1.3 * width * w)), cv2.LINE_AA)


# --------------------------------------------------------------------------- misc drawing

def ray_to_edge(p, d, W, H):
    """Point where ray p + s*d (s>0) leaves the frame."""
    p = np.asarray(p, np.float32)
    d = np.asarray(d, np.float32)
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return p.copy()
    d = d / n
    ts = []
    for i, lim in ((0, W), (1, H)):
        if d[i] > 1e-6:
            ts.append((lim - p[i]) / d[i])
        elif d[i] < -1e-6:
            ts.append(-p[i] / d[i])
    s = max(0.0, min(ts)) if ts else 0.0
    return p + d * s


def ring_progress(img, center, r, frac, color, thickness=3, start=-90):
    if frac <= 0:
        return
    c = (int(center[0]), int(center[1]))
    cv2.ellipse(img, c, (int(r), int(r)), 0, start, start + 360 * min(1.0, frac), color, thickness, cv2.LINE_AA)


def neon_polyline(layer, pts, color, width=4, closed=False, core=True):
    if len(pts) < 2:
        return
    p = [np.asarray(pts, np.float32).astype(np.int32).reshape(-1, 1, 2)]
    cv2.polylines(layer, p, closed, scale_col(color, 0.5), max(1, int(width * 2.2)), cv2.LINE_AA)
    cv2.polylines(layer, p, closed, color, max(1, int(width)), cv2.LINE_AA)
    if core:
        cv2.polylines(layer, p, closed, mix_col(color, (255, 255, 255), 0.75), max(1, int(width * 0.35)), cv2.LINE_AA)


def darken(img, k: float):
    return cv2.convertScaleAbs(img, alpha=k, beta=0)


def tint(img, color, amount: float, base: float = 1.0):
    """Mix image toward a colour tint via a colour matrix (fast)."""
    c = np.array(color, np.float32) / 255.0
    lum = np.array([0.114, 0.587, 0.299], np.float32)
    M = np.eye(3, dtype=np.float32) * (1 - amount) + amount * np.outer(c, lum) * 1.6
    return cv2.transform(img, M * base)


def chroma_split(img, px: int):
    if px == 0:
        return img
    b, g, r = cv2.split(img)
    b = np.roll(b, px, axis=1)
    r = np.roll(r, -px, axis=1)
    return cv2.merge([b, g, r])


def shake(img, amount: float, rng):
    if amount < 0.5:
        return img
    dx, dy = rng.uniform(-amount, amount, 2)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


def vignette_mask(W, H, strength=0.55) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
    return (1 - strength * np.clip(r, 0, 1) ** 2.2).astype(np.float32)


def apply_mask_mul(img, m3):
    return (img.astype(np.float32) * m3).astype(np.uint8)


def rounded_rect_rgba(w, h, r, fill, outline=None, width=2, scale=2) -> np.ndarray:
    """Anti-aliased rounded rectangle as RGBA (supersampled)."""
    im = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w * scale - 1, h * scale - 1], r * scale, fill=fill,
                        outline=outline, width=width * scale if outline else 0)
    return np.asarray(im.resize((w, h), Image.LANCZOS))
