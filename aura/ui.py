"""GPU UI: SDF rounded rects / rings / glows + text textures, the HUD and the hand-driven effect menu."""
from __future__ import annotations

import math
import time

import moderngl
import numpy as np

from studio import gfx

DWELL_TILE = 0.75
DWELL_BTN = 0.75

UI_VERT = """
#version 330
in vec2 in_corner;
uniform vec4 u_rect;
uniform vec2 u_vres;
out vec2 v_local;
void main() {
    vec2 p = u_rect.xy + in_corner * u_rect.zw;
    v_local = in_corner * u_rect.zw;
    gl_Position = vec4(p.x / u_vres.x * 2.0 - 1.0, 1.0 - p.y / u_vres.y * 2.0, 0.0, 1.0);
}
"""

UI_FRAG = """
#version 330
in vec2 v_local;
out vec4 f_color;
uniform vec4 u_rect;
uniform int u_kind;
uniform vec4 u_fill;
uniform vec4 u_border;
uniform float u_radius, u_bw, u_frac, u_px, u_alpha;
uniform sampler2D u_tex;
float sdRoundBox(vec2 p, vec2 b, float r) { vec2 q = abs(p) - b + r; return length(max(q, 0.)) + min(max(q.x, q.y), 0.) - r; }
void main() {
    vec2 sz = u_rect.zw;
    vec2 p = v_local - sz * 0.5;
    float aa = u_px;
    vec4 c = vec4(0.);
    if (u_kind == 0) {
        float d = sdRoundBox(p, sz * 0.5 - aa, u_radius);
        float fa = 1. - smoothstep(-aa, aa, d);
        c = vec4(u_fill.rgb, 1.) * u_fill.a * fa;
        if (u_bw > 0.) {
            float ba = 1. - smoothstep(-aa, aa, abs(d + u_bw * 0.5) - u_bw * 0.5);
            c = c * (1. - ba * u_border.a) + vec4(u_border.rgb, 1.) * u_border.a * ba;
        }
    } else if (u_kind == 1) {
        float r = length(p);
        float R = sz.x * 0.5 - u_bw * 0.5 - aa;
        float ring = 1. - smoothstep(-aa, aa, abs(r - R) - u_bw * 0.5);
        float ang = atan(p.x, -p.y);
        float f = (ang < 0. ? ang + 6.2831853 : ang) / 6.2831853;
        ring *= step(f, u_frac);
        c = vec4(u_fill.rgb, 1.) * u_fill.a * ring;
    } else if (u_kind == 2) {
        c = texture(u_tex, v_local / sz) * vec4(u_fill.rgb, 1.) * u_fill.a;
    } else if (u_kind == 3) {
        float r = length(p) / (sz.x * 0.5);
        float g = exp(-r * r * 4.0) * (1. - smoothstep(0.9, 1.0, r));
        c = vec4(u_fill.rgb * g * u_fill.a, 0.);
    }
    f_color = c * u_alpha;
}
"""

BACKDROP = """
uniform sampler2D u_blur;
uniform float u_dim;
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0., 1.); }
void main() {
    vec3 c = pow(aces(texture(u_blur, v_uv).rgb * 1.6), vec3(1. / 2.2));
    f_color = vec4(c * u_dim, 1.0);
}
"""


def rgb(c, a=1.0):
    return (c[0], c[1], c[2], a)


def _ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


class UI:
    def __init__(self, gl, eng):
        self.gl = gl
        self.eng = eng
        ctx = gl.ctx
        self.prog = ctx.program(vertex_shader=UI_VERT, fragment_shader=UI_FRAG)
        q = np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4")
        self.vao = ctx.vertex_array(self.prog, [(ctx.buffer(q.tobytes()), "2f", "in_corner")])
        self.backdrop = gl.prog(BACKDROP)
        self.scale = 1.0          # screen px per virtual px
        self._tex: dict = {}
        self.prog["u_vres"].value = (1280.0, 720.0)

    # ------------------------------------------------------------------ primitives
    def _draw(self, kind, x, y, w, h, fill=(1, 1, 1, 1), border=(0, 0, 0, 0), radius=0.0, bw=0.0, frac=1.0,
              alpha=1.0, tex=None):
        p = self.prog
        p["u_rect"].value = (float(x), float(y), float(w), float(h))
        p["u_kind"].value = kind
        p["u_fill"].value = tuple(float(v) for v in fill)
        p["u_border"].value = tuple(float(v) for v in border)
        p["u_radius"].value = float(radius)
        p["u_bw"].value = float(bw)
        p["u_frac"].value = float(frac)
        p["u_px"].value = 1.0 / max(self.scale, 1e-3)
        p["u_alpha"].value = float(alpha)
        if tex is not None:
            tex.use(0)
            p["u_tex"].value = 0
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4)

    def rect(self, x, y, w, h, fill, radius=0.0, border=None, bw=0.0, alpha=1.0):
        self._draw(0, x, y, w, h, fill, border or (0, 0, 0, 0), radius, bw if border else 0.0, alpha=alpha)

    def ring(self, cx, cy, r, thickness, frac, color, alpha=1.0):
        if frac <= 0:
            return
        self._draw(1, cx - r, cy - r, 2 * r, 2 * r, color, bw=thickness, frac=frac, alpha=alpha)

    def glow(self, cx, cy, r, color, alpha=1.0):
        self._draw(3, cx - r, cy - r, 2 * r, 2 * r, color, alpha=alpha)

    def _text_tex(self, text, size, kind, weight, spacing, glow, glow_col):
        px = max(6, int(round(size * self.scale)))
        key = (text, px, kind, weight, spacing, glow, glow_col)
        t = self._tex.get(key)
        if t is None:
            spr = gfx.text_sprite(text, px, (255, 255, 255), kind, weight,
                                  glow=glow * self.scale, glow_color=glow_col, spacing=int(spacing * self.scale))
            rgbp, a = spr
            data = np.dstack([rgbp[..., 0], rgbp[..., 1], rgbp[..., 2], a * 255.0])
            data = np.clip(data, 0, 255).astype(np.uint8)
            h, w = a.shape
            t = self.gl.ctx.texture((w, h), 4, data.tobytes())
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            if len(self._tex) > 600:
                for k in list(self._tex)[:200]:
                    self._tex.pop(k).release()
            self._tex[key] = t
        return t

    def text(self, text, x, y, size, color=(1, 1, 1), anchor=(0.0, 0.0), alpha=1.0, kind="title", weight=None,
             spacing=0, glow=0.0, glow_col=None, scale=1.0):
        if not text or alpha <= 0.003:
            return 0, 0
        t = self._text_tex(text, size, kind, weight, spacing, glow, glow_col)
        w = t.size[0] / self.scale * scale
        h = t.size[1] / self.scale * scale
        self._draw(2, x - anchor[0] * w, y - anchor[1] * h, w, h, rgb(color), alpha=alpha, tex=t)
        return w, h

    def text_size(self, text, size, kind="title", weight=None, spacing=0):
        t = self._text_tex(text, size, kind, weight, spacing, 0.0, None)
        return t.size[0] / self.scale, t.size[1] / self.scale

    def begin(self, fbo, scale):
        self.scale = scale
        fbo.use()
        self.gl.blend("premul")


class HUD:
    def __init__(self, eng, ui: UI):
        self.eng = eng
        self.ui = ui
        self.toasts: list[list] = []
        self.visible = True
        self.menu_open = False
        self.menu_t = 0.0
        self.dwell: dict[int, float] = {}
        self.btn = (1222.0, 52.0)
        self.btn_r = 25.0
        self.btn_dwell = 0.0
        self.cool = 0.0
        n = len(eng.effects)
        cols = 4
        tw, th, gx, gy = 272.0, 158.0, 22.0, 22.0
        rows = math.ceil(n / cols)
        x0 = (1280 - (cols * tw + (cols - 1) * gx)) / 2
        y0 = 205.0
        self.rects = [(x0 + (i % cols) * (tw + gx), y0 + (i // cols) * (th + gy), tw, th) for i in range(n)]

    def toast(self, msg):
        self.toasts.append([msg, time.perf_counter()])
        self.toasts = self.toasts[-3:]

    def open_menu(self, t):
        self.menu_open = True
        self.menu_t = t
        self.dwell.clear()

    # ------------------------------------------------------------------ pieces
    def _title(self, fx, age):
        ui = self.ui
        e = _ease(age / 0.6)
        x = 34 - (1 - e) * 30
        ui.rect(x, 33, 4, 50, rgb(fx.accent), radius=2, alpha=e)
        ui.text(fx.title, x + 16, 28, 30, anchor=(0, 0), weight="Bold", spacing=3, alpha=e)
        ui.text(fx.subtitle, x + 17, 66, 16, color=(0.82, 0.84, 0.9), kind="body", alpha=e * 0.95)

    def _title_card(self, fx, age):
        if age > 1.8:
            return
        ui = self.ui
        env = min(_ease(age / 0.3), 1.0 - max(0.0, (age - 1.2) / 0.6))
        if env <= 0:
            return
        cx, cy = 640, 330
        sp = 14 + 10 * (1 - _ease(age / 1.4))
        ui.glow(cx, cy, 420, rgb(fx.accent, 0.10 * env))
        ui.text(fx.title, cx, cy, 84, anchor=(0.5, 0.5), weight="Bold", spacing=sp, alpha=env, glow=10,
                glow_col=tuple(int(c * 255) for c in fx.accent))
        L = 300 * _ease(age / 0.7)
        ui.rect(cx - L - 22, cy + 62, L, 2, rgb(fx.accent), alpha=env)
        ui.rect(cx + 22, cy + 62, L, 2, rgb(fx.accent), alpha=env)
        ui.rect(cx - 4, cy + 59, 8, 8, rgb(fx.accent), radius=4, alpha=env)
        ui.text(fx.subtitle, cx, cy + 84, 21, color=(0.92, 0.93, 0.97), kind="body", anchor=(0.5, 0), alpha=env)

    def _hints(self, fx):
        ui = self.ui
        x, y, h = 30.0, 720 - 26 - 32, 32.0
        for k, v in fx.hints:
            wk, _ = ui.text_size(k, 13, "title", "Bold")
            wv, _ = ui.text_size(v, 14, "body")
            w = 14 + wk + 8 + wv + 14
            ui.rect(x, y, w, h, (0.03, 0.035, 0.05, 0.62), radius=16, border=(1, 1, 1, 0.12), bw=1)
            ui.text(k, x + 14, y + h / 2, 13, color=fx.accent, anchor=(0, 0.5), weight="Bold")
            ui.text(v, x + 14 + wk + 8, y + h / 2, 14, color=(0.9, 0.9, 0.94), anchor=(0, 0.5), kind="body")
            x += w + 8

    def _stats(self, idx, n, fps, rec_t):
        ui = self.ui
        ui.text(f"{idx + 1}/{n}   {fps:4.0f} FPS", 1252, 694, 13, color=(0.7, 0.72, 0.78), anchor=(1, 1), kind="mono")
        if rec_t is not None:
            if int(time.perf_counter() * 2) % 2 == 0:
                ui.rect(1062, 44, 14, 14, (1, 0.15, 0.2, 1), radius=7)
            mm, ss = divmod(int(rec_t), 60)
            ui.text(f"REC {mm:02d}:{ss:02d}", 1084, 51, 15, anchor=(0, 0.5), kind="monob")

    def _toasts(self, now):
        ui = self.ui
        y = 720 - 78
        for msg, t0 in reversed(self.toasts):
            age = now - t0
            if age > 2.6:
                continue
            a = min(_ease(age / 0.2), 1.0 - max(0.0, (age - 2.0) / 0.6))
            w, h = ui.text_size(msg, 17, "semi")
            yy = y - (1 - _ease(age / 0.25)) * -14
            ui.rect(640 - w / 2 - 18, yy - h - 10, w + 36, h + 14, (0.04, 0.045, 0.06, 0.82), radius=(h + 14) / 2,
                    border=(1, 1, 1, 0.16), bw=1, alpha=a)
            ui.text(msg, 640, yy - h / 2 - 3, 17, anchor=(0.5, 0.5), kind="semi", alpha=a)
            y -= h + 22
        self.toasts = [x for x in self.toasts if now - x[1] < 2.6]

    def _button(self, dt, hands, click):
        ui = self.ui
        bx, by = self.btn
        r = self.btn_r
        self.cool = max(0.0, self.cool - dt)
        hover = any((h.index_tip[0] - bx) ** 2 + (h.index_tip[1] - by) ** 2 < (r * 1.9) ** 2 for h in hands)
        self.btn_dwell = self.btn_dwell + dt if (hover and self.cool <= 0) else max(0.0, self.btn_dwell - dt * 2)
        toggled = click is not None and (click[0] - bx) ** 2 + (click[1] - by) ** 2 < (r * 1.6) ** 2
        if self.btn_dwell >= DWELL_BTN:
            toggled = True
            self.btn_dwell = 0.0
        ui.rect(bx - r, by - r, 2 * r, 2 * r, (0.02, 0.02, 0.03, 0.55), radius=r, border=(1, 1, 1, 0.9 if hover else 0.6),
                bw=2)
        if self.menu_open:
            ui.text("X", bx, by, 20, anchor=(0.5, 0.5), weight="Bold")
        else:
            for dy in (-7, 0, 7):
                ui.rect(bx - 10, by + dy - 1.25, 20, 2.5, (1, 1, 1, 0.95), radius=1.25)
        if self.btn_dwell > 0:
            ui.ring(bx, by, r + 7, 3, self.btn_dwell / DWELL_BTN, (1, 1, 1, 1))
        ui.text("CLOSE" if self.menu_open else "MENU", bx, by + r + 8, 11, color=(0.85, 0.85, 0.9), anchor=(0.5, 0),
                weight="Bold", spacing=2)
        if toggled:
            self.cool = 1.0
        return toggled

    def _menu(self, t, dt, hands, click, current):
        ui = self.ui
        eng = self.eng
        age = t - self.menu_t
        e = _ease(age / 0.35)
        ui.text("CHOOSE YOUR POWER", 640, 96 - (1 - e) * 20, 44, anchor=(0.5, 0.5), weight="Bold", spacing=10,
                alpha=e, glow=6, glow_col=(120, 170, 255))
        ui.text("point and hold on a tile   ·   or press 1-8   ·   or click", 640, 146, 17, color=(0.78, 0.8, 0.88),
                anchor=(0.5, 0.5), kind="body", alpha=e)
        tips = [h.index_tip for h in hands]
        hovered = set()
        for p in tips + ([click] if click else []):
            for i, (x, y, w, h) in enumerate(self.rects):
                if x <= p[0] <= x + w and y <= p[1] <= y + h:
                    hovered.add(i)
        chosen = None
        for i in range(len(self.rects)):
            if i in hovered and any(True for p in tips if self._inside(p, self.rects[i])):
                self.dwell[i] = self.dwell.get(i, 0.0) + dt
                if self.dwell[i] >= DWELL_TILE and age > 0.4:
                    chosen = i
            else:
                self.dwell[i] = 0.0
        if click is not None:
            for i, r in enumerate(self.rects):
                if self._inside(click, r):
                    chosen = i
        for i, (x, y, w, h) in enumerate(self.rects):
            fx = eng.effects[i]
            ei = _ease((age - i * 0.04) / 0.35)
            if ei <= 0:
                continue
            hov = i in hovered
            grow = 6 if hov else 0
            xx, yy, ww, hh = x - grow, y - grow + (1 - ei) * 40, w + 2 * grow, h + 2 * grow
            if hov:
                ui.glow(xx + ww / 2, yy + hh / 2, ww * 0.75, rgb(fx.accent, 0.35), alpha=ei)
            ui.rect(xx, yy, ww, hh, (0.05, 0.055, 0.08, 0.80 if hov else 0.68), radius=18,
                    border=rgb(fx.accent, 1.0 if (hov or i == current) else 0.45), bw=2.5 if hov else 1.5, alpha=ei)
            ui.text(f"{i + 1:02d}", xx + 20, yy + 18, 17, color=fx.accent, kind="monob", alpha=ei)
            if i == current:
                ui.text("ACTIVE", xx + ww - 20, yy + 20, 11, color=(1, 1, 1), anchor=(1, 0), weight="Bold",
                        spacing=2, alpha=ei * 0.8)
            ui.text(fx.title, xx + 20, yy + 52, 25, weight="Bold", spacing=1, alpha=ei)
            ui.text(fx.tagline, xx + 20, yy + 92, 15, color=(0.75, 0.77, 0.84), kind="body", alpha=ei)
            ui.rect(xx + 20, yy + hh - 26, 46, 3, rgb(fx.accent), radius=1.5, alpha=ei)
            d = self.dwell.get(i, 0.0)
            if d > 0:
                ui.rect(xx + 20, yy + hh - 26, (ww - 40) * min(1.0, d / DWELL_TILE), 3, rgb(fx.accent, 1.0),
                        radius=1.5)
        for p in tips:
            ui.glow(p[0], p[1], 46, (0.5, 0.75, 1.0, 0.9))
            ui.ring(p[0], p[1], 11, 2.5, 1.0, (1, 1, 1, 1))
        return chosen

    @staticmethod
    def _inside(p, r):
        x, y, w, h = r
        return x <= p[0] <= x + w and y <= p[1] <= y + h

    # ------------------------------------------------------------------ entry
    def draw(self, fx, idx, n, hands, dt, t, fps, rec_t, switch_age, click):
        action = (None, None)
        now = time.perf_counter()
        if self.menu_open:
            chosen = self._menu(t, dt, hands, click, idx)
            if chosen is not None:
                self.menu_open = False
                self.cool = 1.2
                action = ("select", chosen)
                click = None
        elif self.visible:
            self._title(fx, switch_age)
            self._hints(fx)
            self._title_card(fx, switch_age)
            self._stats(idx, n, fps, rec_t)
            fx.draw_ui(self.ui, t)
        if self.visible or self.menu_open:
            if self._button(dt, hands, click):
                action = ("menu", None)
        self._toasts(now)
        return action
