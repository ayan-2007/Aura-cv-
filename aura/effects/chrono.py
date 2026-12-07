"""CHRONO: a GPU ring buffer of the last ~1.6 s. Rainbow echoes of yourself, slit-scan, time ripples, frozen time bubbles."""
from __future__ import annotations

import math

import cv2
import moderngl
import numpy as np

from ..glcore import CAM, MASK
from ..inputs import to_gl
from .base import Effect

HW, HH = 640, 360
NRING = 48
NFREEZE = 4

CHRONO = CAM + MASK + """
uniform sampler2DArray u_hist;
uniform int u_head, u_n, u_filled, u_mode;
uniform float u_span;
uniform vec3 u_hand;        // xy (GL uv), present
uniform vec4 u_bub[4];      // xy, radius, alpha
uniform float u_bl[4];      // freeze layer
uniform int u_nb;
uniform float u_hue;
vec4 hist(vec2 uv, float delay) {
    float d = clamp(delay, 0.0, float(max(u_filled - 1, 0)));
    float i0 = floor(d);
    float f = d - i0;
    float n = float(u_n);
    float l0 = mod(float(u_head) - i0 + n * 4.0, n);
    float l1 = mod(float(u_head) - i0 - 1.0 + n * 4.0, n);
    vec2 t = vec2(uv.x, 1.0 - uv.y);
    vec4 a = texture(u_hist, vec3(t, l0)), b = texture(u_hist, vec3(t, l1));
    vec4 c = mix(a, b, f);
    return vec4(srgb2lin(c.bgr), c.a);
}
void main() {
    vec2 uv = v_uv;
    vec3 live = cam(uv);
    float m = maskAt(uv, 0.5);
    vec3 col;
    if (u_mode == 0) {
        // echoes: neon after-images of your past self, oldest first
        col = live * 0.42;
        for (int k = 5; k >= 1; k--) {
            float dl = u_span * float(k) / 5.0;
            vec4 h = hist(uv, dl);
            float ex = 1.0 / 640.0;
            vec4 hx = hist(uv + vec2(ex * 2.0, 0.0), dl), hy = hist(uv + vec2(0.0, ex * 3.5), dl);
            float edge = clamp(abs(hx.a - h.a) + abs(hy.a - h.a), 0.0, 1.0);
            vec3 tint = hsv2rgb(vec3(fract(u_hue + float(k) * 0.13), 0.8, 1.0));
            float fade = 1.0 - float(k) / 6.5;
            vec3 g = tint * (luma(h.rgb) * 1.4 + 0.12) * fade;
            col = mix(col, g, h.a * 0.7 * fade);
            col += tint * edge * 2.2 * fade;
        }
        col = mix(col, live * 1.05, m);
    } else if (u_mode == 1) {
        // slit-scan: time flows down the frame
        float d = (1.0 - uv.y) * u_span;
        col = hist(uv, d).rgb;
        col += vec3(0.25, 0.55, 1.0) * exp(-pow((uv.y - 0.995) / 0.004, 2.0)) * 2.0;
    } else {
        // time ripples spreading out from your hand
        vec2 c = u_hand.z > 0.5 ? u_hand.xy : vec2(0.5, 0.55);
        float r = length(asp(uv - c));
        float w = 0.5 + 0.5 * sin(r * 26.0 - u_time * 4.5);
        float d = u_span * w * smoothstep(0.03, 0.25, r);
        vec4 h = hist(uv, d);
        float dd = abs(cos(r * 26.0 - u_time * 4.5)) * smoothstep(0.03, 0.25, r);
        col = h.rgb;
        col += hsv2rgb(vec3(fract(u_hue + r * 0.8), 0.7, 1.0)) * pow(1.0 - dd, 24.0) * 0.35;
    }
    // frozen time bubbles
    for (int i = 0; i < 4; i++) {
        if (i >= u_nb) break;
        vec4 b = u_bub[i];
        vec2 p = asp(uv - b.xy);
        float r = length(p);
        if (r > b.z * 1.15) continue;
        float x = clamp(r / b.z, 0.0, 1.0);
        vec2 lens = b.xy + (uv - b.xy) * (0.72 + 0.28 * x * x);
        vec4 fz = texture(u_hist, vec3(lens.x, 1.0 - lens.y, u_bl[i]));
        vec3 frozen = srgb2lin(fz.bgr);
        frozen = mix(vec3(luma(frozen)), frozen, 0.55) * vec3(0.85, 0.95, 1.15) * 1.1;
        float inside = smoothstep(1.0, 0.97, x);
        float ang = atan(p.y, p.x);
        vec3 film = hsv2rgb(vec3(fract(ang / TAU + u_time * 0.1 + x * 0.6), 0.6, 1.0));
        float rim = exp(-pow((x - 0.985) / 0.03, 2.0));
        vec2 hl = p / b.z - vec2(-0.38, 0.42);
        float spec = exp(-dot(hl, hl) * 60.0);
        vec3 bc = mix(col, frozen, inside * b.w);
        bc += (film * pow(x, 6.0) * 0.6 * inside + vec3(0.8, 0.9, 1.0) * rim * 1.6 + vec3(1.0) * spec * 1.5) * b.w;
        col = bc;
    }
    f_color = vec4(col, 1.0);
}
"""


class Chrono(Effect):
    key = "chrono"
    title = "CHRONO"
    subtitle = "Bend time · rainbow echoes, slit-scan, ripples · pinch to freeze a moment"
    tagline = "Bend and freeze time"
    accent = (0.95, 0.5, 1.0)
    needs = ("seg", "hands")
    hints = (("MOVE", "leave echoes"), ("PINCH", "freeze bubble"), ("HAND", "ripple source"), ("V", "time mode"),
             ("C", "pop bubbles"))
    post = {"bloom": 0.9, "exposure": 1.0, "vig": 0.45, "ca": 0.7, "grain": 0.035, "thresh": 0.95}
    MODES = ["ECHOES", "SLIT-SCAN", "TIME RIPPLE"]

    def __init__(self, eng):
        super().__init__(eng)
        self.hist = self.ctx.texture_array((HW, HH, NRING + NFREEZE), 4, dtype="f1")
        self.hist.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hist.repeat_x = self.hist.repeat_y = False
        self.prog = self.gl.prog(CHRONO)
        self.head = -1
        self.filled = 0
        self.mode = 0
        self.bubbles: list = []
        self.next_freeze = 0
        self.last = None
        self.hue = 0.0
        from studio.gfx import Particles
        self.pops = Particles(1500, self.rng)

    def enter(self):
        self.filled = 0
        self.bubbles.clear()

    def on_key(self, k):
        if k == "v":
            self.mode = (self.mode + 1) % len(self.MODES)
            self.eng.toast("Time mode: " + self.MODES[self.mode])
        elif k == "c":
            for b in self.bubbles:
                b["life"] = min(b["life"], 0.25)
        else:
            return False
        return True

    def _layer(self, inp):
        f = cv2.resize(inp.frame, (HW, HH), interpolation=cv2.INTER_AREA)
        m = cv2.resize((inp.mask_np * 255).astype(np.uint8), (HW, HH), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(np.dstack([f, m]))

    def _write(self, layer, data):
        self.hist.write(data.tobytes(), viewport=(0, 0, layer, HW, HH, 1))

    def update(self, inp, dt, t):
        self.hue = (self.hue + dt * 0.05) % 1.0
        if inp.frame_new and inp.frame is not None:
            data = self._layer(inp)
            self.head = (self.head + 1) % NRING
            self._write(self.head, data)
            self.filled = min(NRING, self.filled + 1)
            self.last = data
        for h in inp.hands:
            held = [b for b in self.bubbles if b.get("held") == h.label]
            if h.pinch_down and self.last is not None and not held:
                layer = NRING + self.next_freeze
                self.next_freeze = (self.next_freeze + 1) % NFREEZE
                self.bubbles = [b for b in self.bubbles if b["layer"] != layer]
                self._write(layer, self.last)
                self.bubbles.append({"p": h.pinch_point.astype(np.float64).copy(), "r": 20.0, "layer": layer,
                                     "life": 9.0, "held": h.label, "v": np.zeros(2)})
                self.flash, self.flash_col = 0.12, (0.7, 0.85, 1.0)
            elif held:
                b = held[0]
                if h.pinching:
                    b["p"] += (h.pinch_point - b["p"]) * (1 - math.exp(-dt * 18))
                    b["r"] = min(190.0, b["r"] + dt * 150)
                else:
                    b["held"] = None
                    b["v"] = h.vel[8] * 0.4
        labels = {h.label for h in inp.hands}
        for b in self.bubbles:
            if b.get("held") is not None and b["held"] not in labels:
                b["held"] = None
            if b.get("held") is None:
                b["v"] = b["v"] * math.exp(-dt * 1.5) + np.array([0.0, -12.0]) * dt
                b["p"] = b["p"] + b["v"] * dt
                b["life"] -= dt
        alive = []
        for b in self.bubbles:
            if b["life"] <= 0:
                ang = self.rng.uniform(0, math.tau, 60)
                pts = b["p"] + np.stack([np.cos(ang), np.sin(ang)], 1) * b["r"]
                self.pops.emit(pts, 60, speed=(30, 160), life=(0.25, 0.6), color=[(2.2, 2.6, 3.0), (3, 2, 3)],
                               size=(1.0, 2.0))
            else:
                alive.append(b)
        self.bubbles = alive[-NFREEZE:]
        self.pops.update(dt, gravity=(0, 300), drag=1.0)

    def render(self, scene, inp, dt, t):
        gl = self.gl
        gl.blend(None)
        bub = np.zeros((4, 4), np.float32)
        bl = np.zeros(4, np.float32)
        for i, b in enumerate(self.bubbles[:4]):
            g = to_gl(b["p"])
            grow = min(1.0, b["life"] / 0.25)
            bub[i] = (g[0], g[1], b["r"] / 720.0 * (0.4 + 0.6 * grow), min(1.0, grow))
            bl[i] = b["layer"]
        hand = (0.0, 0.0, 0.0)
        if inp.hands:
            g = to_gl(inp.hands[0].lm[8])
            hand = (g[0], g[1], 1.0)
        gl.run(self.prog, scene, self.textures(inp, u_hist=self.hist), u_head=max(self.head, 0), u_n=NRING, u_filled=self.filled,
               u_mode=self.mode, u_span=float(NRING - 2), u_hand=hand, u_bub=bub, u_bl=bl,
               u_nb=len(self.bubbles[:4]), u_hue=self.hue)
        self.eng.sparks.draw(scene.fbo, self.pops, streak=0.01)

    def draw_ui(self, ui, t):
        ui.text(self.MODES[self.mode], 1252, 664, 13, color=self.accent, anchor=(1, 1), weight="Bold", spacing=3,
                alpha=0.85)
