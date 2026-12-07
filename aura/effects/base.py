from __future__ import annotations

import math

import numpy as np

from ..glcore import CAM, MASK

BG = CAM + """
uniform float u_dim, u_sat;
uniform vec3 u_tint;
void main() {
    vec3 c = cam(v_uv);
    c = mix(vec3(luma(c)), c, u_sat) * u_tint * u_dim;
    f_color = vec4(c, 1.0);
}
"""


class Effect:
    key = "base"
    title = "EFFECT"
    subtitle = ""
    tagline = ""
    accent = (1.0, 1.0, 1.0)      # linear-ish RGB 0..1 for UI
    needs: tuple = ("hands",)
    hints: tuple = ()
    post = {"bloom": 1.0, "exposure": 1.0, "vig": 0.35, "ca": 0.6, "grain": 0.035, "thresh": 0.85}

    def __init__(self, eng):
        self.eng = eng
        self.gl = eng.gl
        self.ctx = eng.gl.ctx
        self.rng = np.random.default_rng()
        self.flash = 0.0
        self.flash_col = (1.0, 1.0, 1.0)
        self.shake = 0.0
        self._bg = self.gl.prog(BG)

    # ----------------------------------------------------------------- hooks
    def enter(self):
        pass

    def on_key(self, k) -> bool:
        return False

    def update(self, inp, dt, t):
        pass

    def render(self, scene, inp, dt, t):
        self.draw_bg(scene, inp)

    def draw_ui(self, ui, t):
        pass

    # ----------------------------------------------------------------- helpers
    def draw_bg(self, scene, inp, dim=1.0, sat=1.0, tint=(1.0, 1.0, 1.0)):
        self.gl.blend(None)
        self.gl.run(self._bg, scene, {"u_cam": inp.cam_tex}, u_dim=dim, u_sat=sat, u_tint=tuple(tint))

    def textures(self, inp, **extra):
        d = {"u_cam": inp.cam_tex, "u_mask": inp.mask_tex}
        d.update(extra)
        return d

    def post_params(self, dt):
        p = dict(self.post)
        p["flash"] = self.flash
        p["flash_col"] = self.flash_col
        sx = sy = 0.0
        if self.shake > 0.3:
            sx, sy = self.rng.uniform(-1, 1, 2) * self.shake / 720.0
        p["shake"] = (float(sx), float(sy))
        self.flash *= math.exp(-dt * 7.0)
        self.shake *= math.exp(-dt * 9.0)
        return p

    def hand_points(self, inp, idx=(8,), max_n=10):
        """[(gl_x, gl_y, gl_vx, gl_vy)] for chosen landmarks of all hands, padded array + count."""
        from ..inputs import to_gl, vel_gl
        arr = np.zeros((max_n, 4), np.float32)
        n = 0
        for h in inp.hands:
            for i in idx:
                if n >= max_n:
                    break
                arr[n, 0:2] = to_gl(h.lm[i])
                arr[n, 2:4] = vel_gl(h.vel[i])
                n += 1
        return arr, n
