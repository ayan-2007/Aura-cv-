"""CYBER FACE: neon face mesh, laser eyes when you raise your brows, dragon breath when you open your mouth."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import gfx
from .base import Mode

try:
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as _FC

    def _pairs(conns):
        return np.array([[c.start, c.end] for c in conns], np.int32)

    TESS = _pairs(_FC.FACE_LANDMARKS_TESSELATION)
    CONTOURS = _pairs(_FC.FACE_LANDMARKS_CONTOURS)
except Exception:  # pragma: no cover - mediapipe missing (selftest)
    TESS = np.zeros((0, 2), np.int32)
    CONTOURS = np.zeros((0, 2), np.int32)

FIRE = gfx.ramp_lut([(0.0, (0, 0, 0)), (0.15, (10, 20, 120)), (0.4, (0, 90, 255)),
                     (0.7, (40, 200, 255)), (1.0, (220, 250, 255))])


class CyberFace(Mode):
    key = "face"
    title = "CYBER FACE"
    subtitle = "Raise your eyebrows · open your mouth · smile"
    tagline = "Laser eyes & dragon breath"
    needs = ("face",)
    accent = (255, 150, 40)
    hints = (("RAISE BROWS", "laser eyes"), ("OPEN MOUTH", "dragon breath"), ("SMILE", "sparkles"),
             ("L", "laser lock"), ("W", "mesh"))

    def __init__(self, app):
        super().__init__(app)
        self.fire = gfx.Particles(2500, self.rng)
        self.sparks = gfx.Particles(2000, self.rng)
        self.laser = 0.0
        self.lock = False
        self.mesh = True
        self.shake = 0.0
        self.lost_t = 0.0

    def on_key(self, k):
        if k == ord("l"):
            self.lock = not self.lock
            self.app.toast("Laser lock " + ("ON" if self.lock else "OFF"))
        elif k == ord("w"):
            self.mesh = not self.mesh
        else:
            return False
        return True

    @staticmethod
    def _head_dir(lm):
        left, right = lm[234], lm[454]
        top, chin = lm[10], lm[152]
        fw = float(np.linalg.norm(right - left)) + 1e-6
        fh = float(np.linalg.norm(chin - top)) + 1e-6
        mid = (left + right) * 0.5
        yaw = float((lm[1][0] - mid[0]) / fw)
        pitch = float((lm[1][1] - (top[1] + chin[1]) * 0.5) / fh) - 0.12
        return np.array([yaw * 3.2, pitch * 3.2], np.float32)

    def _meters(self, out, f, t):
        x, y = self.W - 210, self.H // 2 - 70
        items = [("BROW", max(f.b("browInnerUp"), (f.b("browOuterUpLeft") + f.b("browOuterUpRight")) / 2)),
                 ("JAW", f.b("jawOpen")),
                 ("SMILE", (f.b("mouthSmileLeft") + f.b("mouthSmileRight")) / 2),
                 ("BLINK", (f.b("eyeBlinkLeft") + f.b("eyeBlinkRight")) / 2)]
        for i, (name, v) in enumerate(items):
            yy = y + i * 36
            gfx.blit(out, gfx.text_sprite(name, 13, (200, 200, 200), "monob"), x, yy)
            cv2.rectangle(out, (x + 62, yy + 4), (x + 182, yy + 14), (60, 60, 60), 1)
            cv2.rectangle(out, (x + 63, yy + 5), (x + 63 + int(118 * min(1, v)), yy + 13), self.accent, -1)

    def render(self, frame, d, dt, t):
        f = d.face
        light = np.zeros_like(frame)
        base = cv2.convertScaleAbs(frame, alpha=0.78)
        W, H = self.W, self.H

        if f is not None:
            self.lost_t = 0.0
            lm = f.lm
            ip = lm.astype(np.int32)
            # ---- mesh with a scanning band
            if self.mesh and len(TESS):
                segs = ip[TESS]
                cv2.polylines(light, segs, False, gfx.scale_col(self.accent, 0.28), 1, cv2.LINE_AA)
                top, bot = lm[:, 1].min(), lm[:, 1].max()
                band = top + (bot - top) * ((t * 0.6) % 1.2 - 0.1)
                my = (lm[TESS[:, 0], 1] + lm[TESS[:, 1], 1]) * 0.5
                sel = np.abs(my - band) < (bot - top) * 0.06
                if sel.any():
                    cv2.polylines(light, segs[sel], False, gfx.mix_col(self.accent, (255, 255, 255), 0.5), 1,
                                  cv2.LINE_AA)
                cv2.polylines(light, ip[CONTOURS], False, self.accent, 2, cv2.LINE_AA)

            brow = max(f.b("browInnerUp"), (f.b("browOuterUpLeft") + f.b("browOuterUpRight")) / 2)
            jaw = f.b("jawOpen")
            smile = (f.b("mouthSmileLeft") + f.b("mouthSmileRight")) / 2
            dirv = self._head_dir(lm)
            eyes = [lm[468], lm[473]] if len(lm) > 473 else [lm[33], lm[263]]
            eye_d = float(np.linalg.norm(eyes[1] - eyes[0]))

            # ---- laser eyes
            target = 1.0 if (brow > 0.42 or self.lock) else 0.0
            self.laser += (target - self.laser) * min(1.0, dt * 12)
            eye_col = gfx.mix_col(self.accent, (40, 40, 255), self.laser)
            for e in eyes:
                gfx.add_glow(light, e, eye_d * (0.16 + 0.22 * self.laser), eye_col, 0.6 + 0.35 * self.laser)
            if self.laser > 0.04:
                L = self.laser
                mag = float(np.linalg.norm(dirv))
                if mag > 0.12:
                    for e in eyes:
                        end = gfx.ray_to_edge(e, dirv, W, H)
                        jitter = 1 + 0.15 * math.sin(t * 60)
                        p = [np.array([e, end], np.int32).reshape(-1, 1, 2)]
                        cv2.polylines(light, p, False, (0, 0, int(120 * L)), int(eye_d * 0.32 * L * jitter) + 2,
                                      cv2.LINE_AA)
                        cv2.polylines(light, p, False, (30, 30, int(255 * L)), int(eye_d * 0.13 * L * jitter) + 1,
                                      cv2.LINE_AA)
                        cv2.polylines(light, p, False, (int(200 * L), int(230 * L), int(255 * L)),
                                      max(1, int(eye_d * 0.045 * L)), cv2.LINE_AA)
                        if L > 0.5:
                            self.sparks.emit(end, 10, speed=(100, 500), life=(0.15, 0.5),
                                             color=[(80, 160, 255), (200, 240, 255), (30, 30, 255)], size=(1.5, 3))
                            gfx.add_glow(light, end, 60, (40, 60, 255), 0.9 * L)
                flare = max(0.0, 1.0 - mag / 0.35) * L
                if flare > 0.02:
                    for e in eyes:
                        gfx.add_glow(light, e, eye_d * 0.7, (40, 40, 255), 0.45 * flare)
                        cv2.line(light, (int(e[0] - eye_d * 2.5), int(e[1])), (int(e[0] + eye_d * 2.5), int(e[1])),
                                 (int(90 * flare), int(90 * flare), int(255 * flare)), 2, cv2.LINE_AA)
                self.shake = max(self.shake, 3.5 * L)

            # ---- dragon breath
            if jaw > 0.28:
                k = min(1.0, (jaw - 0.28) / 0.45)
                mouth = (lm[13] + lm[14]) * 0.5
                fd = dirv.copy()
                fd[1] += 0.55
                fd /= float(np.linalg.norm(fd)) + 1e-6
                ang = math.atan2(fd[1], fd[0])
                self.fire.emit(mouth, int(170 * k * dt * 4), speed=(260, 620), angle=ang, spread=0.5,
                               life=(0.45, 1.0), size=(2.0, 4.0), jitter=eye_d * 0.12)
                gfx.add_glow(light, mouth, eye_d * 0.7 * k, (40, 160, 255), 0.6)

            # ---- smile sparkles
            if smile > 0.45:
                oval = lm[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
                           377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
                self.sparks.emit(oval, int(5 + 10 * smile), speed=(10, 60), life=(0.5, 1.2),
                                 color=[(255, 255, 255), (120, 230, 255), (255, 180, 255)], size=(1.5, 3.5),
                                 jitter=12, vel=(0, -30))
            self._meters_face = f
        else:
            self.lost_t += dt
            self.laser *= 0.9

        self.fire.update(dt, gravity=(0, -520), drag=1.6, turbulence=260, t=t)
        self.fire.render(light, ramp=FIRE, scale=0.25, blur=1.8, gain=1.25, intensity=1.0)
        self.sparks.update(dt, gravity=(0, 120), drag=1.0)
        self.sparks.render(light, gain=5.0)

        out = gfx.glow_add(base, light, 0.9)
        if f is not None:
            self._meters(out, f, t)
        elif self.lost_t > 0.5:
            a = 0.6 + 0.4 * math.sin(t * 4)
            gfx.blit(out, gfx.text_sprite("LOOK AT THE CAMERA", 34, (255, 255, 255), "title", "SemiBold",
                                          glow=4, glow_color=self.accent, spacing=3), W // 2, H // 2,
                     anchor=(0.5, 0.5), alpha=a)
        if self.shake > 0.5:
            out = gfx.shake(out, self.shake, self.rng)
            self.shake *= math.exp(-dt * 12)
        return out
