"""Headless self-test: renders every mode with synthetic hands / face / body mask and writes a contact sheet."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from . import gfx
from .hud import HUD
from .modes import MODES
from .tracking import ROOT, Face, FrameData, Hand

# open right hand, wrist at origin, fingers pointing up (units ~ palm length)
OPEN = np.array([
    [0, 0], [-0.35, -0.15], [-0.6, -0.35], [-0.8, -0.55], [-0.95, -0.72],
    [-0.3, -0.9], [-0.38, -1.3], [-0.42, -1.55], [-0.45, -1.8],
    [0, -0.95], [0, -1.4], [0, -1.68], [0, -1.95],
    [0.27, -0.88], [0.33, -1.28], [0.37, -1.52], [0.4, -1.75],
    [0.5, -0.75], [0.62, -1.05], [0.7, -1.25], [0.76, -1.45]], np.float32)
POINT = OPEN.copy()
POINT[[10, 11, 12]] = [[0.0, -1.15], [0.03, -0.9], [0.04, -0.75]]
POINT[[14, 15, 16]] = [[0.3, -1.08], [0.32, -0.86], [0.33, -0.72]]
POINT[[18, 19, 20]] = [[0.58, -0.95], [0.58, -0.8], [0.56, -0.68]]
POINT[[3, 4]] = [[-0.45, -0.6], [-0.15, -0.75]]
PINCH = OPEN.copy()
PINCH[[3, 4]] = [[-0.5, -0.95], [-0.42, -1.6]]


class FakeApp:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.settings = {}
        self.modes = []

    def toast(self, msg):
        if hasattr(self, "hud"):
            self.hud.toast(msg)

    def save_settings(self):
        pass


def make_hand(tpl, center, scale, angle, label, pinching=False, down=False, up=False):
    ca, sa = math.cos(angle), math.sin(angle)
    R = np.array([[ca, -sa], [sa, ca]], np.float32)
    lm = tpl @ R.T * scale + np.array(center, np.float32)
    return Hand(lm, np.zeros(21, np.float32), label, 1.0, pinching, down, up)


def make_face(W, H, t, jaw, brow, smile):
    cx, cy, fw, fh = W * 0.5, H * 0.42, 170, 230
    ang = np.linspace(0, math.tau, 478, endpoint=False)
    rr = np.sqrt(np.linspace(0.05, 1, 478))
    lm = np.stack([cx + np.cos(ang * 7.3) * rr * fw / 2, cy + np.sin(ang * 7.3) * rr * fh / 2], 1).astype(np.float32)
    lm[234], lm[454] = [cx - fw / 2, cy], [cx + fw / 2, cy]
    lm[10], lm[152] = [cx, cy - fh / 2], [cx, cy + fh / 2]
    lm[1] = [cx + 30 * math.sin(t), cy + 30]
    lm[13], lm[14] = [cx, cy + 60], [cx, cy + 60 + 40 * jaw]
    lm[468], lm[473] = [cx - 38, cy - 25], [cx + 38, cy - 25]
    lm[33], lm[263] = lm[468], lm[473]
    blend = {"jawOpen": jaw, "browInnerUp": brow, "mouthSmileLeft": smile, "mouthSmileRight": smile}
    return Face(lm, np.zeros(478, np.float32), blend)


def synth_frame(W, H, t):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32)
    img[..., 0] = 70 + 40 * np.sin(xx / 140 + t)
    img[..., 1] = 60 + 30 * np.cos(yy / 120)
    img[..., 2] = 50 + 30 * np.sin((xx + yy) / 200)
    mask = np.zeros((H, W), np.uint8)
    cx = int(W / 2 + 120 * math.sin(t * 1.3))
    cv2.ellipse(mask, (cx, int(H * 0.38)), (95, 120), 0, 0, 360, 255, -1)
    cv2.ellipse(mask, (cx, H), (260, 300), 0, 180, 360, 255, -1)
    person = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255
    skin = np.array([120, 150, 200], np.float32)
    shade = (0.6 + 0.4 * np.sin(yy / 18)[..., None] * np.cos(xx / 25)[..., None])
    img = img * (1 - person[..., None]) + skin * shade * person[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), person


def run(W=1280, H=720, frames=45, out_name="selftest.png"):
    app = FakeApp(W, H)
    app.modes = [M(app) for M in MODES]
    app.hud = HUD(app)
    tiles, report = [], []
    for mi, mode in enumerate(app.modes):
        mode.enter()
        spent = 0.0
        out = None
        for f in range(frames):
            t = f / 30.0
            frame, mask = synth_frame(W, H, t)
            d = FrameData(frame, t)
            if "seg" in mode.needs:
                d.mask = mask
            if "hands" in mode.needs:
                ph = f % 30
                pin = 12 <= ph < 22
                if mode.key == "canvas":
                    tpl = POINT
                elif mode.key in ("storm", "arcane", "warp") and pin:
                    tpl = PINCH
                else:
                    tpl = OPEN
                d.hands = [
                    make_hand(tpl, (W * 0.3 + 60 * math.sin(t * 2), H * 0.78 - 40 * math.cos(t * 2)), 110, -0.25 +
                              0.3 * math.sin(t), "Right", pin and tpl is PINCH, ph == 12 and tpl is PINCH,
                              ph == 22 and tpl is PINCH),
                    make_hand(OPEN, (W * 0.7, H * 0.8), 105, 0.3, "Left"),
                ]
                if mode.key == "bubbles" and f == 2:
                    mode._begin()
                if mode.key == "echo" and f == 3:
                    mode.on_key(ord(" "))
            if "face" in mode.needs:
                d.face = make_face(W, H, t, jaw=0.7, brow=0.8 if f > 10 else 0.0, smile=0.6)
            if mode.key == "warp" and f == 1:
                mode.on_key(ord(" "))
                mode.timer = 0.01
            t0 = time.perf_counter()
            out = mode.render(frame, d, 1 / 30.0, t)
            spent += time.perf_counter() - t0
        ms = spent / frames * 1000
        disp = out.copy()
        app.hud.draw(disp, mode, mi, len(app.modes), d, 1 / 30.0, 10.0, 30.0, None, 0.4 if mi % 2 else 3.0, None)
        report.append((mode.key, ms))
        tiles.append(disp)
    # menu screenshot
    menu = tiles[0].copy()
    app.hud.open_menu(0.0)
    d = FrameData(menu, 0)
    d.hands = [make_hand(POINT, (app.hud.rects[4][0] + 120, app.hud.rects[4][1] + 150), 90, 0, "Right")]
    for i in range(10):
        img = menu.copy()
        app.hud.draw(img, app.modes[0], 0, len(app.modes), d, 0.05, 0.1 * i + 0.1, 30.0, None, 5.0, None)
    tiles.append(img)
    th, tw = H // 3, W // 3
    rows = []
    for r in range(0, len(tiles), 3):
        row = [cv2.resize(x, (tw, th), interpolation=cv2.INTER_AREA) for x in tiles[r:r + 3]]
        while len(row) < 3:
            row.append(np.zeros((th, tw, 3), np.uint8))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    out_dir = ROOT / "captures"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / out_name
    cv2.imwrite(str(path), sheet)
    (out_dir / "selftest").mkdir(exist_ok=True)
    for i, x in enumerate(tiles):
        cv2.imwrite(str(out_dir / "selftest" / f"{i:02d}.jpg"), x, [cv2.IMWRITE_JPEG_QUALITY, 88])
    for k, ms in report:
        print(f"  {k:10s} {ms:6.1f} ms/frame (render only)")
    print(f"[aura] contact sheet -> {path}")
    return path
