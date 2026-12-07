"""Offscreen self-test: drive every AURA 2 effect with a synthetic person + scripted hand gestures, time the GPU,
and write contact sheets to captures/ (no camera, no window)."""
from __future__ import annotations

import math
import time

import cv2
import moderngl
import numpy as np

from studio.selftest import OPEN, PINCH, POINT, make_hand, synth_frame
from studio.tracking import ROOT, FrameData

from .app import BACKDROP, Core
from .inputs import TH, TW, VH, VW

FIST = OPEN.copy()
for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
    m = OPEN[mcp]
    FIST[pip] = m + (OPEN[pip] - m) * 0.55
    FIST[dip] = m * 0.75 + OPEN[0] * 0.05 + FIST[pip] * 0.2
    FIST[tip] = m * 0.7 + OPEN[0] * 0.3
FIST[[3, 4]] = [[-0.45, -0.55], [-0.2, -0.7]]

TPL = {"open": OPEN, "point": POINT, "pinch": PINCH, "fist": FIST}
S = TW / VW  # virtual px -> tracking px


def hand(kind, cx, cy, label, scale=95, angle=0.0, down=False, up=False):
    """cx, cy in virtual (1280x720) pixels."""
    return make_hand(TPL[kind], (cx * S, cy * S), scale * S, angle, label, pinching=(kind == "pinch"),
                     down=down, up=up)


def circle(f, r=160, cx=640, cy=330, sp=0.11, ph=0.0):
    return cx + r * math.cos(f * sp + ph), cy + r * math.sin(f * sp + ph)


# ---------------------------------------------------------------- scripted scenarios: f -> (hands, keys)
def sc_smoke(f):
    x1, y1 = circle(f, 220, 640, 360, 0.16)
    x2, y2 = circle(f, 200, 640, 380, -0.13, 2.0)
    return [hand("open", x1, y1, "Right"), hand("pinch" if 30 <= f < 36 else "open", x2, y2, "Left",
                                                down=(f == 30))], []


def sc_horizon(f):
    d = 170 + 60 * math.sin(f * 0.08)
    return [hand("open", 640 - d, 330, "Left", angle=0.3), hand("open", 640 + d, 330, "Right", angle=-0.3)], []


def sc_surge(f, release_at=10 ** 9):
    k = "fist" if f < release_at else "open"
    return [hand(k, 400, 420, "Left"), hand(k, 880, 420, "Right")], []


def sc_stardust(f, gather=False):
    if gather:
        return [hand("fist", 640, 300, "Right")], []
    x, y = 200 + (f * 22) % 900, 300 + 120 * math.sin(f * 0.2)
    return [hand("open", x, y, "Right"), hand("open", 1280 - x, 420, "Left")], []


def sc_sorcerer(f):
    return [hand("open", 380, 330, "Left", scale=110), hand("open", 900, 330, "Right", scale=110)], []


def sc_sorcerer_b(f):
    tip = (300 + f * 12, 260 + 90 * math.sin(f * 0.25))
    hs = [hand("point", tip[0], tip[1] + 150, "Right")]
    if f < 34:
        hs.append(hand("pinch", 960, 420, "Left"))
    else:
        hs.append(hand("open", 960 + (f - 34) * 40, 420, "Left"))
    return hs, (["p"] if f == 0 else [])


def sc_storm(f):
    return [hand("point", 900, 330, "Right"), hand("open", 330, 420, "Left")], []


def sc_storm_b(f):
    return [hand("open", 420, 380, "Left"), hand("open", 860, 380, "Right")], ([" "] if f == 40 else [])


def sc_glass(f):
    x, y = circle(f, 260, 640, 380, 0.22)
    return [hand("open", x, y, "Right"), hand("pinch" if f % 20 < 3 else "open", 1280 - x, 720 - y, "Left",
                                              down=(f % 20 == 0))], []


def sc_glass_b(f):
    x, y = circle(f, 200, 640, 380, 0.2)
    return [hand("open", x, y, "Right")], (["v"] if f == 0 else [])


def sc_chrono(f):
    return [hand("open", 900, 300 + 50 * math.sin(f * 0.2), "Right")], []


def sc_chrono_b(f):
    hs = [hand("pinch" if 10 <= f < 40 else "open", 360, 280, "Left", down=(f == 10))]
    return hs, (["v"] if f == 0 else [])


SCENARIOS = {
    "smoke": [(sc_smoke, 70)],
    "horizon": [(sc_horizon, 50)],
    "surge": [(sc_surge, 60), (lambda f: sc_surge(f, 45), 50)],
    "stardust": [(sc_stardust, 70), (lambda f: sc_stardust(f, True), 60)],
    "sorcerer": [(sc_sorcerer, 50), (sc_sorcerer_b, 48)],
    "storm": [(sc_storm, 46), (sc_storm_b, 42)],
    "glass": [(sc_glass, 60), (sc_glass_b, 50)],
    "chrono": [(sc_chrono, 70), (sc_chrono_b, 60)],
}


def label(img, text):
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def sheet(tiles, cols=4, w=640):
    h = w * 9 // 16
    tiles = [cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def run():
    ctx = moderngl.create_standalone_context(require=330)
    print(f"[selftest] GPU: {ctx.info['GL_RENDERER']}")
    core = Core(ctx)
    t0 = time.perf_counter()
    while core.build_next():
        pass
    print(f"[selftest] compiled {len(core.effects)} effects in {time.perf_counter() - t0:.1f}s")
    out_dir = ROOT / "captures"
    out_dir.mkdir(exist_ok=True)
    dt = 1 / 30
    t = 0.0
    tiles_a, tiles_b, timing = [], [], {}
    for i, fx in enumerate(core.effects):
        for vi, (scen, frames) in enumerate(SCENARIOS[fx.key]):
            core.idx = i
            core.has_prev = False
            fx.enter()
            fx.rng = np.random.default_rng(7)
            core.inputs._hs.clear()
            ms = []
            for f in range(frames):
                t += dt
                frame, person = synth_frame(VW, VH, t * 0.6)
                small = cv2.resize(frame, (TW, TH), interpolation=cv2.INTER_AREA)
                d = FrameData(small, t)
                hands, keys = scen(f)
                d.hands = hands
                d.mask_small = cv2.resize(person, (TW // 2, TH // 2), interpolation=cv2.INTER_AREA)
                core.inputs.update(dt, t)
                core.inputs.feed(frame, small, d, t)
                core.inputs.hands = list(core.inputs._hs.values())
                for k in keys:
                    fx.on_key(k)
                ctx.finish()
                a = time.perf_counter()
                core.frame(dt, t)
                ctx.finish()
                ms.append((time.perf_counter() - a) * 1000)
            img = core.read_out()
            name = fx.title + ("" if vi == 0 else "  (b)")
            (tiles_a if vi == 0 else tiles_b).append(label(img.copy(), name))
            timing[name] = float(np.median(ms[5:]))
            st = img.astype(np.float32)
            print(f"[selftest] {name:22s} {timing[name]:6.1f} ms/frame   mean {st.mean():5.1f}  "
                  f"clip {np.mean(st.max(2) >= 250) * 100:4.1f}%")
    cv2.imwrite(str(out_dir / "aura2_selftest.png"), sheet(tiles_a))
    cv2.imwrite(str(out_dir / "aura2_selftest_b.png"), sheet(tiles_b))

    # ---- UI: title card + hints, and the menu over a blurred backdrop
    core.idx = 4
    core.switch_t = t - 0.9
    core.frame(dt, t)
    core.ui.begin(core.out.fbo, 1.0)
    core.hud.draw(core.fx, core.idx, len(core.effects), [], dt, t, 60.0, None, 0.9, None)
    ui1 = core.read_out()
    core.frame(dt, t)
    core.out.tex.build_mipmaps()
    tmp = core.prev
    core.gl.blend(None)
    core.gl.run(core.gl.prog(BACKDROP), tmp, {"u_src": core.out.tex}, u_e=1.0)
    core.post.copy(tmp.tex, core.out)
    core.hud.open_menu(t - 1.0)
    core.ui.begin(core.out.fbo, 1.0)
    core.hud.draw(core.fx, core.idx, len(core.effects), [], dt, t, 60.0, None, 3.0, None)
    ui2 = core.read_out()
    core.hud.menu_open = False
    cv2.imwrite(str(out_dir / "aura2_ui.png"), np.vstack([ui1, ui2]))
    print(f"[selftest] wrote captures/aura2_selftest.png, aura2_selftest_b.png, aura2_ui.png")
    return timing


if __name__ == "__main__":
    run()
