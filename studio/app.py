"""Main application: window, splash, render loop, mode switching, screenshots & recording."""
from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from . import gfx
from .camera import Camera
from .hud import HUD
from .modes import MODES
from .tracking import ROOT, FrameData, Vision

SETTINGS = ROOT / "aura_settings.json"
CAPTURES = ROOT / "captures"
WIN = "AURA  -  camera FX studio"

KEY_LEFT = {2424832, 65361, 63234}
KEY_RIGHT = {2555904, 65363, 63235}


class VisionWorker:
    """Runs camera read + MediaPipe on a background thread so tracking overlaps with rendering."""

    def __init__(self, cam, vision, t0):
        self.cam, self.vision, self.t0 = cam, vision, t0
        self.needs = {"hands"}
        self._cond = threading.Condition()
        self._result = None
        self._seq = 0
        self._taken = 0
        self._pend_down, self._pend_up = set(), set()
        self._running = True
        self.error = None
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        fid = 0
        while self._running:
            frame = self.cam.read(timeout=0.5)
            if frame is None:
                continue
            try:
                d = self.vision.process(frame, set(self.needs), time.perf_counter() - self.t0, fid)
            except Exception as e:  # surface to the main thread
                self.error = e
                return
            fid += 1
            with self._cond:
                if self._result is not None and self._taken < self._seq:
                    # previous result never rendered: keep its one-shot pinch events
                    for h in self._result[1].hands:
                        if h.pinch_down:
                            self._pend_down.add(h.label)
                        if h.pinch_up:
                            self._pend_up.add(h.label)
                self._result = (frame, d)
                self._seq += 1
                self._cond.notify_all()

    def get(self, timeout=1.0):
        with self._cond:
            if self._taken >= self._seq:
                self._cond.wait(timeout)
            if self._result is None or self._taken >= self._seq:
                return None, None
            self._taken = self._seq
            frame, d = self._result
            for h in d.hands:
                if h.label in self._pend_down and not h.pinch_up:
                    h.pinch_down = True
                if h.label in self._pend_up and not h.pinch_down:
                    h.pinch_up = True
            self._pend_down.clear()
            self._pend_up.clear()
            return frame, d

    def stop(self):
        self._running = False
        self._th.join(timeout=1.0)


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except Exception:
        return {}


class App:
    def __init__(self, args):
        self.args = args
        self.settings = load_settings()
        self.rng = np.random.default_rng()
        print("[aura] opening camera ...")
        self.cam = Camera(args.cam, preferred=self.settings.get("camera"), max_width=1280 if args.hd else 960)
        print(f"[aura] using camera {self.cam.index}")
        if args.cam is None and self.cam.status == "live" and self.settings.get("camera") != self.cam.index:
            self.settings["camera"] = self.cam.index
            self.save_settings()
        frame = self.cam.read(3.0)
        if frame is None:
            raise RuntimeError("Camera opened but returned no frames.")
        self.H, self.W = frame.shape[:2]
        self.vision = Vision(self.W, self.H)
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, max(self.W, 1280), max(self.H, 720))
        cv2.setMouseCallback(WIN, self._on_mouse)
        self.click = None
        self.t0 = time.perf_counter()
        self._splash_and_load()
        self.modes = [M(self) for M in MODES]
        self.hud = HUD(self)
        self.idx = 0
        if args.mode:
            for i, m in enumerate(self.modes):
                if m.key == args.mode.lower() or m.title.lower().startswith(args.mode.lower()):
                    self.idx = i
        self.switch_time = time.perf_counter()
        self.prev_out = None
        self.last_out = None
        self.writer = None
        self.rec_start = 0.0
        self.rec_frames = 0
        self.flash = 0.0
        self.fullscreen = False
        self.modes[self.idx].enter()
        self.worker = VisionWorker(self.cam, self.vision, self.t0)

    # ------------------------------------------------------------------ utils
    def save_settings(self):
        try:
            SETTINGS.write_text(json.dumps(self.settings, indent=2))
        except Exception as e:  # pragma: no cover
            print("[aura] could not save settings:", e)

    def toast(self, msg: str):
        if hasattr(self, "hud"):
            self.hud.toast(msg)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    # ------------------------------------------------------------------ splash
    def _splash_frame(self, t, progress, label):
        W, H = self.W, self.H
        s = min(W / 1280, H / 720)
        img = np.zeros((H, W, 3), np.uint8)
        light = np.zeros_like(img)
        cx, cy = W // 2, H // 2 - int(30 * s)
        for k in range(3):
            a = t * (0.8 + k * 0.35) + k * 2.1
            r = int((150 + k * 46) * s)
            col = [(255, 160, 60), (220, 70, 255), (60, 200, 255)][k]
            cv2.ellipse(light, (cx, cy), (r, r), math.degrees(a), 0, 250 - k * 50, gfx.scale_col(col, 0.8), 2,
                        cv2.LINE_AA)
        gfx.add_glow(light, (cx, cy), int(260 * s), (120, 60, 30), 0.6)
        img = gfx.glow_add(img, light, 1.2)
        gfx.blit(img, gfx.text_sprite("AURA", int(118 * s), (255, 255, 255), "title", "Bold", glow=10 * s,
                                      glow_color=(255, 150, 70), spacing=int(26 * s)), cx, cy, anchor=(0.5, 0.5))
        gfx.blit(img, gfx.text_sprite("REAL-TIME CAMERA FX STUDIO", int(18 * s), (210, 210, 225), "title", "SemiBold",
                                      spacing=int(7 * s)), cx, cy + int(90 * s), anchor=(0.5, 0.5))
        bw = int(360 * s)
        by = H - int(110 * s)
        cv2.line(img, (cx - bw // 2, by), (cx + bw // 2, by), (60, 60, 70), 2, cv2.LINE_AA)
        cv2.line(img, (cx - bw // 2, by), (cx - bw // 2 + int(bw * progress), by), (255, 190, 90), 2, cv2.LINE_AA)
        gfx.blit(img, gfx.text_sprite(label, int(14 * s), (170, 170, 185), "mono"), cx, by + int(16 * s),
                 anchor=(0.5, 0))
        return img

    def _splash_and_load(self):
        steps = [("hands", "loading hand tracking"), ("face", "loading face mesh"), ("seg", "loading body segmentation")]
        state = {"i": 0, "err": None}

        def worker():
            try:
                for key, _ in steps:
                    self.vision.load(key)
                    state["i"] += 1
            except Exception as e:  # pragma: no cover
                state["err"] = e

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        start = time.perf_counter()
        shown = 0.0
        while True:
            t = time.perf_counter() - start
            i = state["i"]
            shown += (i / len(steps) - shown) * 0.15
            label = steps[min(i, len(steps) - 1)][1] + " ..." if i < len(steps) else "ready"
            cv2.imshow(WIN, self._splash_frame(t, shown, label))
            cv2.waitKey(15)
            if state["err"]:
                raise state["err"]
            if not th.is_alive() and t > 1.8 and shown > 0.97:
                break
        print("[aura] models loaded")

    # ------------------------------------------------------------------ switching / capture
    def switch(self, i: int):
        i %= len(self.modes)
        if i == self.idx:
            return
        if self.last_out is not None:
            self.prev_out = self.last_out.copy()
        self.idx = i
        self.switch_time = time.perf_counter()
        self.modes[i].enter()

    def _transition(self, a, b, e):
        e = e * e * (3 - 2 * e)
        mix = cv2.addWeighted(a, 1 - e, b, e, 0)
        k = 1 - e
        if k > 0.05:
            for _ in range(int(9 * k) + 1):
                y0 = int(self.rng.integers(0, self.H - 20))
                hh = int(self.rng.integers(6, 60))
                dx = int(self.rng.uniform(-90, 90) * k)
                mix[y0:y0 + hh] = np.roll(mix[y0:y0 + hh], dx, axis=1)
            mix = gfx.chroma_split(mix, int(14 * k))
        return mix

    def screenshot(self, img):
        CAPTURES.mkdir(exist_ok=True)
        name = f"aura_{self.modes[self.idx].key}_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(CAPTURES / name), img)
        self.flash = 1.0
        self.toast(f"Saved captures/{name}")

    def toggle_record(self):
        if self.writer is None:
            CAPTURES.mkdir(exist_ok=True)
            name = f"aura_{datetime.now():%Y%m%d_%H%M%S}.mp4"
            self.rec_path = CAPTURES / name
            self.writer = cv2.VideoWriter(str(self.rec_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (self.W, self.H))
            self.rec_start = time.perf_counter()
            self.rec_frames = 0
            self.toast("Recording started")
        else:
            self.writer.release()
            self.writer = None
            self.toast(f"Saved captures/{self.rec_path.name}")

    def _record(self, img, now):
        target = int((now - self.rec_start) * 30.0) + 1
        while self.rec_frames < target:
            self.writer.write(img)
            self.rec_frames += 1

    # ------------------------------------------------------------------ keys
    def handle_key(self, k) -> bool:
        """Returns False to quit."""
        if k == -1:
            return True
        ch = k & 0xFF if k < 0x110000 else -1
        lower = ord(chr(ch).lower()) if 0 <= ch < 256 and chr(ch).isalpha() else ch
        if k in KEY_LEFT:
            self.switch(self.idx - 1)
        elif k in KEY_RIGHT:
            self.switch(self.idx + 1)
        elif ch == 27:
            if self.hud.menu_open:
                self.hud.menu_open = False
            else:
                return False
        elif lower == ord("q"):
            return False
        elif ch in (9,) or lower == ord("m"):
            if self.hud.menu_open:
                self.hud.menu_open = False
            else:
                self.hud.open_menu(time.perf_counter() - self.t0)
        elif ord("1") <= ch <= ord("9"):
            self.hud.menu_open = False
            self.switch(ch - ord("1"))
        elif lower == ord("s"):
            self._shot_pending = True
        elif lower == ord("r"):
            self.toggle_record()
        elif lower == ord("f"):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        elif lower == ord("h"):
            self.hud.visible = not self.hud.visible
        else:
            self.modes[self.idx].on_key(lower)
        return True

    # ------------------------------------------------------------------ loop
    def run(self):
        prev = time.perf_counter()
        fps = 30.0
        self._shot_pending = False
        try:
            while True:
                mode = self.modes[self.idx]
                needs = set(mode.needs)
                if "hands" not in needs:
                    needs.add("hands_lite")
                self.worker.needs = needs
                frame, d = self.worker.get()
                if self.worker.error is not None:
                    raise self.worker.error
                if frame is None:
                    if cv2.waitKey(10) in (27, ord("q")):
                        break
                    continue
                now = time.perf_counter()
                dt = min(0.1, max(1e-3, now - prev))
                prev = now
                t = now - self.t0
                if self.hud.menu_open:
                    quiet = FrameData(d.frame, d.t)
                    quiet.face, quiet.mask = d.face, d.mask
                    out = mode.render(frame, quiet, dt, t)
                else:
                    out = mode.render(frame, d, dt, t)
                since = now - self.switch_time
                if since < 0.45 and self.prev_out is not None and self.prev_out.shape == out.shape:
                    out = self._transition(self.prev_out, out, since / 0.45)
                self.last_out = out

                if self.writer is not None:
                    self._record(out, now)
                if self._shot_pending:
                    self._shot_pending = False
                    self.screenshot(out)

                disp = out.copy()
                rec_t = (now - self.rec_start) if self.writer is not None else None
                action, arg = self.hud.draw(disp, mode, self.idx, len(self.modes), d, dt, t, fps, rec_t, since,
                                            self.click)
                self.click = None
                if action == "menu":
                    if self.hud.menu_open:
                        self.hud.menu_open = False
                    else:
                        self.hud.open_menu(t)
                elif action == "select":
                    self.switch(arg)
                if self.flash > 0.01:
                    disp = cv2.addWeighted(disp, 1.0, np.full_like(disp, 255), self.flash, 0)
                    self.flash *= math.exp(-dt * 8)
                cv2.imshow(WIN, disp)
                fps = fps * 0.92 + (1.0 / dt) * 0.08
                k = cv2.waitKeyEx(1)
                if not self.handle_key(k):
                    break
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if self.args.demo and since > self.args.demo and not self.hud.menu_open:
                    self.switch(self.idx + 1)
                    if self.args.benchmark:
                        print(f"[aura] demo -> {self.modes[self.idx].key} fps={fps:.1f}")
                if self.args.benchmark and t > self.args.benchmark:
                    print(f"[aura] benchmark fps={fps:.1f} mode={mode.key} timing={self.vision.timing}")
                    break
        finally:
            self.worker.stop()
            if self.writer is not None:
                self.writer.release()
            self.cam.release()
            cv2.destroyAllWindows()
