"""Camera + MediaPipe on background threads; 60 fps-smoothed hands and GPU textures for the renderer."""
from __future__ import annotations

import math
import threading
import time

import cv2
import numpy as np

from studio.tracking import TIPS, Vision

VW, VH = 1280, 720      # virtual / scene resolution (all CPU-side coordinates live here, y-down)
TW, TH = 960, 540       # tracking resolution


class Worker:
    """Grabs camera frames, downsizes them and runs the trackers, always on the newest frame."""

    def __init__(self, cam, vision: Vision, t0: float):
        self.cam, self.vision, self.t0 = cam, vision, t0
        self.needs = {"hands"}
        self._lock = threading.Lock()
        self._res = None
        self._seq = 0
        self._taken = 0
        self._pend_down, self._pend_up = set(), set()
        self.error = None
        self._run = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        fid = 0
        while self._run:
            frame = self.cam.read(timeout=0.5)
            if frame is None:
                continue
            if frame.shape[1] != VW:
                frame = cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA)
            small = cv2.resize(frame, (TW, TH), interpolation=cv2.INTER_AREA)
            try:
                d = self.vision.process(small, set(self.needs), time.perf_counter() - self.t0, fid)
            except Exception as e:  # surfaced on the main thread
                self.error = e
                return
            fid += 1
            with self._lock:
                if self._res is not None and self._taken < self._seq:
                    for h in self._res[2].hands:
                        if h.pinch_down:
                            self._pend_down.add(h.label)
                        if h.pinch_up:
                            self._pend_up.add(h.label)
                self._res = (frame, small, d)
                self._seq += 1

    def poll(self):
        """Newest unseen result or None (non-blocking)."""
        with self._lock:
            if self._res is None or self._taken >= self._seq:
                return None
            self._taken = self._seq
            frame, small, d = self._res
            for h in d.hands:
                if h.label in self._pend_down and not h.pinch_up:
                    h.pinch_down = True
                if h.label in self._pend_up and not h.pinch_down:
                    h.pinch_up = True
            self._pend_down.clear()
            self._pend_up.clear()
            return frame, small, d

    def stop(self):
        self._run = False
        self._th.join(timeout=1.0)


class HandState:
    """A tracked hand in virtual pixels, interpolated at render rate."""

    def __init__(self, label):
        self.label = label
        self.lm = None
        self.target = None
        self.vel = np.zeros((21, 2), np.float32)
        self.gesture = "other"
        self.up = [False] * 5
        self.pinching = False
        self.pinch_down = False
        self.pinch_up = False
        self.last_seen = 0.0
        self.palm_size = 100.0

    def set_target(self, h, t):
        s = VW / TW
        self.target = h.lm * s
        if self.lm is None:
            self.lm = self.target.copy()
        self.gesture, self.up, self.pinching = h.gesture, h.up, h.pinching
        self.pinch_down = self.pinch_down or h.pinch_down
        self.pinch_up = self.pinch_up or h.pinch_up
        self.palm_size = h.palm_size * s
        self.last_seen = t

    def step(self, dt):
        if self.target is None:
            return
        prev = self.lm.copy()
        a = 1.0 - math.exp(-dt * 26.0)
        self.lm += (self.target - self.lm) * a
        v = (self.lm - prev) / max(dt, 1e-3)
        self.vel = self.vel * 0.5 + v * 0.5

    # convenience
    @property
    def tips(self):
        return self.lm[TIPS]

    @property
    def index_tip(self):
        return self.lm[8]

    @property
    def center(self):
        return self.lm[[0, 5, 9, 13, 17]].mean(0)

    @property
    def pinch_point(self):
        return (self.lm[4] + self.lm[8]) * 0.5

    def speed(self, i=8):
        return float(np.linalg.norm(self.vel[i]))


def to_gl(p):
    """virtual px (y-down) -> GL uv (y-up)."""
    return float(p[0]) / VW, 1.0 - float(p[1]) / VH


def vel_gl(v):
    return float(v[0]) / VW, -float(v[1]) / VH


class Inputs:
    def __init__(self, gl, worker: Worker | None):
        self.gl = gl
        self.worker = worker
        self.cam_tex = gl.texture((VW, VH), 3, "f1", mipmap=True)
        mw, mh = TW // 2, TH // 2
        self.mask_tex = gl.texture((mw, mh), 1, "f4", mipmap=True)
        self.mask_prev = gl.texture((mw, mh), 1, "f4", mipmap=True)
        self.mask_np = np.zeros((mh, mw), np.float32)
        self.mask_new = False
        self.frame_new = False
        self.small = None
        self.frame = None
        self.hands: list[HandState] = []
        self._hs: dict[str, HandState] = {}
        self.body_center = (VW / 2, VH * 0.55)
        self.body_present = False
        self.brightness = 128.0
        self.dark_time = 0.0
        self._last_t = None

    def feed(self, frame, small, d, t):
        """Apply one tracker result (also used by the self-test with synthetic data)."""
        self.frame_new = True
        self.frame = frame
        self.small = small
        self.cam_tex.write(np.ascontiguousarray(frame).tobytes())
        self.cam_tex.build_mipmaps()
        self.brightness = float(frame[::24, ::24].mean())
        if d.mask_small is not None:
            self.mask_prev, self.mask_tex = self.mask_tex, self.mask_prev
            m = np.ascontiguousarray(d.mask_small, np.float32)
            self.mask_tex.write(m.tobytes())
            self.mask_tex.build_mipmaps()
            self.mask_np = m
            self.mask_new = True
            tot = float(m.sum())
            self.body_present = tot > m.size * 0.02
            if self.body_present:
                ys, xs = np.mgrid[0:m.shape[0], 0:m.shape[1]]
                cx = float((xs * m).sum() / tot) * VW / m.shape[1]
                cy = float((ys * m).sum() / tot) * VH / m.shape[0]
                self.body_center = (cx, cy)
        for h in d.hands:
            hs = self._hs.get(h.label)
            if hs is None:
                hs = self._hs[h.label] = HandState(h.label)
            hs.set_target(h, t)

    def update(self, dt, t):
        self.dark_time = self.dark_time + dt if self.brightness < 6.0 else 0.0
        self.frame_new = False
        self.mask_new = False
        for hs in self._hs.values():
            hs.pinch_down = hs.pinch_up = False
        if self.worker is not None:
            r = self.worker.poll()
            if r is not None:
                self.feed(*r, t)
        for label in list(self._hs):
            hs = self._hs[label]
            if t - hs.last_seen > 0.18:
                del self._hs[label]
            else:
                hs.step(dt)
        self.hands = list(self._hs.values())
