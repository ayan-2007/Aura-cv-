"""Threaded, mirrored webcam capture with automatic camera selection."""
from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np


def _open(index: int, width: int, height: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return None


def _probe(cap, seconds: float = 2.0) -> tuple[bool, bool]:
    """Returns (bright, live).

    bright: not a black feed (IR sensor, closed shutter, camera still warming up).
    live:   frames actually change - a real sensor always has noise, while virtual cameras
            (e.g. OBS Virtual Camera when OBS isn't streaming) show a frozen placeholder image.
    """
    end = time.perf_counter() + seconds
    prev = None
    bright = False
    diffs = []
    while time.perf_counter() < end:
        ok, f = cap.read()
        if not ok or f is None:
            time.sleep(0.02)
            continue
        g = cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if float(g.mean()) > 12:
            bright = True
        if prev is not None and bright:
            diffs.append(float(cv2.absdiff(g, prev).mean()))
            if len(diffs) >= 4:
                break
        prev = g
    live = bool(diffs) and float(np.median(diffs)) > 0.05
    return bright, live


class Camera:
    def __init__(self, index: int | None = None, width: int = 1280, height: int = 720,
                 mirror: bool = True, preferred: int | None = None, max_width: int = 1280):
        self.mirror = mirror
        self.max_width = max_width
        self.cap = None
        self.index = None
        self.status = "forced"     # live | black | frozen | forced (index given explicitly)
        if index is not None:
            self.cap, self.index = _open(index, width, height), index
        else:
            candidates = ([preferred] if preferred is not None else []) + [i for i in range(5) if i != preferred]
            fallbacks = []  # (rank, cap, index): 1 = bright but frozen (virtual cam), 2 = dark
            for i in candidates:
                cap = _open(i, width, height)
                if cap is None:
                    continue
                bright, live = _probe(cap)
                if bright and live:
                    self.cap, self.index, self.status = cap, i, "live"
                    break
                # your usual camera sending black frames is most likely a closed privacy shutter: keep it
                # (it starts working the moment the shutter opens), a frozen virtual camera never will
                rank = 0 if (i == preferred and not bright) else (1 if bright else 2)
                fallbacks.append((rank, cap, i, "frozen" if bright else "black"))
                print(f"[aura] camera {i}: " + ("frozen image (virtual camera?)" if bright else
                                                 "black frames (privacy shutter closed?)"))
            fallbacks.sort(key=lambda x: x[0])
            for _, cap, i, status in fallbacks:
                if self.cap is None:
                    self.cap, self.index, self.status = cap, i, status
                else:
                    cap.release()
        if self.cap is None:
            raise RuntimeError("No webcam found. Plug one in or pass --cam N.")

        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._read_seq = -1
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, f = self.cap.read()
            if not ok or f is None:
                time.sleep(0.01)
                continue
            if f.shape[1] > self.max_width:
                s = self.max_width / f.shape[1]
                f = cv2.resize(f, (self.max_width, int(f.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
            if self.mirror:
                f = cv2.flip(f, 1)
            with self._lock:
                self._frame = f
                self._seq += 1

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """Latest frame; waits briefly for a new one so we never process duplicates."""
        end = time.perf_counter() + timeout
        while True:
            with self._lock:
                if self._frame is not None and self._seq != self._read_seq:
                    self._read_seq = self._seq
                    return self._frame.copy()
                last = self._frame
            if time.perf_counter() > end:
                return None if last is None else last.copy()
            time.sleep(0.002)

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
