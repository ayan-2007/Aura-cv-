from __future__ import annotations

import numpy as np


class Mode:
    key = "base"
    title = "MODE"
    subtitle = ""
    tagline = ""          # short line for the menu tile
    needs: tuple = ()     # subset of {"hands", "face", "seg"}
    accent = (255, 255, 255)
    hints: tuple = ()     # ((key, action), ...)

    def __init__(self, app):
        self.app = app
        self.W, self.H = app.W, app.H
        self.rng = np.random.default_rng()

    def enter(self):
        pass

    def on_key(self, k: int) -> bool:
        return False

    def render(self, frame, d, dt, t):
        return frame
