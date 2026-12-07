"""MediaPipe Tasks wrappers: hands, face mesh and selfie segmentation, with smoothing and gesture features."""
from __future__ import annotations

import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "hands": ("hand_landmarker.task", f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
    "face": ("face_landmarker.task", f"{_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    "seg": ("selfie_segmenter.tflite", f"{_BASE}/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
}

TIPS = [4, 8, 12, 16, 20]
PIPS = [3, 6, 10, 14, 18]
MCPS = [2, 5, 9, 13, 17]


def model_bytes(key: str) -> bytes:
    name, url = MODELS[key]
    p = MODEL_DIR / name
    if not p.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[aura] downloading model {name} from {url}")
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(p)
    return p.read_bytes()


class OneEuro:
    """One-Euro filter over arrays: smooth when slow, responsive when fast."""

    def __init__(self, min_cutoff=1.2, beta=0.008, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        self.t = t
        ad = self._alpha(self.d_cutoff, dt)
        self.dx = ad * (x - self.x) / dt + (1 - ad) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


class Hand:
    def __init__(self, lm: np.ndarray, z: np.ndarray, label: str, score: float,
                 pinching: bool, pinch_down: bool = False, pinch_up: bool = False):
        self.lm = lm.astype(np.float32)
        self.z = z
        self.label = label
        self.score = score
        self.palm_size = float(np.linalg.norm(lm[9] - lm[0])) + 1e-6
        self.center = lm[[0, 5, 9, 13, 17]].mean(0)
        wrist = lm[0]
        d_tip = np.linalg.norm(lm[TIPS[1:]] - wrist, axis=1)
        d_pip = np.linalg.norm(lm[PIPS[1:]] - wrist, axis=1)
        fingers = [bool(v) for v in (d_tip > d_pip * 1.08)]
        thumb = (np.linalg.norm(lm[4] - lm[17]) > np.linalg.norm(lm[3] - lm[17]) * 1.05
                 and np.linalg.norm(lm[4] - lm[9]) > self.palm_size * 0.55)
        self.up = [bool(thumb)] + fingers
        self.pinch_dist = float(np.linalg.norm(lm[4] - lm[8])) / self.palm_size
        self.pinching = pinching
        self.pinch_down = pinch_down
        self.pinch_up = pinch_up
        self.pinch_point = (lm[4] + lm[8]) * 0.5
        n = sum(fingers)
        if n == 4:
            g = "open"
        elif n == 0:
            g = "fist"
        elif fingers == [True, False, False, False]:
            g = "point"
        elif fingers == [True, True, False, False]:
            g = "peace"
        else:
            g = "other"
        if pinching and g != "open":
            g = "pinch"
        self.gesture = g

    @property
    def index_tip(self):
        return self.lm[8]

    @property
    def tips(self):
        return self.lm[TIPS]

    def quiet(self) -> "Hand":
        """Copy with one-shot events cleared (used when a detection is reused)."""
        h = Hand.__new__(Hand)
        h.__dict__.update(self.__dict__)
        h.pinch_down = h.pinch_up = False
        return h


class Face:
    def __init__(self, lm, z, blend: dict, matrix=None):
        self.lm = lm
        self.z = z
        self.blend = blend
        self.matrix = matrix

    def b(self, name: str) -> float:
        return float(self.blend.get(name, 0.0))


class FrameData:
    def __init__(self, frame, t):
        self.frame = frame
        self.t = t
        self.hands: list[Hand] = []
        self.face: Face | None = None
        self.mask: np.ndarray | None = None  # float32 HxW, 1 = person
        self.mask_small: np.ndarray | None = None  # float32 (H/2)x(W/2), smoothed, not upscaled


class Vision:
    def __init__(self, W: int, H: int):
        self.W, self.H = W, H
        self._hands = self._face = self._seg = None
        self._ts = 0
        self._filters: dict[str, OneEuro] = {}
        self._seen: dict[str, float] = {}
        self._pinch: dict[str, bool] = {}
        self._face_filter = OneEuro(1.0, 0.004)
        self._face_seen = -9.0
        self._mask_small = None
        self.last_hands: list[Hand] = []
        self.last_face: Face | None = None
        self.last_mask = None
        self.timing = {"hands": 0.0, "face": 0.0, "seg": 0.0}
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="aura-vision")
        self._empty_streak = 0
        self.full_mask = True      # False: skip the full-res upscale (GPU renderer samples mask_small itself)
        self.mask_small_out = None

    # ---------------------------------------------------------------- loading
    def load(self, key: str):
        import mediapipe as mp  # noqa: F401  (import here so --selftest works without models)
        from mediapipe.tasks.python import BaseOptions, vision
        if key == "hands" and self._hands is None:
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes("hands")),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.55, min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self._hands = vision.HandLandmarker.create_from_options(opts)
        elif key == "face" and self._face is None:
            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes("face")),
                running_mode=vision.RunningMode.VIDEO, num_faces=1,
                output_face_blendshapes=True, output_facial_transformation_matrixes=False,
                min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self._face = vision.FaceLandmarker.create_from_options(opts)
        elif key == "seg" and self._seg is None:
            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes("seg")),
                running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True)
            self._seg = vision.ImageSegmenter.create_from_options(opts)

    def _next_ts(self) -> int:
        ts = int(time.monotonic() * 1000)
        if ts <= self._ts:
            ts = self._ts + 1
        self._ts = ts
        return ts

    # ---------------------------------------------------------------- per frame
    def process(self, frame, needs: set, t: float, frame_id: int) -> FrameData:
        """Run the requested trackers (in parallel - MediaPipe releases the GIL) on one frame."""
        import mediapipe as mp
        d = FrameData(frame, t)
        run_hands = "hands" in needs or ("hands_lite" in needs and frame_id % 3 == 0)
        # nobody's hands in view: look for them less often (palm detection is the expensive part)
        if run_hands and self._empty_streak > 6 and frame_id % 2 == 1:
            run_hands = False
        want_face = "face" in needs
        want_seg = "seg" in needs
        mp_img = None
        if run_hands or want_face:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for key, on in (("hands", run_hands), ("face", want_face), ("seg", want_seg)):
            if on:
                self.load(key)

        def timed(name, fn, *a):
            t0 = time.perf_counter()
            r = fn(*a)
            self.timing[name] = time.perf_counter() - t0
            return r

        futs = {}
        if want_face:
            futs["face"] = self._pool.submit(timed, "face", self._detect_face, mp_img, t)
        if want_seg:
            futs["seg"] = self._pool.submit(timed, "seg", self._segment, frame)
        if run_hands:
            d.hands = timed("hands", self._detect_hands, mp_img, t)
            self.last_hands = d.hands
            self._empty_streak = 0 if d.hands else self._empty_streak + 1
        elif "hands" in needs or "hands_lite" in needs:
            d.hands = [h.quiet() for h in self.last_hands]
        if "face" in futs:
            d.face = futs["face"].result()
            self.last_face = d.face
        if "seg" in futs:
            d.mask = futs["seg"].result()
            d.mask_small = self.mask_small_out
            self.last_mask = d.mask
        return d

    def _detect_hands(self, img, t) -> list[Hand]:
        res = self._hands.detect_for_video(img, self._next_ts())
        out, used = [], set()
        for i, lms in enumerate(res.hand_landmarks):
            arr = np.array([[p.x * self.W, p.y * self.H] for p in lms], np.float32)
            z = np.array([p.z for p in lms], np.float32)
            cat = res.handedness[i][0] if res.handedness and res.handedness[i] else None
            label = cat.category_name if cat else f"H{i}"
            score = cat.score if cat else 1.0
            if label in used:
                label = "Left" if label == "Right" else "Right"
            used.add(label)
            f = self._filters.get(label)
            if f is None or t - self._seen.get(label, -9) > 0.35:
                f = self._filters[label] = OneEuro(1.4, 0.006)
                self._pinch[label] = False
            arr = f(arr, t)
            self._seen[label] = t
            palm = float(np.linalg.norm(arr[9] - arr[0])) + 1e-6
            pd = float(np.linalg.norm(arr[4] - arr[8])) / palm
            prev = self._pinch.get(label, False)
            now = pd < 0.42 if prev else pd < 0.28
            self._pinch[label] = now
            out.append(Hand(arr, z, label, score, now, pinch_down=now and not prev, pinch_up=prev and not now))
        return out

    def _detect_face(self, img, t) -> Face | None:
        res = self._face.detect_for_video(img, self._next_ts())
        if not res.face_landmarks:
            return None
        lms = res.face_landmarks[0]
        arr = np.array([[p.x * self.W, p.y * self.H] for p in lms], np.float32)
        z = np.array([p.z for p in lms], np.float32)
        if t - self._face_seen > 0.4:
            self._face_filter = OneEuro(1.0, 0.004)
        self._face_seen = t
        arr = self._face_filter(arr, t)
        blend = {}
        if res.face_blendshapes:
            blend = {c.category_name: c.score for c in res.face_blendshapes[0]}
        return Face(arr, z, blend)

    def _segment(self, frame) -> np.ndarray:
        import mediapipe as mp
        w2, h2 = self.W // 2, self.H // 2
        small = cv2.cvtColor(cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        res = self._seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=small), self._next_ts())
        masks = res.confidence_masks
        if not masks:
            return np.zeros((self.H, self.W), np.float32)
        m = np.array(masks[-1].numpy_view(), np.float32).reshape(h2, w2)
        if self._mask_small is not None and self._mask_small.shape == m.shape:
            m = m * 0.6 + self._mask_small * 0.4
        self._mask_small = m
        s = np.clip((m - 0.25) / 0.5, 0, 1)
        s = s * s * (3 - 2 * s)
        s = cv2.GaussianBlur(s, (0, 0), 1.2)
        self.mask_small_out = s
        if not self.full_mask:
            return None
        return cv2.resize(s, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
