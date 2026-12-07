"""AURA 2 engine: GLFW window, HDR GPU pipeline, effect switching, hand-driven menu, screenshots & recording."""
from __future__ import annotations

import json
import queue
import threading
import time
from datetime import datetime

import cv2
import moderngl
import numpy as np

from studio.tracking import ROOT

from .effects import EFFECTS
from .glcore import GL, Target
from .inputs import TH, TW, VH, VW, Inputs, Worker
from .post import Post
from .sprites import RibbonRenderer, SparkRenderer
from .ui import HUD, UI

SETTINGS = ROOT / "aura_settings.json"
CAPTURES = ROOT / "captures"
TRANSITION = 0.55

SPLASH = """
uniform float u_p;
void main() {
    vec2 p = asp(v_uv - vec2(0.5, 0.52));
    float r = length(p);
    float n = fbm(p * 2.6 + vec2(u_time * 0.07, -u_time * 0.05));
    float n2 = fbm(p * 4.0 - n * 1.6 + vec2(0.0, u_time * 0.04));
    vec3 c = vec3(0.006, 0.008, 0.016);
    c += mix(vec3(0.15, 0.3, 1.0), vec3(0.9, 0.3, 1.0), n2) * pow(n2, 3.0) * 0.9 * smoothstep(1.0, 0.1, r);
    float a = fract(atan(p.x, p.y) / TAU + 1.0);
    float ring = exp(-pow((r - 0.30) / 0.0035, 2.0));
    float on = smoothstep(u_p + 0.004, u_p, a);
    c += vec3(0.45, 0.7, 1.0) * ring * (0.25 + 4.0 * on);
    vec2 hp = vec2(sin(u_p * TAU), cos(u_p * TAU)) * 0.30;
    c += vec3(0.6, 0.85, 1.0) * exp(-dot(p - hp, p - hp) / 0.00012) * 6.0 * step(0.01, u_p);
    f_color = vec4(c, 1.0);
}
"""

PRESENT = """
uniform sampler2D u_src;
void main() { f_color = vec4(texture(u_src, v_uv).rgb, 1.0); }
"""

BACKDROP = """
uniform sampler2D u_src;
uniform float u_e;
void main() {
    vec3 sharp = textureLod(u_src, v_uv, 0.0).rgb;
    vec3 blur = textureLod(u_src, v_uv, 4.0).rgb * 0.6 + textureLod(u_src, v_uv, 6.0).rgb * 0.4;
    f_color = vec4(mix(sharp, blur * 0.36, u_e), 1.0);
}
"""


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except Exception:
        return {}


class Core:
    """Everything that renders: shared by the windowed app and the offscreen self-test."""

    def __init__(self, ctx: moderngl.Context, worker=None):
        self.ctx = ctx
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.gl = GL(ctx)
        self.scene = Target(ctx, (VW, VH), 4, "f2")
        self.final = Target(ctx, (VW, VH), 4, "f1")
        self.out = Target(ctx, (VW, VH), 4, "f1")
        self.prev = Target(ctx, (VW, VH), 4, "f1")
        self.out.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.post = Post(self.gl, VW, VH)
        self.sparks = SparkRenderer(self.gl)
        self.ribbons = RibbonRenderer(self.gl)
        self.ui = UI(self.gl, self)
        self.inputs = Inputs(self.gl, worker)
        self.effects: list = []
        self.hud: HUD | None = None
        self.idx = 0
        self.t = 0.0
        self.switch_t = -10.0
        self.has_prev = False

    def build_next(self) -> bool:
        """Create one effect (compiles its shaders). Returns False when all are built."""
        if len(self.effects) < len(EFFECTS):
            self.effects.append(EFFECTS[len(self.effects)](self))
            return True
        if self.hud is None:
            self.hud = HUD(self, self.ui)
        return False

    def toast(self, msg):
        if self.hud is not None:
            self.hud.toast(msg)

    @property
    def fx(self):
        return self.effects[self.idx]

    def find(self, name: str) -> int | None:
        name = name.lower()
        for i, e in enumerate(self.effects):
            if e.key == name or e.title.lower().startswith(name):
                return i
        return None

    def switch(self, i: int, t: float):
        i %= len(self.effects)
        if i == self.idx:
            return
        self.post.copy(self.out.tex, self.prev)
        self.has_prev = True
        self.idx = i
        self.switch_t = t
        self.fx.enter()

    def frame(self, dt: float, t: float, menu_open: bool = False):
        self.t = t
        self.gl.t = t
        fx = self.fx
        inp = self.inputs
        hands = inp.hands
        if menu_open:            # hands drive the menu, not the effect
            inp.hands = []
        fx.update(inp, dt, t)
        fx.render(self.scene, inp, dt, t)
        inp.hands = hands
        self.post.run(self.scene.tex, self.final, **fx.post_params(dt))
        age = t - self.switch_t
        if self.has_prev and age < TRANSITION:
            self.post.transition(self.prev.tex, self.final.tex, self.out, age / TRANSITION)
        else:
            self.post.copy(self.final.tex, self.out)
        self.out.tex.build_mipmaps()

    def read_out(self) -> np.ndarray:
        img = np.frombuffer(self.out.tex.read(), np.uint8).reshape(VH, VW, 4)
        return cv2.cvtColor(np.ascontiguousarray(img[::-1]), cv2.COLOR_RGBA2BGR)


class Recorder:
    """MP4 writer on its own thread so encoding never stalls the renderer."""

    def __init__(self, path, fps=30.0):
        self.path = path
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (VW, VH))
        self.q: queue.Queue = queue.Queue(maxsize=120)
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while True:
            img = self.q.get()
            if img is None:
                break
            self.writer.write(img)

    def push(self, img):
        try:
            self.q.put_nowait(img)
        except queue.Full:
            pass

    def close(self):
        self.q.put(None)
        self.th.join(timeout=10)
        self.writer.release()


class App:
    def __init__(self, args):
        import glfw
        self.glfw = glfw
        self.args = args
        self.settings = load_settings()
        if not glfw.init():
            raise RuntimeError("Could not initialise GLFW (no display?).")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        mon = glfw.get_primary_monitor()
        vm = glfw.get_video_mode(mon)
        w, h = 1280, 720
        if vm is not None and (vm.size.width < 1400 or vm.size.height < 860):
            s = min(vm.size.width * 0.9 / 1280, vm.size.height * 0.85 / 720)
            w, h = int(1280 * s), int(720 * s)
        self.win = glfw.create_window(w, h, "AURA 2  ·  camera FX studio", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("Could not create an OpenGL 3.3 window.")
        if vm is not None:
            glfw.set_window_pos(self.win, (vm.size.width - w) // 2, max(30, (vm.size.height - h) // 2))
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.ctx = moderngl.create_context()
        self.core = Core(self.ctx)
        self.gl = self.core.gl
        self.p_splash = self.gl.prog(SPLASH)
        self.p_present = self.gl.prog(PRESENT)
        self.p_backdrop = self.gl.prog(BACKDROP)
        self.keys: list[str] = []
        self.click = None
        self.letterbox = (0, 0, w, h, w, h)
        self.fullscreen = False
        self.win_rect = None
        self.shot = False
        self.shot_flash = 0.0
        self.rec: Recorder | None = None
        self.rec_start = 0.0
        self.rec_frames = 0
        self.cam = None
        self.worker = None
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_mouse_button_callback(self.win, self._on_mouse)
        self.t0 = time.perf_counter()

    # ------------------------------------------------------------------ input callbacks
    def _on_key(self, win, key, scancode, action, mods):
        glfw = self.glfw
        if action == glfw.REPEAT and key not in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            return
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        names = {glfw.KEY_SPACE: " ", glfw.KEY_ESCAPE: "esc", glfw.KEY_TAB: "tab", glfw.KEY_LEFT: "left",
                 glfw.KEY_RIGHT: "right", glfw.KEY_F11: "f11", glfw.KEY_ENTER: "enter"}
        if key in names:
            k = names[key]
        elif glfw.KEY_A <= key <= glfw.KEY_Z:
            k = chr(key).lower()
        elif glfw.KEY_0 <= key <= glfw.KEY_9:
            k = chr(key)
        elif glfw.KEY_KP_0 <= key <= glfw.KEY_KP_9:
            k = str(key - glfw.KEY_KP_0)
        else:
            return
        self.keys.append(k)

    def _on_mouse(self, win, button, action, mods):
        glfw = self.glfw
        if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS:
            return
        cx, cy = glfw.get_cursor_pos(win)
        ww, wh = glfw.get_window_size(win)
        x, y, w, h, fbw, fbh = self.letterbox
        if ww <= 0 or wh <= 0 or w <= 0:
            return
        fx, fy = cx * fbw / ww, cy * fbh / wh
        top = fbh - y - h
        self.click = ((fx - x) / w * VW, (fy - top) / h * VH)

    def _toggle_fullscreen(self):
        glfw = self.glfw
        if not self.fullscreen:
            self.win_rect = (*glfw.get_window_pos(self.win), *glfw.get_window_size(self.win))
            mon = glfw.get_primary_monitor()
            vm = glfw.get_video_mode(mon)
            glfw.set_window_monitor(self.win, mon, 0, 0, vm.size.width, vm.size.height, vm.refresh_rate)
        else:
            x, y, w, h = self.win_rect
            glfw.set_window_monitor(self.win, None, x, y, w, h, 0)
        glfw.swap_interval(1)
        self.fullscreen = not self.fullscreen

    # ------------------------------------------------------------------ presenting
    def _present(self, ui_fn=None, backdrop=0.0):
        glfw = self.glfw
        fbw, fbh = glfw.get_framebuffer_size(self.win)
        if fbw <= 0 or fbh <= 0:
            return
        s = min(fbw / VW, fbh / VH)
        w, h = int(VW * s), int(VH * s)
        x, y = (fbw - w) // 2, (fbh - h) // 2
        self.letterbox = (x, y, w, h, fbw, fbh)
        scr = self.ctx.screen
        scr.viewport = (0, 0, fbw, fbh)
        scr.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        scr.viewport = (x, y, w, h)
        gl = self.gl
        gl.blend(None)
        if backdrop > 0:
            gl.run(self.p_backdrop, scr, {"u_src": self.core.out.tex}, u_e=float(backdrop))
        else:
            gl.run(self.p_present, scr, {"u_src": self.core.out.tex})
        if ui_fn is not None:
            self.core.ui.begin(scr, s)
            ui_fn(self.core.ui)
        glfw.swap_buffers(self.win)

    # ------------------------------------------------------------------ loading screen
    def _load(self):
        glfw = self.glfw
        core = self.core
        state = {"stage": "opening camera", "p": 0.05, "done": False, "err": None, "vision": None}

        def work():
            try:
                from studio.camera import Camera
                from studio.tracking import Vision
                self.cam = Camera(self.args.cam, preferred=self.settings.get("camera"), max_width=1280)
                print(f"[aura] using camera {self.cam.index}")
                if self.cam.read(3.0) is None:
                    raise RuntimeError("Camera opened but returned no frames.")
                if self.args.cam is None and self.cam.status == "live" and self.settings.get("camera") != self.cam.index:
                    self.settings["camera"] = self.cam.index
                    try:
                        SETTINGS.write_text(json.dumps(self.settings, indent=2))
                    except OSError:
                        pass
                state["stage"], state["p"] = "loading hand tracking", 0.35
                vision = Vision(TW, TH)
                vision.full_mask = False
                vision.load("hands")
                state["stage"], state["p"] = "loading body segmentation", 0.65
                vision.load("seg")
                state["vision"] = vision
                state["stage"], state["p"] = "ready", 1.0
            except Exception as e:  # surfaced below
                state["err"] = e
            state["done"] = True

        th = threading.Thread(target=work, daemon=True)
        th.start()
        start = time.perf_counter()
        shown = 0.0
        building = True
        while True:
            glfw.poll_events()
            if glfw.window_should_close(self.win) or "esc" in self.keys or "q" in self.keys:
                raise SystemExit(0)
            self.keys.clear()
            t = time.perf_counter() - start
            if building:
                building = core.build_next()
            built = len(core.effects) / len(EFFECTS)
            target = state["p"] * 0.6 + built * 0.4
            shown += (target - shown) * 0.12
            label = state["stage"] if not building or state["stage"] != "ready" else "compiling shaders"
            self.gl.t = t
            self.gl.blend(None)
            self.gl.run(self.p_splash, core.scene, u_p=float(min(shown, 1.0)))
            core.post.run(core.scene.tex, core.out, bloom=1.3, vig=0.5, ca=0.6, grain=0.03)
            core.out.tex.build_mipmaps()
            a = min(1.0, t / 0.6)

            def ui_fn(ui, label=label, a=a, t=t):
                ui.text("AURA", 640, 372, 110, anchor=(0.5, 0.5), weight="Bold", spacing=28, alpha=a,
                        glow=12, glow_col=(110, 160, 255))
                ui.text("2 . 0", 640, 448, 16, color=(0.6, 0.75, 1.0), anchor=(0.5, 0.5), kind="monob", alpha=a)
                ui.text(label.upper() + " ...", 640, 600, 14, color=(0.75, 0.8, 0.9), anchor=(0.5, 0.5),
                        weight="Bold", spacing=4, alpha=a * (0.6 + 0.4 * abs(np.sin(t * 2.5))))
                ui.text("camera FX studio  ·  8 GPU effects", 640, 640, 14, color=(0.55, 0.6, 0.7),
                        anchor=(0.5, 0.5), kind="body", alpha=a)

            self._present(ui_fn)
            if state["err"] is not None:
                raise state["err"]
            if state["done"] and not building and t > 1.6 and shown > 0.97:
                break
        print("[aura] models loaded")
        self.worker = Worker(self.cam, state["vision"], self.t0)
        core.inputs.worker = self.worker

    # ------------------------------------------------------------------ capture
    def _screenshot(self):
        CAPTURES.mkdir(exist_ok=True)
        name = f"aura_{self.core.fx.key}_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(CAPTURES / name), self.core.read_out())
        self.shot_flash = 1.0
        self.core.toast(f"Saved captures/{name}")

    def _toggle_record(self):
        if self.rec is None:
            CAPTURES.mkdir(exist_ok=True)
            self.rec = Recorder(CAPTURES / f"aura_{datetime.now():%Y%m%d_%H%M%S}.mp4")
            self.rec_start = time.perf_counter()
            self.rec_frames = 0
            self.core.toast("Recording started  ·  R to stop")
        else:
            rec, self.rec = self.rec, None
            rec.close()
            self.core.toast(f"Saved captures/{rec.path.name}")

    def _record(self, now):
        target = int((now - self.rec_start) * 30.0) + 1
        if self.rec_frames >= target:
            return
        img = self.core.read_out()
        while self.rec_frames < target:
            self.rec.push(img)
            self.rec_frames += 1

    # ------------------------------------------------------------------ keys
    def _handle_key(self, k, t) -> bool:
        core = self.core
        hud = core.hud
        if k == "esc":
            if hud.menu_open:
                hud.menu_open = False
                return True
            return False
        if k == "q":
            return False
        if k in ("tab", "m"):
            if hud.menu_open:
                hud.menu_open = False
            else:
                hud.open_menu(t)
        elif k.isdigit():
            if k != "0" and int(k) <= len(core.effects):
                hud.menu_open = False
                core.switch(int(k) - 1, t)
        elif k == "left":
            core.switch(core.idx - 1, t)
        elif k == "right":
            core.switch(core.idx + 1, t)
        elif k == "s":
            self.shot = True
        elif k == "r":
            self._toggle_record()
        elif k == "h":
            hud.visible = not hud.visible
        elif k in ("f", "f11"):
            self._toggle_fullscreen()
        else:
            core.fx.on_key(k)
        return True

    def _camera_warning(self, ui, t):
        inp = self.core.inputs
        frozen = self.cam is not None and self.cam.status == "frozen"
        if inp.dark_time < 1.0 and not frozen:
            return
        if frozen:
            head = f"CAMERA {self.cam.index} IS SHOWING A STILL IMAGE"
            body = "That looks like a virtual camera (e.g. OBS). Start with  --cam 0  to pick your webcam."
        else:
            head = "YOUR WEBCAM IS SENDING BLACK FRAMES"
            body = "Open the privacy shutter on the camera, or press your laptop's camera key."
        a = 0.75 + 0.25 * np.sin(t * 3)
        ui.rect(640 - 360, 268, 720, 124, (0.04, 0.04, 0.06, 0.88), radius=22, border=(1.0, 0.45, 0.4, 0.8), bw=1.5)
        ui.text(head, 640, 306, 22, color=(1.0, 0.6, 0.55), anchor=(0.5, 0.5), weight="Bold", spacing=2, alpha=a)
        ui.text(body, 640, 344, 16, anchor=(0.5, 0.5), kind="body")
        ui.text("it will appear here automatically", 640, 370, 13, color=(0.65, 0.68, 0.75), anchor=(0.5, 0.5),
                kind="body")

    # ------------------------------------------------------------------ main loop
    def run(self):
        glfw = self.glfw
        try:
            self._load()
            core = self.core
            if self.args.mode:
                i = core.find(self.args.mode)
                if i is not None:
                    core.idx = i
            core.fx.enter()
            core.switch_t = time.perf_counter() - self.t0
            prev = time.perf_counter()
            fps = 60.0
            last_demo = prev
            stats: dict[str, list] = {}
            bench_start = prev
            while not glfw.window_should_close(self.win):
                glfw.poll_events()
                now = time.perf_counter()
                dt = min(0.1, max(1e-3, now - prev))
                prev = now
                t = now - self.t0
                if self.worker.error is not None:
                    raise self.worker.error
                keys, self.keys = self.keys, []
                if not all(self._handle_key(k, t) for k in keys):
                    break
                hud = core.hud
                fx = core.fx
                needs = set(fx.needs)
                if "hands" not in needs:
                    needs.add("hands_lite")
                if hud.menu_open:
                    needs.add("hands")
                self.worker.needs = needs
                core.inputs.update(dt, t)
                core.frame(dt, t, menu_open=hud.menu_open)
                if self.shot:
                    self.shot = False
                    self._screenshot()
                if self.rec is not None:
                    self._record(now)
                fps += (1.0 / dt - fps) * 0.05
                stats.setdefault(fx.key, []).append(dt)
                if self.args.demo and now - last_demo > self.args.demo:
                    last_demo = now
                    core.switch(core.idx + 1, t)
                if self.args.benchmark and now - bench_start > self.args.benchmark:
                    break

                click, self.click = self.click, None
                rec_t = (now - self.rec_start) if self.rec is not None else None
                self.shot_flash *= np.exp(-dt * 6)
                menu_e = min(1.0, (t - hud.menu_t) / 0.3) if hud.menu_open else 0.0
                action = [None]

                def ui_fn(ui, fx=fx, dt=dt, t=t, fps=fps, rec_t=rec_t, click=click):
                    action[0] = hud.draw(fx, core.idx, len(core.effects), core.inputs.hands, dt, t, fps, rec_t,
                                         t - core.switch_t, click)
                    self._camera_warning(ui, t)
                    if self.shot_flash > 0.01:
                        ui.rect(0, 0, VW, VH, (1, 1, 1, 0.6 * self.shot_flash))

                self._present(ui_fn, backdrop=menu_e)
                kind, val = action[0] or (None, None)
                if kind == "select":
                    core.switch(val, t)
                elif kind == "menu":
                    if hud.menu_open:
                        hud.menu_open = False
                    else:
                        hud.open_menu(t)
            if self.args.benchmark:
                print("[aura] benchmark (avg FPS per effect):")
                for k, v in stats.items():
                    v = v[5:] or v
                    print(f"   {k:10s} {len(v) / max(sum(v), 1e-6):6.1f} fps  ({len(v)} frames)")
        finally:
            if self.rec is not None:
                self.rec.close()
            if self.worker is not None:
                self.worker.stop()
            if self.cam is not None:
                self.cam.release()
            glfw.terminate()
