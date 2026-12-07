"""Thin moderngl helpers: shader cache, fullscreen passes, render targets, ping-pong buffers, GLSL library."""
from __future__ import annotations

import moderngl
import numpy as np

FS_VERT = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() { v_uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

# Prepended to every fragment shader. Convention: v_uv is GL uv (origin bottom-left).
# Uploaded images (camera, mask) have row 0 = top, so they are sampled with y flipped.
LIB = """
#version 330
uniform vec2 u_res;
uniform float u_aspect;
uniform float u_time;
in vec2 v_uv;
out vec4 f_color;
const float PI = 3.14159265;
const float TAU = 6.28318531;
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec2 hash22(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3. - 2. * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), u.x), mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) { float a = .5, s = 0.; for (int i = 0; i < 5; i++) { s += a * vnoise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= .5; } return s; }
float fbm3(vec2 p) { float a = .5, s = 0.; for (int i = 0; i < 3; i++) { s += a * vnoise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= .5; } return s; }
vec3 hsv2rgb(vec3 c) { vec3 p = abs(fract(c.xxx + vec3(1., 2. / 3., 1. / 3.)) * 6. - 3.); return c.z * mix(vec3(1.), clamp(p - 1., 0., 1.), c.y); }
vec3 srgb2lin(vec3 c) { return pow(max(c, 0.), vec3(2.2)); }
vec2 asp(vec2 v) { return vec2(v.x * u_aspect, v.y); }
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
"""

CAM = """
uniform sampler2D u_cam;
vec3 cam(vec2 uv) { return srgb2lin(textureLod(u_cam, vec2(uv.x, 1.0 - uv.y), 0.0).bgr); }
vec3 camLod(vec2 uv, float l) { return srgb2lin(textureLod(u_cam, vec2(uv.x, 1.0 - uv.y), l).bgr); }
"""

MASK = """
uniform sampler2D u_mask;
float maskAt(vec2 uv, float lod) { return textureLod(u_mask, vec2(uv.x, 1.0 - uv.y), lod).r; }
"""


class Target:
    def __init__(self, ctx, size, comps=4, dtype="f2", linear=True, repeat=False):
        self.size = size
        self.tex = ctx.texture(size, comps, dtype=dtype)
        f = moderngl.LINEAR if linear else moderngl.NEAREST
        self.tex.filter = (f, f)
        self.tex.repeat_x = self.tex.repeat_y = repeat
        self.fbo = ctx.framebuffer(color_attachments=[self.tex])

    def clear(self, *c):
        self.fbo.clear(*(c or (0, 0, 0, 0)))

    def release(self):
        self.fbo.release()
        self.tex.release()


class PingPong:
    def __init__(self, ctx, size, comps=4, dtype="f2", linear=True):
        self.a = Target(ctx, size, comps, dtype, linear)
        self.b = Target(ctx, size, comps, dtype, linear)
        self.size = size

    @property
    def read(self) -> Target:
        return self.a

    @property
    def write(self) -> Target:
        return self.b

    def swap(self):
        self.a, self.b = self.b, self.a

    def clear(self, *c):
        self.a.clear(*c)
        self.b.clear(*c)


class GL:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.t = 0.0
        self._vbo = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes())
        self._progs: dict = {}
        self._vaos: dict = {}

    # ------------------------------------------------------------------ programs
    def prog(self, frag: str, vert: str = FS_VERT, lib: bool = True) -> moderngl.Program:
        key = (vert, frag, lib)
        p = self._progs.get(key)
        if p is None:
            p = self.ctx.program(vertex_shader=vert, fragment_shader=(LIB + frag) if lib else frag)
            self._progs[key] = p
        return p

    def _vao(self, prog):
        v = self._vaos.get(id(prog))
        if v is None:
            v = self.ctx.vertex_array(prog, [(self._vbo, "2f", "in_pos")])
            self._vaos[id(prog)] = v
        return v

    @staticmethod
    def set(prog, **uniforms):
        for k, v in uniforms.items():
            if k not in prog:
                continue
            u = prog[k]
            if isinstance(v, np.ndarray):
                data = v.astype("f4" if v.dtype.kind == "f" else "i4")
                u.write(data.tobytes())
            elif isinstance(v, bool):
                u.value = int(v)
            else:
                u.value = v

    def bind(self, prog, textures: dict):
        unit = 0
        for name, tex in textures.items():
            if name in prog:
                tex.use(unit)
                prog[name].value = unit
                unit += 1

    def run(self, prog, target, textures: dict | None = None, **uniforms):
        """Fullscreen pass into target (Target, Framebuffer or ctx.screen)."""
        fbo = target.fbo if isinstance(target, Target) else target
        fbo.use()
        w, h = fbo.viewport[2], fbo.viewport[3]
        uniforms.setdefault("u_res", (float(w), float(h)))
        uniforms.setdefault("u_aspect", w / h)
        uniforms.setdefault("u_time", self.t)
        self.bind(prog, textures or {})
        self.set(prog, **uniforms)
        self._vao(prog).render(moderngl.TRIANGLES, vertices=3)

    # ------------------------------------------------------------------ state
    def blend(self, mode: str | None):
        ctx = self.ctx
        if mode is None:
            ctx.disable(moderngl.BLEND)
            return
        ctx.enable(moderngl.BLEND)
        ctx.blend_equation = moderngl.FUNC_ADD
        if mode == "add":
            ctx.blend_func = moderngl.ONE, moderngl.ONE
        elif mode == "premul":
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        elif mode == "alpha":
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def texture(self, size, comps, dtype="f1", data=None, linear=True, mipmap=False):
        t = self.ctx.texture(size, comps, data=data, dtype=dtype)
        if mipmap:
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        else:
            f = moderngl.LINEAR if linear else moderngl.NEAREST
            t.filter = (f, f)
        t.repeat_x = t.repeat_y = False
        return t
