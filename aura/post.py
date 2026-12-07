"""HDR post-processing: physically-styled bloom chain, ACES tonemap, chromatic aberration, grain, shake, flash."""
from __future__ import annotations

from .glcore import GL, Target

DOWN = """
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform int u_first;
uniform float u_thresh;
vec3 s(vec2 o) { return texture(u_src, v_uv + o * u_texel).rgb; }
void main() {
    vec3 a = s(vec2(-2, 2)), b = s(vec2(0, 2)), c = s(vec2(2, 2));
    vec3 d = s(vec2(-2, 0)), e = s(vec2(0, 0)), f = s(vec2(2, 0));
    vec3 g = s(vec2(-2, -2)), h = s(vec2(0, -2)), i = s(vec2(2, -2));
    vec3 j = s(vec2(-1, 1)), k = s(vec2(1, 1)), l = s(vec2(-1, -1)), m = s(vec2(1, -1));
    vec3 col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    if (u_first == 1) {
        float br = max(col.r, max(col.g, col.b));
        float knee = 0.5;
        float soft = clamp(br - u_thresh + knee, 0., 2. * knee);
        soft = soft * soft / (4. * knee + 1e-4);
        float w = max(soft, br - u_thresh) / max(br, 1e-4);
        col = min(col * w, vec3(30.));
    }
    f_color = vec4(col, 1.);
}
"""

UP = """
uniform sampler2D u_src;
uniform vec2 u_texel;
vec3 s(vec2 o) { return texture(u_src, v_uv + o * u_texel).rgb; }
void main() {
    vec3 c = (s(vec2(-1, 1)) + s(vec2(1, 1)) + s(vec2(-1, -1)) + s(vec2(1, -1)))
           + (s(vec2(0, 1)) + s(vec2(0, -1)) + s(vec2(-1, 0)) + s(vec2(1, 0))) * 2. + s(vec2(0)) * 4.;
    f_color = vec4(c / 16., 1.);
}
"""

COMPOSITE = """
uniform sampler2D u_scene, u_bloom;
uniform float u_bloom_k, u_exposure, u_vig, u_ca, u_grain, u_flash;
uniform vec2 u_shake;
uniform vec3 u_flash_col;
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0., 1.); }
void main() {
    vec2 uv = v_uv + u_shake;
    vec2 dc = uv - 0.5;
    float ca = u_ca * dot(dc, dc);
    vec3 col = vec3(texture(u_scene, uv - dc * ca).r, texture(u_scene, uv).g, texture(u_scene, uv + dc * ca).b);
    col += texture(u_bloom, uv).rgb * u_bloom_k;
    col += u_flash_col * u_flash;
    col = aces(col * u_exposure);
    col = pow(col, vec3(1. / 2.2));
    float v = dot(dc * vec2(1.0, 1.25), dc * vec2(1.0, 1.25));
    col *= 1.0 - u_vig * smoothstep(0.1, 0.65, v);
    col += (hash12(uv * u_res + fract(u_time * 7.1) * 311.) - 0.5) * u_grain;
    f_color = vec4(col, 1.);
}
"""

TRANSITION = """
uniform sampler2D u_a, u_b;
uniform float u_e;
void main() {
    float k = 1.0 - u_e;
    vec2 uv = v_uv;
    float band = floor(uv.y * 24.0);
    float jit = (hash12(vec2(band, floor(u_time * 30.))) - 0.5) * 0.12 * k * step(0.55, hash12(vec2(band, 3.1)));
    uv.x += jit;
    float sp = 0.012 * k;
    vec3 a = vec3(texture(u_a, uv + vec2(sp, 0)).r, texture(u_a, uv).g, texture(u_a, uv - vec2(sp, 0)).b);
    vec3 b = vec3(texture(u_b, uv - vec2(sp, 0)).r, texture(u_b, uv).g, texture(u_b, uv + vec2(sp, 0)).b);
    float wipe = smoothstep(u_e * 1.3 - 0.3, u_e * 1.3, 1.0 - (v_uv.y * 0.6 + hash12(vec2(band, 1.0)) * 0.4));
    vec3 col = mix(a, b, clamp(u_e * 1.2 - wipe * 0.2, 0., 1.));
    col += vec3(0.4, 0.7, 1.0) * k * k * 0.25 * step(0.92, hash12(vec2(band, floor(u_time * 20.))));
    f_color = vec4(col, 1.);
}
"""

COPY = """
uniform sampler2D u_src;
void main() { f_color = vec4(texture(u_src, v_uv).rgb, 1.); }
"""


class Post:
    def __init__(self, gl: GL, W: int, H: int, levels: int = 6):
        self.gl = gl
        ctx = gl.ctx
        self.mips = []
        w, h = W, H
        for _ in range(levels):
            w, h = max(1, w // 2), max(1, h // 2)
            self.mips.append(Target(ctx, (w, h), 4, "f2"))
        self.p_down = gl.prog(DOWN)
        self.p_up = gl.prog(UP)
        self.p_comp = gl.prog(COMPOSITE)
        self.p_trans = gl.prog(TRANSITION)
        self.p_copy = gl.prog(COPY)

    def blur_source(self, level=2):
        return self.mips[min(level, len(self.mips) - 1)].tex

    def run(self, scene_tex, out, bloom=1.0, exposure=1.0, vig=0.35, ca=0.6, grain=0.035, flash=0.0,
            flash_col=(1.0, 1.0, 1.0), shake=(0.0, 0.0), thresh=0.85):
        gl = self.gl
        gl.blend(None)
        src = scene_tex
        for i, m in enumerate(self.mips):
            gl.run(self.p_down, m, {"u_src": src}, u_texel=(1.0 / src.size[0], 1.0 / src.size[1]),
                   u_first=1 if i == 0 else 0, u_thresh=thresh)
            src = m.tex
        gl.blend("add")
        for i in range(len(self.mips) - 1, 0, -1):
            s = self.mips[i].tex
            gl.run(self.p_up, self.mips[i - 1], {"u_src": s}, u_texel=(1.0 / s.size[0], 1.0 / s.size[1]))
        gl.blend(None)
        gl.run(self.p_comp, out, {"u_scene": scene_tex, "u_bloom": self.mips[0].tex}, u_bloom_k=bloom * 0.38,
               u_exposure=exposure, u_vig=vig, u_ca=ca * 0.02, u_grain=grain, u_flash=flash,
               u_flash_col=tuple(flash_col), u_shake=tuple(shake))

    def transition(self, a_tex, b_tex, out, e):
        self.gl.blend(None)
        self.gl.run(self.p_trans, out, {"u_a": a_tex, "u_b": b_tex}, u_e=float(e))

    def copy(self, src_tex, out):
        self.gl.blend(None)
        self.gl.run(self.p_copy, out, {"u_src": src_tex})
