"""The projector's picture: the scene through the corner pin, the user's masks, the dark disc
over the ball, the color guard, dimming while the ball is lost, and the setup patterns.

Everything here is in the projector's frame (x right, y down, 0..1), drawn at the output
window's size. Images uploaded here (patterns, masks, guides) are stored rows top first and
sampled with y down, so they need no flipping; the scene comes from GL (rows bottom first).
"""
from __future__ import annotations

import cv2
import moderngl
import numpy as np

from ..render.gl import GL

PROJECTOR_FS = """#version 330
uniform sampler2D canvas;      // the scene, as rendered (rows bottom first)
uniform sampler2D card;        // test card or setup pattern (rows top first)
uniform sampler2D masks;       // the user's masks: 1 = light, 0 = none (rows top first)
uniform sampler2D overlay;     // guides for editing (RGBA, rows top first)
uniform int source;            // 0 scene, 1 test card through the corner pin, 2 pattern, 3 solid color
uniform vec3 solid;
uniform mat3 warp_inv;         // view -> picture, both x right, y down, 0..1
uniform sampler2D view;        // projector -> view (rg) and on the wall (b), rows top first (pov.py)
uniform float use_view;        // 0: the view is the projector's own
uniform vec2 size;             // pixels
uniform vec4 seg;              // ball mask from (x, y) to (z, w), projector coordinates
uniform vec4 shape;            // radius px, feather px, amount 0..1, outline width px (0 = none)
uniform vec4 guard[4];         // output hue center, half width, saturation floor, brightness floor
uniform float dim;
uniform float use_masks;
uniform float use_overlay;
uniform vec4 marker;           // debug cross: x, y, half length px, on
uniform vec3 mark_color;       // the cross and the mask outline: a color the camera won't take for the ball
in vec2 uv;
out vec4 color;

vec3 rgb2hsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-10)), d / (q.x + 1e-10), q.x);
}

vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

// Hues the camera could take for the ball move to the nearer edge of their band
// (sfere/projection/colors.py: push_hue is the same rule for palettes).
vec3 guarded(vec3 c) {
    vec3 hsv = rgb2hsv(clamp(c, 0.0, 1.0));
    bool moved = false;
    for (int i = 0; i < 4; i++) {
        vec4 g = guard[i];
        if (g.y <= 0.0) continue;
        float d = hsv.x - g.x;
        d -= floor(d + 0.5);
        if (abs(d) >= g.y) continue;
        float w = smoothstep(g.z * 0.6, g.z * 0.8, hsv.y) * smoothstep(g.w * 0.6, g.w * 0.8, hsv.z);
        if (w <= 0.0) continue;
        float edge = g.x + (g.y + 0.004) * (d >= 0.0 ? 1.0 : -1.0);
        float delta = edge - hsv.x;
        delta -= floor(delta + 0.5);
        hsv.x = fract(hsv.x + delta * w);
        moved = true;
    }
    return moved ? hsv2rgb(hsv) : c;
}

void main() {
    vec2 p = vec2(uv.x, 1.0 - uv.y);
    if (source == 2) { color = vec4(texture(card, p).rgb, 1.0); return; }
    if (source == 3) { color = vec4(solid, 1.0); return; }
    vec2 pv = p;
    if (use_view > 0.5) {
        vec3 g = texture(view, p).rgb;
        pv = g.b > 0.5 ? g.rg : vec2(-10.0);
    }
    vec3 q = warp_inv * vec3(pv, 1.0);
    vec2 c = q.xy / q.z;
    vec3 col = vec3(0.0);
    if (q.z > 0.0 && c.x >= 0.0 && c.x <= 1.0 && c.y >= 0.0 && c.y <= 1.0)
        col = source == 1 ? texture(card, c).rgb : texture(canvas, vec2(c.x, 1.0 - c.y)).rgb;
    col = guarded(col);
    if (use_masks > 0.5) col *= texture(masks, p).r;
    vec2 px = p * size;
    vec2 a = seg.xy * size, ab = seg.zw * size - a;
    float t = clamp(dot(px - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    float dist = length(px - a - ab * t);
    col *= 1.0 - shape.z * (1.0 - smoothstep(shape.x, shape.x + max(shape.y, 1e-3), dist));
    col *= dim;
    if (shape.w > 0.0 && abs(dist - shape.x) < shape.w) col = mark_color;
    if (marker.w > 0.5) {
        vec2 d = abs(px - marker.xy * size);
        if ((d.x < 1.5 && d.y < marker.z) || (d.y < 1.5 && d.x < marker.z)) col = mark_color;
    }
    if (use_overlay > 0.5) {
        vec4 o = texture(overlay, p);
        col = mix(col, guarded(o.rgb), o.a);
    }
    color = vec4(col, 1.0);
}
"""

MASK_RES = 1024      # width of the rasterized user masks


class ProjectorOutput:
    """Draws the projector's picture; holds the textures it needs (uploaded only when they change)."""

    def __init__(self, gl: GL):
        self.gl = gl
        self.prog = gl.program(PROJECTOR_FS)
        ctx = gl.ctx
        self._white = ctx.texture((1, 1), 1, data=b"\xff")
        self._clear = ctx.texture((1, 1), 4, data=b"\x00\x00\x00\x00")
        self._tex: dict[str, moderngl.Texture] = {}
        self._keys: dict[str, object] = {}

    def _upload(self, slot: str, key, img: np.ndarray, nearest: bool = False) -> moderngl.Texture:
        """A texture for `slot`, uploaded again only when `key` changes."""
        tex = self._tex.get(slot)
        if tex is not None and self._keys.get(slot) is key:
            return tex
        if slot == "card" and img.ndim == 2:      # a grey pattern: a one-channel texture would show red
            img = np.repeat(img[..., None], 3, 2)
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        comps = 1 if img.ndim == 2 else img.shape[2]
        if tex is None or tex.size != (w, h) or tex.components != comps:
            if tex is not None:
                tex.release()
            tex = self.gl.ctx.texture((w, h), comps)
            tex.repeat_x = tex.repeat_y = False
            self._tex[slot] = tex
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST) if nearest else (moderngl.LINEAR, moderngl.LINEAR)
        tex.write(img.tobytes(), alignment=1)
        self._keys[slot] = key
        return tex

    def masks_texture(self, polys: list, aspect: float, allow: np.ndarray | None = None) -> moderngl.Texture:
        key = (repr(polys), id(allow))
        if self._keys.get("masks_repr") != key:
            w = MASK_RES
            h = max(8, int(round(w / max(aspect, 1e-3))))
            img = np.full((h, w), 255, np.uint8) if allow is None else \
                cv2.resize(allow, (w, h), interpolation=cv2.INTER_LINEAR)
            for poly in polys:
                pts = np.round(np.asarray(poly, np.float64) * (w * 16, h * 16)).astype(np.int32)
                if len(pts) >= 3:
                    cv2.fillPoly(img, [pts], 0, cv2.LINE_AA, shift=4)
            self._keys["masks_repr"] = key
            self._mask_img = img
        return self._upload("masks", self._mask_img, self._mask_img)

    def draw(self, size: tuple[int, int], canvas: moderngl.Texture | None, *, source: int = 0, solid=(0, 0, 0),
             card: np.ndarray | None = None, card_nearest: bool = False, warp_inv=np.eye(3), masks=None,
             mask_aspect: float = 16 / 9, allow: np.ndarray | None = None, overlay: np.ndarray | None = None,
             seg=(0, 0, 0, 0), shape=(0, 0, 0, 0),
             guard=(), dim: float = 1.0, marker=(0, 0, 0, 0), mark_color=(1, 1, 1),
             view: np.ndarray | None = None) -> None:
        """Into whatever framebuffer is bound, at `size` pixels."""
        u = {"source": int(source), "solid": tuple(float(x) for x in solid[:3]),
             "warp_inv": tuple(float(x) for x in np.asarray(warp_inv, np.float64).T.ravel()),
             "size": (float(size[0]), float(size[1])), "seg": tuple(float(x) for x in seg),
             "shape": tuple(float(x) for x in shape), "dim": float(dim), "marker": tuple(float(x) for x in marker),
             "mark_color": tuple(float(x) for x in mark_color[:3])}
        g = [tuple(b) for b in guard][:4]
        u["guard"] = [x for b in g + [(0.0, 0.0, 0.0, 0.0)] * (4 - len(g)) for x in b]
        u["canvas"] = canvas if canvas is not None else self._white
        u["card"] = self._upload("card", card, card, card_nearest) if card is not None else self._white
        u["use_masks"] = 1.0 if masks or allow is not None else 0.0
        u["masks"] = self.masks_texture(masks or [], mask_aspect, allow) if u["use_masks"] else self._white
        u["use_view"] = 1.0 if view is not None else 0.0
        u["view"] = self._view_texture(view) if view is not None else self._white
        u["use_overlay"] = 1.0 if overlay is not None else 0.0
        u["overlay"] = self._upload("overlay", overlay, overlay) if overlay is not None else self._clear
        self.gl.ctx.disable(moderngl.BLEND)
        self.gl.draw_quad(self.prog, **u)

    def _view_texture(self, grid: np.ndarray) -> moderngl.Texture:
        tex = self._tex.get("view")
        if tex is not None and self._keys.get("view") is grid:
            return tex
        h, w = grid.shape[:2]
        if tex is None or tex.size != (w, h):
            if tex is not None:
                tex.release()
            tex = self.gl.ctx.texture((w, h), 3, dtype="f4")
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tex["view"] = tex
        tex.write(np.ascontiguousarray(grid, np.float32).tobytes())
        self._keys["view"] = grid
        return tex

    def release(self):
        for t in self._tex.values():
            t.release()
        self._tex.clear()
        self._white.release()
        self._clear.release()
