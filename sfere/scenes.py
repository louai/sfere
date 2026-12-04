"""Scenes: named stacks of effects with a palette, post settings and bindings (PLAN.md §5.3, §5.5).

A binding drives an effect parameter from the music or the ball's motion:
    "bind": {"glow": ["audio.sub", 0.5, 2.0, 0.2]}   # source, value at 0, value at 1, smoothing (s)
Point parameters (ISF point2D) follow the ball automatically unless bound otherwise.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import math
import time

import moderngl
import numpy as np

from .ballfilter import BallState
from .fx.base import Effect, Frame, ScreenBall
from .fx.builtin import BUILTIN
from .fx.shaders import ShaderEffect, discover
from .render.gl import GL
from .render.post import MIX_FS, Pipeline


def hexrgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


PRESETS: list[dict] = [
    {
        "name": "Rave",
        "palette": ["#ff2bd6", "#7a2bff", "#2bd9ff", "#2bff88"],
        "post": {"decay": 0.86, "bloom": 1.1, "bloom_threshold": 0.5, "vignette": 0.4},
        "layers": [
            {"effect": "backdrop", "values": {"style": 1, "brightness": 0.05}},
            {"effect": "trail", "values": {"length": 0.7, "width": 0.03}},
            {"effect": "sparkles", "values": {"amount": 70, "feedback": 1}},
            {"effect": "ripples", "values": {"rings_per_beat": 2}},
            {"effect": "orb"},
            {"effect": "shockwave", "values": {"every_beats": 8}},
        ],
    },
    {
        "name": "Museum",
        "palette": ["#f2e6c9", "#c9d8f2", "#e8c9f2", "#c9f2e1"],
        "post": {"decay": 0.97, "bloom": 0.6, "bloom_threshold": 0.7, "vignette": 0.6, "exposure": 0.9},
        "layers": [
            {"effect": "backdrop", "values": {"style": 0, "brightness": 0.012}},
            {"effect": "constellation", "values": {"life": 8.0}},
            {"effect": "orb", "values": {"size": 1.6, "brightness": 0.7, "pulse": 0.2}},
        ],
        "bind": {"orb.brightness": ["audio.level", 0.5, 1.2, 0.3]},
    },
    {
        "name": "Cosmic",
        "palette": ["#3b1cff", "#00e1ff", "#ff6bf3", "#fff36b"],
        "post": {"decay": 0.9, "bloom": 1.0, "kaleido": 6, "kaleido_spin": 0.15, "zoom": 1.004},
        "layers": [
            {"effect": "backdrop", "values": {"style": 2, "brightness": 0.04}},
            {"effect": "orbiters", "values": {"count": 8}},
            {"effect": "spectrum", "values": {"radius": 2.6}},
            {"effect": "orb"},
        ],
        "bind": {"post.kaleido_spin": ["audio.bass", 0.05, 0.6, 0.5]},
    },
    {
        "name": "Ember Storm",
        "palette": ["#ff5a00", "#ffb000", "#ff2a2a", "#ffe08a"],
        "post": {"decay": 0.8, "bloom": 1.3, "bloom_threshold": 0.45, "hue_shift": 0.0},
        "layers": [
            {"effect": "embers", "values": {"rate": 900, "feedback": 1}},
            {"effect": "trail", "values": {"length": 0.35, "width": 0.018}},
            {"effect": "sparkles", "values": {"amount": 40, "gravity": 0.6}},
            {"effect": "orb", "values": {"size": 2.6}},
            {"effect": "shockwave", "values": {"every_beats": 4}},
        ],
        "bind": {"embers.rise": ["audio.sub", 0.1, 0.9, 0.2]},
    },
    {
        "name": "Light Painting",
        "palette": ["#00ffd5", "#ff00a8", "#ffe600", "#4d7cff"],
        "post": {"decay": 0.985, "bloom": 0.9, "hue_shift": 0.25, "vignette": 0.3},
        "layers": [
            {"effect": "trail", "values": {"length": 0.06, "width": 0.01, "speed_width": 2.5, "feedback": 1,
                                           "brightness": 0.35, "taper": 0.0}},
            {"effect": "orb", "values": {"size": 1.4}},
            {"effect": "ripples", "values": {"brightness": 0.6}},
        ],
    },
    {
        "name": "Neon Shaders",
        "palette": ["#ff3df2", "#3dfcff", "#b6ff3d", "#ff9d3d"],
        "post": {"decay": 0.8, "bloom": 1.0},
        "layers": [
            {"effect": "isf:hex_glow"},
            {"effect": "shadertoy:plasma_orb", "bind": {"glow": ["audio.sub", 0.6, 2.0, 0.15]}},
            {"effect": "isf:radial_burst", "bind": {"intensity": ["audio.bass", 0.3, 1.6, 0.1]}},
            {"effect": "isf:rgb_split"},
            {"effect": "orb", "values": {"size": 1.8}},
        ],
    },
    {
        "name": "Ink Tunnel",
        "palette": ["#7b5cff", "#00d2ff", "#ff5ca8", "#5cffb0"],
        "post": {"decay": 0.75, "bloom": 0.8},
        "layers": [
            {"effect": "shadertoy:tunnel"},
            {"effect": "shadertoy:ink_trails"},
            {"effect": "sparkles", "values": {"amount": 40}},
            {"effect": "orb"},
        ],
    },
    {
        # trails and sparks follow the ball's direction and speed; palette colors 1-4 are the
        # sub-bass, bass, mids and highs, and each glows with its band
        "name": "Slipstream",
        "palette": ["#ff2a6d", "#ff9e2a", "#2affc6", "#5a7bff"],
        "post": {"decay": 0.78, "bloom": 1.3, "bloom_threshold": 0.45, "vignette": 0.45},
        "layers": [
            {"effect": "backdrop", "values": {"style": 1, "brightness": 0.02}},
            {"effect": "band_trails"},
            {"effect": "velocity_sparks"},
            {"effect": "orb", "values": {"size": 1.3}},
        ],
        "bind": {"orb.brightness": ["audio.level", 0.6, 1.3, 0.1]},
    },
    # Made for front projection (sfere/projection), where the projector lights the performer and the
    # camera has to keep seeing the ball: the wall stays dark except where the ball goes; rings and
    # satellites frame the ball rather than cover it (it sits in a dark disc); glows, bloom and
    # exposure stay moderate; palettes keep clear of greens, the color of the green ball they were
    # tuned with (the projection's color guard takes care of other balls).
    {
        # rings on the beat and three slow satellites around a golden halo
        "name": "Halo",
        "palette": ["#ffd27a", "#ff9a3c", "#fff1d6", "#ff6b6b"],
        "post": {"decay": 0.86, "bloom": 0.8, "bloom_threshold": 0.55, "vignette": 0.5},
        "layers": [
            {"effect": "ripples", "values": {"speed": 0.35, "life": 1.6, "thickness": 0.035, "brightness": 1.0}},
            {"effect": "orbiters", "values": {"count": 3, "radius": 5.0, "bass_radius": 1.5, "beats_per_turn": 2.0,
                                              "size": 0.009}},
            {"effect": "orb", "values": {"size": 2.4, "brightness": 0.9, "pulse": 0.4}},
        ],
    },
    {
        # a long icy tail shedding embers that fall away
        "name": "Comet",
        "palette": ["#9fd3ff", "#4d7cff", "#c7a6ff", "#ffffff"],
        "post": {"decay": 0.82, "bloom": 0.9, "bloom_threshold": 0.5, "vignette": 0.5},
        "layers": [
            {"effect": "embers", "values": {"rate": 600, "idle_rate": 10, "life": 1.4, "rise": -0.08, "size": 0.006,
                                            "warmth": 0.6}},
            {"effect": "trail", "values": {"length": 1.2, "width": 0.02, "speed_width": 1.5, "color_spread": 0.5,
                                           "gap": 0.04}},
            {"effect": "orb", "values": {"size": 2.0, "brightness": 0.8, "pulse": 0.3}},
        ],
    },
    {
        # brush strokes that fade over a few seconds: thin when the ball is slow, broad when it's fast
        "name": "Calligraphy",
        "palette": ["#fff4e0", "#ffe2b0", "#ffd0c0", "#f0e6ff"],
        "post": {"decay": 0.99, "bloom": 0.5, "bloom_threshold": 0.6, "vignette": 0.4},
        "layers": [
            {"effect": "trail", "values": {"length": 0.06, "width": 0.003, "speed_width": 4.0, "brightness": 0.3,
                                           "taper": 0.0, "color_spread": 0.1, "gap": 0.03, "feedback": 1}},
            {"effect": "orb", "values": {"size": 1.6, "brightness": 0.4, "pulse": 0.0}},
        ],
    },
    {
        # gold sparks thrown along the ball's path, a burst on every beat
        "name": "Sparkler",
        "palette": ["#fff0b3", "#ffc14d", "#ff8a3d", "#ffffff"],
        "post": {"decay": 0.72, "bloom": 1.0, "bloom_threshold": 0.5, "vignette": 0.45},
        "layers": [
            {"effect": "velocity_sparks", "values": {"rate": 1800, "carry": 0.6, "spread": 0.7, "kick": 0.35,
                                                     "life": 0.6, "drag": 2.5, "streak": 0.035, "width": 0.0025,
                                                     "glow": 1.5, "base": 0.5}},
            {"effect": "sparkles", "values": {"amount": 30, "speed": 0.5, "life": 0.8, "gravity": -0.8, "size": 0.008}},
            {"effect": "orb", "values": {"size": 1.6, "brightness": 0.7, "pulse": 0.3}},
        ],
    },
    {
        # the music made visible: thin rings on every beat and a glow that breathes with the sub-bass
        "name": "Pulse",
        "palette": ["#ff2bd6", "#9b5cff", "#3d7bff", "#ff3d5a"],
        "post": {"decay": 0.8, "bloom": 0.9, "bloom_threshold": 0.55, "vignette": 0.55},
        "layers": [
            {"effect": "ripples", "values": {"speed": 0.6, "life": 1.5, "thickness": 0.02, "brightness": 1.1,
                                             "rings_per_beat": 2}},
            {"effect": "orb", "values": {"size": 2.2, "brightness": 0.7, "pulse": 1.2}},
        ],
    },
    {
        # slow amber lights drifting off the ball, others circling far out
        "name": "Fireflies",
        "palette": ["#ffcf6b", "#ffb347", "#ffe7a3", "#ff8f6b"],
        "post": {"decay": 0.9, "bloom": 1.0, "bloom_threshold": 0.45, "vignette": 0.6},
        "layers": [
            {"effect": "embers", "values": {"rate": 120, "idle_rate": 35, "life": 3.5, "rise": 0.06, "size": 0.005,
                                            "warmth": 0.11}},
            {"effect": "sparkles", "values": {"amount": 10, "speed": 0.15, "life": 2.5, "gravity": 0.03, "size": 0.007,
                                              "on_beat": 0, "on_onset": 0, "on_subdivision": 1}},
            {"effect": "orbiters", "values": {"count": 5, "radius": 6.0, "bass_radius": 2.0, "beats_per_turn": 8.0,
                                              "size": 0.006}},
            {"effect": "orb", "values": {"size": 2.0, "brightness": 0.6, "pulse": 0.3}},
        ],
    },
    {
        # four long ribbons, one per band of the music, fanning out as the ball speeds up
        "name": "Silk",
        "palette": ["#ff4fa3", "#a46bff", "#4f8bff", "#ffb14f"],
        "post": {"decay": 0.8, "bloom": 0.7, "bloom_threshold": 0.55, "vignette": 0.5},
        "layers": [
            {"effect": "band_trails", "values": {"length": 2.2, "width": 0.0035, "spacing": 0.014, "speed_spread": 2.5,
                                                 "glow": 1.8, "base": 0.15, "taper": 0.9, "gap": 0.05}},
            {"effect": "orb", "values": {"size": 1.8, "brightness": 0.6, "pulse": 0.3}},
        ],
    },
    {
        # bursts on the beat that fall as streaks, with a light rain of embers
        "name": "Meteor Shower",
        "palette": ["#ffffff", "#9fc5ff", "#b48cff", "#ff8fd0"],
        "post": {"decay": 0.8, "bloom": 0.9, "bloom_threshold": 0.5, "vignette": 0.5},
        "layers": [
            {"effect": "sparkles", "values": {"amount": 45, "speed": 0.35, "life": 1.8, "gravity": -1.4, "size": 0.009,
                                              "feedback": 1}},
            {"effect": "embers", "values": {"rate": 250, "idle_rate": 20, "life": 1.6, "rise": -0.6, "size": 0.005,
                                            "warmth": 0.62}},
            {"effect": "trail", "values": {"length": 0.3, "width": 0.012, "color_spread": 0.2, "gap": 0.04}},
            {"effect": "orb", "values": {"size": 1.8, "brightness": 0.7}},
        ],
    },
    {
        # the path's echoes turn and spread out across the wall
        "name": "Vortex",
        "palette": ["#8f5bff", "#3d6bff", "#ff4fc8", "#ffb38a"],
        "post": {"decay": 0.93, "bloom": 0.8, "bloom_threshold": 0.55, "vignette": 0.55, "zoom": 1.006,
                 "rotate": 0.35},
        "layers": [
            {"effect": "trail", "values": {"length": 0.1, "width": 0.008, "speed_width": 2.0, "brightness": 0.5,
                                           "taper": 0.0, "gap": 0.03, "feedback": 1}},
            {"effect": "sparkles", "values": {"amount": 15, "speed": 0.6, "life": 1.0, "size": 0.007, "feedback": 1}},
            {"effect": "orb", "values": {"size": 1.8, "brightness": 0.6}},
        ],
    },
    {
        # a dotted line of stars where the ball has been, and a ring when it stops
        "name": "Breadcrumbs",
        "palette": ["#ffffff", "#ffd59a", "#ffa8c8", "#a8c4ff"],
        "post": {"decay": 0.85, "bloom": 0.6, "bloom_threshold": 0.6, "vignette": 0.5},
        "layers": [
            {"effect": "constellation", "values": {"interval": 0.05, "life": 3.0, "link": 0.0, "star_size": 0.006,
                                                   "line_width": 0.0005, "brightness": 1.0}},
            {"effect": "ripples", "values": {"on_beat": 0, "on_stall": 1, "brightness": 0.8, "speed": 0.4}},
            {"effect": "orb", "values": {"size": 1.6, "brightness": 0.5, "pulse": 0.2}},
        ],
    },
    # Illusions on the wall: holes, vortices, a ring through the wall. Each paints a faint, lit wall
    # around the illusion so the dark of a hole reads as depth; where the ball moves, deeper layers
    # slide against it. A point of view (Projection tab) set where people watch from makes the
    # depth hold on a corner. Effects in effects/shadertoy (breach.glsl and the others).
    {
        # a hole torn in the wall onto a starry depth, cracks glowing on the bass
        "name": "Breach",
        "palette": ["#ff9a4d", "#ffd2a1", "#8fb4ff", "#fff1e0"],
        "post": {"decay": 0.6, "bloom": 0.7, "bloom_threshold": 0.6, "vignette": 0.3},
        "layers": [
            {"effect": "shadertoy:breach"},
            {"effect": "orb", "values": {"size": 1.6, "brightness": 0.5, "pulse": 0.3}},
        ],
    },
    {
        # a black hole: shadow, photon ring and a turning accretion disc bent round it
        "name": "Event Horizon",
        "palette": ["#ffb35c", "#ff6a3d", "#a34dff", "#fff4dc"],
        "post": {"decay": 0.55, "bloom": 1.0, "bloom_threshold": 0.5, "vignette": 0.4},
        "layers": [
            {"effect": "shadertoy:event_horizon"},
            {"effect": "orbiters", "values": {"count": 2, "radius": 7.0, "bass_radius": 1.0, "beats_per_turn": 4.0,
                                              "size": 0.005}},
        ],
    },
    {
        # a violent vortex whose eye leans toward the ball, jerked round on every beat
        "name": "Maelstrom",
        "palette": ["#ff2e63", "#ff9f1c", "#7b2ff7", "#2d3cff"],
        "post": {"decay": 0.7, "bloom": 1.1, "bloom_threshold": 0.5, "vignette": 0.45, "rotate": 0.4},
        "layers": [
            {"effect": "shadertoy:maelstrom"},
            {"effect": "embers", "values": {"rate": 300, "idle_rate": 40, "life": 1.2, "rise": -0.05, "size": 0.004,
                                            "warmth": 0.4}},
        ],
    },
    {
        # a ring of energy turning through the wall, scorching it where it passes through
        "name": "Pierced",
        "palette": ["#5cc8ff", "#3d5bff", "#c08bff", "#ffb066"],
        "post": {"decay": 0.6, "bloom": 1.2, "bloom_threshold": 0.45, "vignette": 0.35},
        "layers": [
            {"effect": "shadertoy:pierced"},
            {"effect": "orb", "values": {"size": 1.4, "brightness": 0.4, "pulse": 0.3}},
        ],
    },
    {
        # a tunnel into the wall whose far end swings toward the ball
        "name": "Wormhole",
        "palette": ["#b16bff", "#ff5cad", "#5c8dff", "#ffd36b"],
        "post": {"decay": 0.55, "bloom": 0.9, "bloom_threshold": 0.5, "vignette": 0.4},
        "layers": [
            {"effect": "shadertoy:wormhole"},
            {"effect": "orb", "values": {"size": 1.5, "brightness": 0.5}},
        ],
    },
    {
        # the wall turned to water: ripples from the ball, a ring on every beat
        "name": "Liquid Wall",
        "palette": ["#4da6ff", "#bfe3ff", "#6f7dff", "#2a3a8f"],
        "post": {"decay": 0.5, "bloom": 0.6, "bloom_threshold": 0.6, "vignette": 0.3},
        "layers": [
            {"effect": "shadertoy:liquid_wall"},
            {"effect": "orb", "values": {"size": 1.4, "brightness": 0.4, "pulse": 0.2}},
        ],
    },
    {
        # a portal: chevrons light one by one with the beats round a rippling surface
        "name": "Gateway",
        "palette": ["#ff8a3d", "#6b8cff", "#a8c8ff", "#c9c2d6"],
        "post": {"decay": 0.55, "bloom": 0.8, "bloom_threshold": 0.55, "vignette": 0.35},
        "layers": [
            {"effect": "shadertoy:gateway"},
            {"effect": "orb", "values": {"size": 1.4, "brightness": 0.4}},
        ],
    },
    {
        # a deep, quiet well of steps going down into the dark
        "name": "Abyss",
        "palette": ["#d9c7ff", "#7a8cff", "#a9b8d9", "#fff2e6"],
        "post": {"decay": 0.6, "bloom": 0.5, "bloom_threshold": 0.65, "vignette": 0.35},
        "layers": [
            {"effect": "shadertoy:abyss"},
            {"effect": "orb", "values": {"size": 1.4, "brightness": 0.35, "pulse": 0.2}},
        ],
    },
    {
        # the wall split by a glowing crack that follows the ball and gapes with the bass
        "name": "Rift",
        "palette": ["#ff5a3c", "#ffb14d", "#ff8fb1", "#fff0c9"],
        "post": {"decay": 0.65, "bloom": 1.1, "bloom_threshold": 0.45, "vignette": 0.4},
        "layers": [
            {"effect": "shadertoy:rift"},
            {"effect": "orb", "values": {"size": 1.5, "brightness": 0.5, "pulse": 0.3}},
        ],
    },
    {
        # the wall's grid dragged down into a twisting funnel at the ball
        "name": "Gravity Well",
        "palette": ["#ff6bd5", "#9d7bff", "#5ec8ff", "#ffffff"],
        "post": {"decay": 0.6, "bloom": 0.8, "bloom_threshold": 0.55, "vignette": 0.4},
        "layers": [
            {"effect": "shadertoy:gravity_well"},
            {"effect": "orb", "values": {"size": 1.5, "brightness": 0.5}},
        ],
    },
]


def map_ball(b: BallState, aspect: float, cam_aspect: float, mode: str, flip=(1.0, 1.0)) -> ScreenBall:
    """Camera coords (x right, y down, 0..1) -> output (u, v up) and screen units (x 0..aspect)."""
    if mode == "stretch":
        sw, sh = 1.0, 1.0
    elif (mode == "fit") == (aspect > cam_aspect):
        sw, sh = cam_aspect / aspect, 1.0          # camera rect narrower than the output
    else:
        sw, sh = 1.0, aspect / cam_aspect
    u = 0.5 + (b.x - 0.5) * sw
    v = 0.5 + (0.5 - b.y) * sh
    if flip[0] < 0:
        u = 1 - u
    if flip[1] < 0:
        v = 1 - v
    scale_x = sw * aspect                           # one camera width in screen units
    r = b.r * scale_x
    return ScreenBall(x=u * aspect, y=v, r=min(r, 0.06), r_raw=r, vx=b.vx * scale_x * flip[0], vy=-b.vy * sh * flip[1],
                      speed=b.speed, accel=b.accel, angle=b.angle, curvature=b.curvature, visible=b.visible,
                      u=u, v=v)


class Binding:
    def __init__(self, target: str, spec):
        self.target = target
        self.source, self.lo, self.hi = spec[0], float(spec[1]), float(spec[2])
        self.smooth = float(spec[3]) if len(spec) > 3 else 0.1
        self.value = None

    def read(self, ball: ScreenBall, audio) -> float:
        kind, _, field = self.source.partition(".")
        if kind == "audio":
            x = float(getattr(audio, field, 0.0))
        elif kind == "ball":
            x = float(getattr(ball, field, 0.0))
        else:
            x = 0.0
        return float(np.clip(x, 0.0, 1.0))

    def step(self, dt: float, ball, audio) -> float:
        target = self.lo + (self.hi - self.lo) * self.read(ball, audio)
        if self.value is None or self.smooth <= 0:
            self.value = target
        else:
            self.value += (target - self.value) * (1 - math.exp(-dt / self.smooth))
        return self.value


class Missing(Effect):
    """Stands in for a layer whose effect can't be built (shader file gone, broken spec), so
    the layer keeps its place and settings and is saved back unchanged."""
    name = "missing"

    def __init__(self, gl, layer: dict):
        super().__init__(gl)
        self.layer = copy.deepcopy(layer)
        self.key = layer.get("effect", "?")


def _plain(v):
    """A parameter value as JSON: tuples become lists, numpy numbers plain numbers."""
    if isinstance(v, (tuple, list, np.ndarray)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def to_hex(c) -> str:
    return "#" + "".join(f"{int(round(max(0.0, min(1.0, float(x))) * 255)):02x}" for x in c[:3])


# what a parameter can follow (Binding sources), for the binding editor
BIND_SOURCES = [
    ("audio.sub", "Sub-bass"), ("audio.bass", "Bass"), ("audio.mid", "Mids"), ("audio.high", "Highs"),
    ("audio.level", "Loudness"), ("audio.beat", "Beat pulse"), ("audio.beat_phase", "Beat phase"),
    ("ball.speed", "Ball speed"), ("ball.accel", "Ball acceleration"), ("ball.curvature", "Ball curve"),
]


class Scene:
    """A running scene. Layer bindings target '<layer index>:<param>', post ones 'post.<key>';
    to_spec() turns the live state, edits included, back into a spec."""

    def __init__(self, gl: GL, spec: dict, size: tuple[int, int], shader_index: dict):
        self.gl = gl
        self.spec = copy.deepcopy(spec)
        self.name = spec["name"]
        self.palette = [hexrgb(c) if isinstance(c, str) else tuple(c) for c in spec.get("palette", ["#ffffff"])]
        self.post = dict(spec.get("post", {}))
        self.pipeline = Pipeline(gl, size)
        self.layers: list = []
        self.bindings: list[Binding] = []
        self.errors: list[str] = []
        self.shader_index = shader_index
        self._load(spec)

    def _load(self, spec: dict) -> None:
        """Build layers and bindings from a spec (the pipeline, and with it the trails, stays)."""
        for e in self.layers:
            e.release()
        self.layers, self.bindings = [], []
        for i, layer in enumerate(spec.get("layers", [])):
            self.layers.append(self._make(layer))
            for k, v in layer.get("bind", {}).items():
                self.bindings.append(Binding(f"{i}:{k}", v))
        for target, v in spec.get("bind", {}).items():
            if not target.startswith("post."):     # '<effect name>.<param>': the first such layer
                name, _, param = target.partition(".")
                i = next((i for i, e in enumerate(self.layers) if name in (e.name, getattr(e, "key", None))), None)
                if i is None:
                    continue
                target = f"{i}:{param}"
            self.bindings.append(Binding(target, v))

    def _make(self, layer: dict):
        key = layer["effect"]
        eff = None
        try:
            if key in BUILTIN:
                eff = BUILTIN[key](self.gl, **layer.get("values", {}))
            elif key in self.shader_index:
                cls, path = self.shader_index[key]
                eff = cls(self.gl, path, **layer.get("values", {}))
                eff.key = key
                if eff.error:
                    self.errors.append(f"{key}: {eff.error}")
            else:
                self.errors.append(f"{key}: no such effect")
        except Exception as e:
            self.errors.append(f"{key}: {e}")
        if eff is None:
            eff = Missing(self.gl, layer)
        eff.enabled = bool(layer.get("enabled", True))
        return eff

    # ------------------------------------------------------------------ spec
    def layer_spec(self, i: int) -> dict:
        eff = self.layers[i]
        if isinstance(eff, Missing):
            return copy.deepcopy(eff.layer)
        binds = {b.target.split(":", 1)[1]: [b.source, b.lo, b.hi, b.smooth]
                 for b in self.bindings if b.target.startswith(f"{i}:")}
        values = {k: _plain(v) for k, v in eff.values.items()
                  if k in eff.params and eff.params[k].kind != "point" and k not in binds
                  and _plain(v) != _plain(eff.params[k].default)}
        out = {"effect": getattr(eff, "key", eff.name)}
        if values:
            out["values"] = values
        if binds:
            out["bind"] = binds
        if not eff.enabled:
            out["enabled"] = False
        return out

    def to_spec(self) -> dict:
        spec = {k: copy.deepcopy(v) for k, v in self.spec.items() if k not in ("name", "palette", "post", "layers", "bind")}
        post_binds = {b.target: [b.source, b.lo, b.hi, b.smooth] for b in self.bindings if b.target.startswith("post.")}
        spec.update(name=self.name, palette=[to_hex(c) for c in self.palette],
                    post={k: _plain(v) for k, v in self.post.items() if f"post.{k}" not in post_binds},
                    layers=[self.layer_spec(i) for i in range(len(self.layers))])
        if post_binds:
            spec["bind"] = post_binds
        return spec

    def edit_layers(self, change) -> None:
        """Apply change(list of layer specs) and rebuild the layers; trails carry on."""
        spec = self.to_spec()
        change(spec["layers"])
        self.errors = []
        self._load(spec)
        self.spec = spec

    # ------------------------------------------------------------------ bindings
    def binding(self, target: str) -> Binding | None:
        return next((b for b in self.bindings if b.target == target), None)

    def set_binding(self, target: str, source: str | None, lo: float = 0.0, hi: float = 1.0, smooth: float = 0.15):
        """Drive a parameter ('<layer>:<param>' or 'post.<key>') from a source, or stop (None)."""
        old = self.binding(target)
        self.bindings = [b for b in self.bindings if b.target != target]
        if source:
            b = Binding(target, [source, lo, hi, smooth])
            b.value = old.value if old else None
            self.bindings.append(b)

    # ------------------------------------------------------------------ frame
    def reload_changed(self, shader_index: dict) -> list[str]:
        """Hot reload: rebuild shader layers whose files changed, keeping their values."""
        self.shader_index = shader_index
        reloaded = []
        for i, eff in enumerate(self.layers):
            if isinstance(eff, ShaderEffect) and eff.changed():
                cls, path = type(eff), eff.path
                new = cls(self.gl, path, **eff.values)
                new.key = getattr(eff, "key", path.stem)
                new.enabled = eff.enabled
                eff.release()
                self.layers[i] = new
                reloaded.append(f"{new.key}: {'error: ' + new.error if new.error else 'reloaded'}")
        return reloaded

    def _resolve(self, target: str):
        """'post.<key>' | '<layer index>:<param>' -> (dict, key)"""
        if target.startswith("post."):
            return self.post, target[5:]
        i, _, p = target.partition(":")
        i = int(i) if i.isdigit() else len(self.layers)
        return (self.layers[i].values, p) if i < len(self.layers) else (None, None)

    def render(self, t: float, dt: float, sball: ScreenBall, audio, events: set, blackout: float, flip,
               palette_filter=None) -> moderngl.Texture:
        pl = self.pipeline
        for b in self.bindings:
            d, k = self._resolve(b.target)
            if d is not None and k in d:
                d[k] = b.step(dt, sball, audio)
        bound = {b.target for b in self.bindings}
        for i, e in enumerate(self.layers):  # point inputs follow the ball
            for k, p in e.params.items():
                if p.kind == "point" and f"{i}:{k}" not in bound:
                    e.values[k] = (sball.u, sball.v)
        palette = palette_filter(self.palette) if palette_filter else self.palette
        f = Frame(t=t, dt=dt, aspect=pl.aspect, size=pl.size, ball=sball, audio=audio, events=events,
                  palette=palette, pipeline=pl, gl=self.gl)
        live = [e for e in self.layers if e.enabled]
        for e in live:
            e.update(f)
        pl.begin_layer()
        for e in live:
            pl.bind(bool(e.values.get("feedback", False)))
            e.draw(f)   # shader effects render to their own targets, then add themselves
        center = (sball.u, sball.v) if sball.visible > 0.2 else pl.kaleido_center
        return pl.finish(self.post, dt, blackout, flip, center)

    def release(self):
        for e in self.layers:
            e.release()
        self.pipeline.release()


def _in_output_context(method):
    """Run with the output window's GL context current. Framebuffers and vertex arrays belong
    to the context that creates them (unlike textures, buffers and programs, which the two
    windows share), and scenes are switched from the control window's input handling."""
    @functools.wraps(method)
    def wrapper(self, *args, **kw):
        with self.gl_current():
            return method(self, *args, **kw)
    return wrapper


class SceneManager:
    """The scene library (self.presets: one spec per scene, in key order) and the running
    scene(s). Edits to the current scene are written back to its spec when it is synced:
    on switching away, on saving, and before every library change."""

    def __init__(self, gl: GL, size: tuple[int, int], presets: list[dict] | None = None):
        self.gl = gl
        self.gl_current = contextlib.nullcontext   # the app makes the output context current
        self.size = size
        self.presets = copy.deepcopy(presets or [{**p, "preset": p["name"]} for p in PRESETS])
        self.shader_index = discover()
        self.current: Scene | None = None
        self.previous: Scene | None = None
        self.fade = 1.0
        self.fade_time = 2.0
        self.mix_target = gl.target(size, dtype="f1")
        self.p_mix = gl.program(MIX_FS)
        self.blackout = 0.0
        self.blackout_target = 0.0
        self.aspect_mode = "fit"
        self.cam_aspect = 16 / 9
        self.flip = (1.0, 1.0)
        # front projection (sfere/projection): the ball placed through the calibration instead of
        # the aspect fit, and palettes kept clear of the ball's color
        self.ball_mapper = None        # (BallState, aspect, flip) -> ScreenBall
        self.palette_filter = None     # palette -> palette
        self.messages: list[str] = []
        self._last_reload = 0.0
        self.last_frame_ms = 0.0
        self.select(0, immediate=True)

    @property
    def names(self) -> list[str]:
        return [p["name"] for p in self.presets]

    @property
    def index(self) -> int:
        return self.names.index(self.current.name)

    def sync(self) -> None:
        """Write the current scene's live state (edits included) back to the library."""
        if self.current and self.current.name in self.names:
            self.presets[self.index] = self.current.to_spec()

    @_in_output_context
    def select(self, index_or_name, immediate: bool = False, keep_edits: bool = True) -> None:
        idx = index_or_name if isinstance(index_or_name, int) else self.names.index(index_or_name)
        idx = max(0, min(idx, len(self.presets) - 1))
        if self.current and self.current.name == self.presets[idx]["name"] and not immediate:
            return
        if keep_edits:
            self.sync()
        new = Scene(self.gl, self.presets[idx], self.size, self.shader_index)
        self.messages += new.errors
        if self.previous:
            self.previous.release()
        self.previous = None if immediate else self.current
        if immediate and self.current:
            self.current.release()
        self.current = new
        self.fade = 1.0 if immediate else 0.0

    # ------------------------------------------------------------------ library
    def new_scene(self, copy_current: bool = False) -> None:
        """A new scene after the current one, blank or a copy of it, and switch to it."""
        from . import library
        self.sync()
        base = self.current.to_spec() if copy_current else library.blank("New scene")
        base.pop("preset", None)
        base["name"] = library.unique_name(f"{self.current.name} copy" if copy_current else "New scene", self.names)
        self.presets.insert(self.index + 1, base)
        self.select(base["name"])

    def rename(self, name: str) -> bool:
        name = name.strip()
        if not name or name in self.names:
            return name == self.current.name
        self.presets[self.index]["name"] = name
        self.current.name = name
        return True

    def delete(self) -> bool:
        """Remove the current scene from the library and crossfade to its neighbour."""
        if len(self.presets) < 2:
            return False
        i = self.index
        del self.presets[i]
        self.select(min(i, len(self.presets) - 1), keep_edits=False)
        return True

    def move(self, delta: int) -> None:
        """Move the current scene earlier or later in the list (and on the number keys)."""
        i = self.index
        j = max(0, min(i + delta, len(self.presets) - 1))
        self.sync()
        self.presets.insert(j, self.presets.pop(i))

    def preset_of_current(self) -> str | None:
        return self.presets[self.index].get("preset")

    def reset_to_preset(self) -> None:
        from . import library
        name = self.preset_of_current()
        spec = library.preset(name) if name else None
        if spec is None:
            return
        spec.update(name=self.current.name, preset=name)
        self.presets[self.index] = spec
        self.select(self.index, immediate=True, keep_edits=False)

    # ------------------------------------------------------------------ layers of the current scene
    @_in_output_context
    def add_layer(self, key: str) -> bool:
        if key not in BUILTIN and key not in self.shader_index:
            self.messages.append(f"{key}: no such effect")
            return False
        self.current.edit_layers(lambda ls: ls.append({"effect": key}))
        self.messages += self.current.errors
        self.sync()
        return not isinstance(self.current.layers[-1], Missing)

    @_in_output_context
    def remove_layer(self, i: int) -> None:
        self.current.edit_layers(lambda ls: ls.pop(i))
        self.sync()

    @_in_output_context
    def move_layer(self, i: int, delta: int) -> None:
        """delta +1: one step towards the top (drawn later)."""
        j = i + delta
        if 0 <= j < len(self.current.layers):
            self.current.edit_layers(lambda ls: ls.insert(j, ls.pop(i)))
            self.sync()

    @_in_output_context
    def duplicate_layer(self, i: int) -> None:
        self.current.edit_layers(lambda ls: ls.insert(i + 1, copy.deepcopy(ls[i])))
        self.sync()

    @_in_output_context
    def reset_layer(self, i: int) -> None:
        """Default values and no bindings; on/off stays."""
        def change(ls):
            ls[i] = {k: v for k, v in ls[i].items() if k in ("effect", "enabled")}
        self.current.edit_layers(change)
        self.sync()

    @_in_output_context
    def resize(self, size: tuple[int, int]) -> None:
        if size == self.size:
            return
        self.size = size
        self.mix_target.release()
        self.mix_target = self.gl.target(size, dtype="f1")
        name = self.current.name if self.current else self.names[0]
        if self.previous:
            self.previous.release()
            self.previous = None
        self.select(name, immediate=True)

    def render(self, t: float, dt: float, ball: BallState, audio) -> moderngl.Texture:
        t0 = time.perf_counter()
        if t - self._last_reload > 1.0:  # shader hot reload
            self._last_reload = t
            self.shader_index = discover()
            for s in (self.current, self.previous):
                if s:
                    self.messages += s.reload_changed(self.shader_index)
            self.messages = self.messages[-20:]
        self.blackout += (self.blackout_target - self.blackout) * min(1.0, dt * 3.0)
        aspect = self.size[0] / self.size[1]
        if self.ball_mapper is not None:
            sball = self.ball_mapper(ball, aspect, self.flip)
        else:
            sball = map_ball(ball, aspect, self.cam_aspect, self.aspect_mode)
        events = set(ball.events) | set(audio.events)
        pf = self.palette_filter
        out = self.current.render(t, dt, sball, audio, events, self.blackout, self.flip, pf)
        if self.previous is not None and self.fade < 1.0:
            self.fade = min(1.0, self.fade + dt / self.fade_time)
            old = self.previous.render(t, dt, sball, audio, events, self.blackout, self.flip, pf)
            self.mix_target.use()
            self.gl.ctx.viewport = (0, 0, *self.size)
            self.gl.ctx.disable(moderngl.BLEND)
            self.gl.draw_quad(self.p_mix, a=old, b=out, t=float(self.fade))
            out = self.mix_target.tex
            if self.fade >= 1.0:
                self.previous.release()
                self.previous = None
        self.last_frame_ms = (time.perf_counter() - t0) * 1000
        return out
