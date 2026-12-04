"""Bouncing ball mode: a ball of sfere's own, moving through harmonic shapes (Lissajous figures,
a ball bouncing around a box or along the floor, roses, spirographs, harmonographs) instead of
the tracked one. Each time the mode is turned on, a new shape is drawn at random: its family,
its whole-number ratios, its phase, its turn and the way it slowly drifts.

The ball lives in the picture's coordinates (x right, y down, 0..1 of the output), so the
shapes come out true on the output and, through the corner pin and the point of view, on the
wall. It goes through a BallFilter like a tracked ball, so its speed, curvature and events
(flick, loop, rise, drop) and the DJ set's tempo from the movement work as with a real one.

Its pace: about `speed` picture heights a second; with the music's tempo known, a whole number
of bars per turn of the shape, so the figure comes round with the music.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .ballfilter import BallFilter, BallState
from .fx.base import ScreenBall
from .tracker import Observation

FEED_HZ = 120.0           # observations into the filter
RADIUS = 0.035            # the ball's radius, picture heights
SIZE = 0.40               # the shape's half size: picture heights (round shapes) or each side's half (others)
RATIOS = [(1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (1, 3), (2, 5), (5, 6), (3, 7), (4, 7)]


def _tri(u):
    """A triangle wave in -1..1 (sin's turning points made sharp: a bounce)."""
    return (2 / math.pi) * np.arcsin(np.sin(u))


class Shape:
    """A closed (or slowly drifting) curve, X and Y in -1..1, against θ: one turn = 2π · turns."""

    def __init__(self, rng: random.Random):
        self.family = rng.choice(["lissajous", "billiard", "floor", "rose", "spirograph", "epicycloid",
                                  "harmonograph"])
        self.round = self.family in ("rose", "spirograph", "epicycloid")
        self.turn = rng.uniform(0, 2 * math.pi) if self.round else 0.0
        # slow enough that each pass draws the figure clearly, quick enough that it's never quite the same
        self.spin = rng.choice([-1, 1]) * 2 * math.pi / rng.uniform(240, 480)  # round shapes turn slowly
        self.drift = rng.choice([-1, 1]) * 2 * math.pi / rng.uniform(90, 240)  # phases slide: the figure morphs
        self.reverse = rng.choice([-1.0, 1.0])
        self.turns = 1
        f = self.family
        if f in ("lissajous", "billiard"):
            a, b = rng.choice(RATIOS)
            if rng.random() < 0.5:
                a, b = b, a
            self.a, self.b, self.phase = a, b, rng.uniform(0, 2 * math.pi)
            kind = "Lissajous figure" if f == "lissajous" else "Bouncing around the edges"
            self.name = f"{kind}, {a}:{b}"
        elif f == "floor":
            self.a, self.b = rng.choice([(1, 3), (1, 4), (1, 5), (2, 5), (2, 7)])
            self.phase, self.lift = rng.uniform(0, 2 * math.pi), rng.uniform(0.15, 0.35)
            self.name = f"Bouncing along the floor, {self.b} bounces each way"
        elif f == "rose":
            n, d = rng.choice([(2, 1), (3, 1), (4, 1), (5, 1), (5, 2), (4, 3), (7, 2), (5, 3), (3, 2), (7, 3)])
            self.k, self.turns = n / d, d
            petals = n if (n * d) % 2 else 2 * n
            self.name = f"Rose, {petals} petals" + (f" ({n}/{d})" if d > 1 else "")
        elif f in ("spirograph", "epicycloid"):
            R, r, dd = rng.choice([(5, 3, 0.8), (7, 4, 0.7), (8, 5, 0.9), (5, 2, 0.6), (7, 3, 0.9), (9, 4, 0.75),
                                   (6, 1, 0.5), (4, 1, 0.8)])
            self.R, self.r, self.d = R, r, dd * r
            self.turns = r // math.gcd(R, r)
            self.name = ("Spirograph" if f == "spirograph" else "Epicycloid") + f", {R}:{r}"
        else:   # harmonograph: two pendulums on each axis, the second near a whole-number ratio
            a, b = rng.choice([(1, 2), (2, 3), (1, 3), (3, 4), (2, 1), (3, 2)])
            self.a, self.b = a, b
            self.amp2 = rng.uniform(0.35, 0.7)
            self.p = [rng.uniform(0, 2 * math.pi) for _ in range(4)]
            self.name = f"Harmonograph, {a}:{b}"

    def xy(self, theta, t: float) -> np.ndarray:
        """(n, 2) points for the angles theta at real time t (the slow drifts), -1..1."""
        th = self.reverse * np.atleast_1d(np.asarray(theta, np.float64))
        f, ph = self.family, self.drift * t
        if f == "lissajous":
            X, Y = np.sin(self.a * th + self.phase + ph), np.sin(self.b * th)
        elif f == "billiard":
            X, Y = _tri(self.a * th + self.phase + ph), _tri(self.b * th)
        elif f == "floor":
            X = _tri(self.a * th + self.phase)
            height = 1.0 - self.lift * (1 + np.cos(th + ph)) / 2          # the bounces rise and fall
            Y = 1.0 - 2.0 * height * np.abs(np.sin(self.b * th))
        elif f == "rose":
            r = np.cos(self.k * th)
            X, Y = r * np.cos(th), r * np.sin(th)
        elif f == "spirograph":
            R, r, d = self.R, self.r, self.d
            X = (R - r) * np.cos(th) + d * np.cos((R - r) / r * th)
            Y = (R - r) * np.sin(th) - d * np.sin((R - r) / r * th)
            X, Y = X / (R - r + d), Y / (R - r + d)
        elif f == "epicycloid":
            R, r, d = self.R, self.r, self.d
            X = (R + r) * np.cos(th) - d * np.cos((R + r) / r * th)
            Y = (R + r) * np.sin(th) - d * np.sin((R + r) / r * th)
            X, Y = X / (R + r + d), Y / (R + r + d)
        else:
            p, k = self.p, self.amp2
            X = (np.sin(self.a * th + p[0]) + k * np.sin(self.b * th + p[1] + ph)) / (1 + k)
            Y = (np.sin(self.b * th + p[2]) + k * np.sin(self.a * th + p[3] - 0.7 * ph)) / (1 + k)
        if self.round:
            c, s = math.cos(self.turn + self.spin * t), math.sin(self.turn + self.spin * t)
            X, Y = c * X - s * Y, s * X + c * Y
        return np.c_[X, Y]


class BouncingBall:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.shape = Shape(self.rng)
        self.filter = BallFilter()
        self.theta = 0.0
        self._t = None          # when theta was last advanced
        self._fed = None        # the last observation's time
        self.rate = 1.0         # radians of θ a second, now
        self._mean_speed = {}   # aspect -> picture heights per radian of θ, averaged over the shape

    # ------------------------------------------------------------------ the picture
    def to_picture(self, P: np.ndarray, aspect: float) -> np.ndarray:
        """-1..1 shape points -> the picture (x right, y down, 0..1). Round shapes stay round."""
        sx = SIZE / max(aspect, 1e-3) if self.shape.round else 0.42
        return np.c_[0.5 + P[:, 0] * sx, 0.5 + P[:, 1] * SIZE]

    def _speed_per_radian(self, aspect: float) -> float:
        key = round(aspect, 3)
        if key not in self._mean_speed:
            th = np.linspace(0, 2 * math.pi * self.shape.turns, 4000)
            p = self.to_picture(self.shape.xy(th, 0.0), aspect) * (aspect, 1.0)
            self._mean_speed[key] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / (th[-1] - th[0]))
        return self._mean_speed[key]

    def pace(self, aspect: float, speed: float, bpm: float = 0.0) -> float:
        """θ's rate: `speed` picture heights a second on average; with a tempo, the nearest whole
        number of bars (1, 2, 4, 8 or 16) per turn of the shape."""
        per_rad = max(self._speed_per_radian(aspect), 1e-6)
        rate = speed / per_rad
        if bpm > 0:
            turn = 2 * math.pi * self.shape.turns
            bar = 4 * 60.0 / bpm
            seconds = turn / rate
            bars = min((1, 2, 4, 8, 16, 32), key=lambda n: abs(math.log(n * bar / seconds)))
            rate = turn / (bars * bar)
        return rate

    def at(self, t: float, aspect: float) -> np.ndarray:
        """Where the ball is at t (picture), from the θ reached by the last advance."""
        th = self.theta + self.rate * (t - (self._t if self._t is not None else t))
        return self.to_picture(self.shape.xy(th, t), aspect)[0]

    # ------------------------------------------------------------------ the ball
    def ball(self, t: float, aspect: float, speed: float = 0.5, bpm: float = 0.0, motion=None) -> BallState:
        """The ball at t, as the scenes take it (picture coordinates; to_canvas below maps it)."""
        self.rate += (self.pace(aspect, speed, bpm) - self.rate) * (1.0 if self._t is None else 0.05)
        if self._t is None:
            self._t = self._fed = t - 1.0 / FEED_HZ
        # observations at a steady rate up to now, so speed, curvature and events come out right
        n = min(int((t - self._fed) * FEED_HZ), 60)
        if t - self._fed > 1.0:              # paused for a while: pick up from now
            self._fed = t - n / FEED_HZ
        for k in range(1, n + 1):
            tk = self._fed + k / FEED_HZ
            x, y = self.at(tk, aspect)
            self.filter.update(Observation(float(x), float(y), RADIUS, 1.0, tk), tk)
            if motion is not None:
                v = (self.at(tk + 1e-3, aspect) - (x, y)) / 1e-3
                motion.feed(tk, float(v[0]), float(v[1]), 1.0)
        self._fed += n / FEED_HZ
        self.theta += self.rate * (t - self._t)
        self._t = t
        st = self.filter.state_at(t)
        x, y = self.at(t, aspect)
        v = (self.at(t + 1e-3, aspect) - (x, y)) / 1e-3
        st.x, st.y, st.x_now, st.y_now = float(x), float(y), float(x), float(y)
        st.vx, st.vy, st.r = float(v[0]), float(v[1]), RADIUS
        st.angle, st.visible, st.state = math.atan2(v[1], v[0]), 1.0, "tracking"
        return st


def to_canvas(b: BallState, aspect: float, flip=(1.0, 1.0)) -> ScreenBall:
    """A ball in picture coordinates -> the scene's screen units (Scenes.ball_mapper)."""
    u, v = b.x, 1.0 - b.y
    return ScreenBall(x=u * aspect, y=v, r=b.r, r_raw=b.r, vx=b.vx * aspect, vy=-b.vy, speed=b.speed, accel=b.accel,
                      angle=b.angle, curvature=b.curvature, visible=b.visible, u=u, v=v)
