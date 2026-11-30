"""Keeping the ball's color out of the projection.

The camera sees projected light through the projector's primaries, the wall and its own
white balance, so "the ball's color" in the camera is not the same color in the output: here
a cyan-green ball (165 degrees to the camera) is matched by projected spring green (about 150).
The automatic setup projects a color chart and keeps, per color, a sample of the pixels the
camera saw. A color is dangerous if enough of its pixels would pass the tracker's ball test
(with a margin). Dangerous output hues become bands: the output pushes any pixel in a band to
its nearer edge (sfere/projection/output.py), and scene palettes are moved the same way so the
effects pick other colors in the first place. Recalibrating the ball re-evaluates the samples.
"""
from __future__ import annotations

import base64
import colorsys
from dataclasses import dataclass

import numpy as np

MAX_BANDS = 4
DANGER_FRACTION = 0.02     # a color is dangerous when 2 % of its pixels look like the ball
SV_MARGIN = 0.85           # dangerous already at 85 % of the tracker's saturation and brightness floors


@dataclass
class Band:
    center: float       # output hue, 0..1
    half: float         # half width, 0..0.5
    s_min: float        # pixels less saturated than this are left alone
    v_min: float        # ... or darker than this

    def as_uniform(self) -> tuple:
        return (self.center, self.half, self.s_min, self.v_min)

    def degrees(self) -> tuple[float, float]:
        return ((self.center - self.half) * 360 % 360, (self.center + self.half) * 360 % 360)


def ball_test(hsv: np.ndarray, cfg, margin_deg: float) -> np.ndarray:
    """Which camera pixels (OpenCV HSV, uint8) the tracker would take for the ball, with a margin."""
    h = hsv[..., 0].astype(np.float64) * 2.0
    d = np.abs((h - cfg.hue + 180.0) % 360.0 - 180.0)
    return ((d <= cfg.hue_tolerance + margin_deg)
            & (hsv[..., 1] >= 255.0 * cfg.min_saturation * SV_MARGIN)
            & (hsv[..., 2] >= 255.0 * cfg.min_value * SV_MARGIN))


class ColorModel:
    """How the camera saw each chart color: `colors` (n, 3) output HSV in 0..1, `samples` (n, k, 3)
    camera HSV in OpenCV units (uint8), `white` (m, 3) camera HSV of projected white."""

    def __init__(self, colors: np.ndarray, samples: np.ndarray, white: np.ndarray | None = None, info: dict | None = None):
        self.colors = np.asarray(colors, np.float64)
        self.samples = np.asarray(samples, np.uint8)
        self.white = np.zeros((0, 3), np.uint8) if white is None else np.asarray(white, np.uint8)
        self.info = dict(info or {})
        self._key = None
        self._bands: list[Band] = []

    def danger(self, cfg, margin_deg: float) -> np.ndarray:
        """Fraction of each color's pixels that look like the ball."""
        if self.samples.size == 0:
            return np.zeros(len(self.colors))
        return ball_test(self.samples, cfg, margin_deg).mean(1)

    def white_danger(self, cfg, margin_deg: float) -> float:
        return float(ball_test(self.white, cfg, margin_deg).mean()) if len(self.white) else 0.0

    def bands(self, cfg, margin_deg: float) -> list[Band]:
        key = (round(cfg.hue, 2), round(cfg.hue_tolerance, 2), round(cfg.min_saturation, 3), round(cfg.min_value, 3),
               round(margin_deg, 2))
        if key != self._key:
            self._key, self._bands = key, bands_from(self.colors, self.danger(cfg, margin_deg) >= DANGER_FRACTION)
        return self._bands

    # ------------------------------------------------------------------ storage
    def to_json(self) -> dict:
        return {"colors": self.colors.round(4).tolist(), "shape": list(self.samples.shape),
                "samples": base64.b64encode(self.samples.tobytes()).decode(),
                "white": base64.b64encode(self.white.tobytes()).decode(), "info": self.info}

    @classmethod
    def from_json(cls, d: dict) -> "ColorModel":
        samples = np.frombuffer(base64.b64decode(d["samples"]), np.uint8).reshape(d["shape"])
        white = np.frombuffer(base64.b64decode(d.get("white", "")), np.uint8).reshape(-1, 3)
        return cls(d["colors"], samples, white, d.get("info"))


def bands_from(colors: np.ndarray, dangerous: np.ndarray, extra_deg: float = 3.0) -> list[Band]:
    """Dangerous chart colors -> hue bands (merged around the circle), widened by half the chart's
    hue step and a few degrees."""
    colors = np.asarray(colors, np.float64)
    if not dangerous.any():
        return []
    hues = np.unique(np.round(colors[:, 0] * 360, 3))
    step = 360.0 / len(hues)
    bad = np.unique(np.round(colors[dangerous, 0] * 360, 3))
    idx = sorted(int(round(h / step)) % len(hues) for h in bad)
    # runs of neighbouring hue steps, joined across 0/360
    runs, run = [], [idx[0]]
    for i in idx[1:]:
        if i == run[-1] + 1:
            run.append(i)
        else:
            runs.append(run)
            run = [i]
    runs.append(run)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == len(hues) - 1:
        runs[0] = runs.pop() + runs[0]
    out = []
    for r in runs:
        lo, hi = r[0] * step, r[-1] * step
        if hi < lo:
            hi += 360.0
        center = (lo + hi) / 2 % 360
        half = (hi - lo) / 2 + step / 2 + extra_deg
        members = dangerous & np.isin(np.round(colors[:, 0] * 360 / step).astype(int) % len(hues), r)
        s_min = float(colors[members, 1].min()) * 0.8
        v_min = float(colors[members, 2].min()) * 0.8
        out.append(Band(center / 360, min(half, 179.0) / 360, s_min, v_min))
    out.sort(key=lambda b: -b.half)
    return out[:MAX_BANDS]


def default_bands(cfg, margin_deg: float) -> list[Band]:
    """Without a measured chart: assume the camera sees output hues as they are."""
    return [Band(cfg.hue / 360 % 1.0, min(cfg.hue_tolerance + margin_deg, 120.0) / 360,
                 cfg.min_saturation * 0.8, 0.2)]


def push_hue(h: float, s: float, v: float, bands: list[Band]) -> float:
    """The hue a color gets: in a band (and saturated and bright enough), the nearer edge."""
    for b in bands:
        d = (h - b.center + 0.5) % 1.0 - 0.5
        if abs(d) < b.half and s >= b.s_min * 0.7 and v >= b.v_min * 0.7:
            h = (b.center + (b.half + 0.004) * (1 if d >= 0 else -1)) % 1.0
    return h


def avoid(rgb, bands: list[Band]) -> tuple:
    """A palette color moved out of the bands (same rule as the output's guard)."""
    if not bands:
        return tuple(rgb)
    h, s, v = colorsys.rgb_to_hsv(*[min(max(float(c), 0.0), 1.0) for c in rgb[:3]])
    nh = push_hue(h, s, v, bands)
    return tuple(rgb) if nh == h else colorsys.hsv_to_rgb(nh, s, v)
