"""Finds the glowing ball in a camera frame (PLAN.md §3).

Two profiles:
  dark  — low-exposure camera, the ball is the only lit thing (sample B). A color
          threshold, nearby pieces merged (fingers split the ball), centroid.
  lit   — auto-exposure room (sample A). A red halo around a blown-out white core,
          scored blobs, white-only blobs accepted only near the prediction.
All coordinates are normalized: x, y in 0..1 of the camera frame (y down),
radius as a fraction of the frame width.

Zoom and crop (Tracker.window, Tracker.crop): the tracker can look at a part of the frame only,
scaled up to its working size (more pixels on a small or distant ball), and ignore anything
outside a crop rectangle. Both are in frame coordinates and every result comes back in frame
coordinates, so calibration, exclusion zones and the projection setup don't depend on them.

Under front projection (projection = True) the wall is lit by the visuals, which would make
"auto" pick the lit-room profile; the ball glows against them without a white core, so the
dark profile stays, and the piece nearest the predicted position wins over the biggest.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

W, H = 320, 180


@dataclass
class Observation:
    x: float
    y: float
    r: float
    conf: float
    t: float
    area: int = 0
    elongation: float = 1.0  # >1: motion-blur streak
    angle: float = 0.0       # streak direction (radians)


@dataclass
class TrackerConfig:
    profile: str = "auto"         # auto | dark | lit
    hue: float = 0.0              # degrees
    hue_tolerance: float = 15.0
    min_saturation: float = 0.55
    min_value: float = 0.24       # dark profile brightness floor (0..1)
    lit_min_value: float = 0.6    # halo brightness floor in a lit room
    core_value: float = 0.9       # every channel above this = blown-out core
    exclusion: list = field(default_factory=list)  # [[x0, y0, x1, y1], ...] normalized

    @classmethod
    def from_settings(cls, s: dict) -> "TrackerConfig":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in s.items() if k in keys})


class Tracker:
    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self.active_profile = "dark" if self.config.profile != "lit" else "lit"
        self._lit_fraction = 0.0
        self.last_ms = 0.0
        self.small = None
        self.mask = np.zeros((H, W), np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._exclusion_mask = None
        self._exclusion_key = None
        self.projection = False
        self._last_r = 0.0           # the last ball's radius in tracker pixels
        self.window = (0.0, 0.0, 1.0, 1.0)   # the part of the frame tracked (digital zoom), frame coords
        self.crop = None                     # only this rectangle counts (frame coords), or None

    # -- helpers -----------------------------------------------------------------
    def _color_mask(self, hsv: np.ndarray, min_s: float, min_v: float, tol_scale: float = 1.0) -> np.ndarray:
        """Pixels within the hue band (wrapping around red) and above the saturation/value floors."""
        c = self.config
        center = (c.hue % 360.0) / 2.0  # OpenCV hue is 0..179
        tol = c.hue_tolerance * tol_scale / 2.0
        lo, hi = center - tol, center + tol
        s, v = int(min_s * 255), int(min_v * 255)
        ranges = []
        if lo < 0:
            ranges += [(0, hi), (180 + lo, 179)]
        elif hi > 179:
            ranges += [(lo, 179), (0, hi - 180)]
        else:
            ranges.append((lo, hi))
        mask = None
        for a, b in ranges:
            m = cv2.inRange(hsv, (int(np.ceil(a)), s, v), (int(np.floor(b)), 255, 255))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        return mask

    @staticmethod
    def downscale(frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if w > 2 * W * 2:  # e.g. 1080p: a cheap linear step to 640x360 first, then area-average
            frame_bgr = cv2.resize(frame_bgr, (2 * W, 2 * H), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)

    # -- zoom window ---------------------------------------------------------------
    def to_view(self, x, y):
        """Frame coordinates -> the zoom window's (0..1 across what the tracker sees)."""
        x0, y0, x1, y1 = self.window
        return (np.asarray(x) - x0) / (x1 - x0), (np.asarray(y) - y0) / (y1 - y0)

    def to_frame(self, x, y):
        x0, y0, x1, y1 = self.window
        return x0 + np.asarray(x) * (x1 - x0), y0 + np.asarray(y) * (y1 - y0)

    def _exclusion(self) -> np.ndarray | None:
        """Pixels (tracker resolution, in the zoom window) the ball may be found at: outside the
        exclusion zones, inside the crop."""
        key = (tuple(tuple(r) for r in self.config.exclusion), tuple(self.window),
               tuple(self.crop) if self.crop else None)
        if key != self._exclusion_key:
            self._exclusion_key = key
            if not key[0] and not key[2]:
                self._exclusion_mask = None
            else:
                def span(x0, y0, x1, y1):
                    (xa, xb), (ya, yb) = self.to_view(np.array(sorted((x0, x1))), np.array(sorted((y0, y1))))
                    xa, xb = (int(np.clip(v * W, 0, W)) for v in (xa, np.ceil(xb * W) / W))
                    ya, yb = (int(np.clip(v * H, 0, H)) for v in (ya, np.ceil(yb * H) / H))
                    return slice(ya, yb), slice(xa, xb)
                m = np.ones((H, W), bool)
                if key[2]:
                    m[:] = False
                    m[span(*key[2])] = True
                for r in key[0]:
                    m[span(*r)] = False
                self._exclusion_mask = m
        return self._exclusion_mask

    def _choose_profile(self, hsv: np.ndarray) -> str:
        if self.config.profile in ("dark", "lit"):
            return self.config.profile
        if self.projection:
            self.active_profile = "dark"
            return "dark"
        lit = float(np.count_nonzero(hsv[..., 2] > 40)) / hsv[..., 2].size
        self._lit_fraction += 0.1 * (lit - self._lit_fraction)
        # hysteresis around the "98% near-black" rule
        if self.active_profile == "dark" and self._lit_fraction > 0.06:
            self.active_profile = "lit"
        elif self.active_profile == "lit" and self._lit_fraction < 0.02:
            self.active_profile = "dark"
        return self.active_profile

    # -- main ----------------------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, t: float | None = None,
                predicted: tuple[float, float] | None = None, gate: float = 1.0) -> Observation | None:
        t0 = time.perf_counter()
        t = time.monotonic() if t is None else t
        x0, y0, x1, y1 = self.window
        zoomed = (x0, y0, x1, y1) != (0.0, 0.0, 1.0, 1.0)
        if zoomed:
            fh, fw = frame_bgr.shape[:2]
            frame_bgr = frame_bgr[int(y0 * fh):max(int(y0 * fh) + 2, int(round(y1 * fh))),
                                  int(x0 * fw):max(int(x0 * fw) + 2, int(round(x1 * fw)))]
            if predicted is not None:
                predicted = tuple(float(v) for v in self.to_view(*predicted))
            gate = gate / (x1 - x0)
        small = self.downscale(frame_bgr)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        self.small = small
        profile = self._choose_profile(hsv)
        if profile == "dark":
            obs = self._dark(small, hsv, t, predicted if self.projection else None, gate)
        else:
            obs = self._lit(small, hsv, t, predicted, gate)
        if obs is not None and zoomed:          # back to frame coordinates
            fx, fy = self.to_frame(obs.x, obs.y)
            obs.x, obs.y, obs.r = float(fx), float(fy), obs.r * (x1 - x0)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return obs

    def _dark(self, small, hsv, t, predicted=None, gate: float = 1.0) -> Observation | None:
        c = self.config
        m8 = self._color_mask(hsv, c.min_saturation, c.min_value)
        if predicted is not None:
            # Front projection, while tracking: the dark disc keeps the projector off the ball, but the
            # bright wall around it washes the ball out in the camera (glare, blurred edges). Close to
            # where the ball should be, a paler and dimmer ball still counts.
            near = np.zeros_like(m8)
            reach = max(4, int(round(2.5 * max(self._last_r, 2.0))))
            cv2.circle(near, (int(predicted[0] * W), int(predicted[1] * H)), reach, 255, -1)
            m8 |= self._color_mask(hsv, c.min_saturation * 0.6, c.min_value * 0.6, 1.6) & near
        ex = self._exclusion()
        if ex is not None:
            m8[~ex] = 0
        mask = m8 > 0
        self.mask = m8
        if cv2.countNonZero(m8) < 3:
            return None
        # Fingers split the ball into pieces: close the gaps, then take the biggest
        # group plus any other group within about one ball radius of it.
        grown = cv2.dilate(m8, self._kernel, iterations=2)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(grown, connectivity=8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = 1 + int(np.argmax(areas))
        if predicted is not None:
            # something the projection lights up may be bigger than the ball: take the piece
            # nearest where the ball should be, if one is close enough
            reach = max(gate, 0.05)
            d = np.hypot(cents[1:, 0] / W - predicted[0], (cents[1:, 1] - predicted[1] * H) / W)
            if (d < reach).any():
                score = np.where(d < reach, np.log1p(areas) - 4.0 * d / reach, -np.inf)
                best = 1 + int(np.argmax(score))
        r_best = np.sqrt(areas[best - 1] / np.pi)
        keep = [best]
        for i in range(1, n):
            if i != best and np.hypot(*(cents[i] - cents[best])) < 2.0 * r_best + np.sqrt(stats[i, cv2.CC_STAT_AREA] / np.pi):
                keep.append(i)
        group = np.isin(labels, keep) & mask
        ys, xs = np.nonzero(group)
        if len(xs) < 3:
            return None
        self._last_r = float(np.sqrt(len(xs) / np.pi))
        return self._observation(xs, ys, t, conf=min(1.0, len(xs) / 30.0))

    def _lit(self, small, hsv, t, predicted, gate) -> Observation | None:
        c = self.config
        halo = self._color_mask(hsv, c.min_saturation, c.lit_min_value) > 0
        cv_ = int(c.core_value * 255)
        core = cv2.inRange(small, (cv_, cv_, cv_), (255, 255, 255)) > 0
        ex = self._exclusion()
        if ex is not None:
            halo &= ex
            core &= ex
        both = (halo | core).astype(np.uint8) * 255
        self.mask = both
        if cv2.countNonZero(both) < 3:
            return None
        grown = cv2.dilate(both, self._kernel)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(grown, connectivity=8)
        best, best_score = None, -1e9
        halo_dil = cv2.dilate(halo.astype(np.uint8), self._kernel).astype(bool)
        # Per-blob counts in one pass each, instead of slicing every blob.
        n_halo_all = np.bincount(labels[halo], minlength=n)
        touch_all = np.bincount(labels[core & halo_dil], minlength=n)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 4:
                continue
            n_halo = int(n_halo_all[i])
            core_touches_halo = touch_all[i] > 0
            fill = area / float(w * h)
            if n_halo == 0:
                # White only (the ball held high, blown out): accept only near the prediction.
                if predicted is None:
                    continue
                d = np.hypot(cents[i][0] / W - predicted[0], cents[i][1] / W - predicted[1] * H / W)
                if d > 0.08:
                    continue
            score = 1.0 * np.log(area) + 2.0 * core_touches_halo + 1.0 * fill + 0.5 * (n_halo > 0)
            if predicted is not None:
                d = np.hypot(cents[i][0] / W - predicted[0], (cents[i][1] - predicted[1] * H) / W)
                score -= 3.0 * d / max(gate, 1e-3)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            return None
        ys, xs = np.nonzero((labels == best) & (both > 0))
        if len(xs) < 3:
            return None
        return self._observation(xs, ys, t, conf=float(np.clip(best_score / 6.0, 0.2, 1.0)))

    @staticmethod
    def _observation(xs, ys, t, conf) -> Observation:
        cx, cy = xs.mean(), ys.mean()
        area = len(xs)
        el, ang = 1.0, 0.0
        if area >= 6:
            cov = np.cov(np.vstack([xs, ys]))
            ev, evec = np.linalg.eigh(cov)
            if ev[0] > 1e-6:
                el = float(np.sqrt(ev[1] / ev[0]))
                ang = float(np.arctan2(evec[1, 1], evec[0, 1]))
        return Observation(x=(cx + 0.5) / W, y=(cy + 0.5) / H, r=float(np.sqrt(area / np.pi)) / W,
                           conf=conf, t=t, area=area, elongation=el, angle=ang)

    def sample_color(self, frame_bgr: np.ndarray, x: float, y: float, radius: int = 3) -> dict:
        """Click-to-calibrate: read the ball's hue/saturation/value around (x, y)."""
        small = self.downscale(frame_bgr)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        px, py = int(x * W), int(y * H)
        patch = hsv[max(0, py - radius):py + radius + 1, max(0, px - radius):px + radius + 1].reshape(-1, 3)
        patch = patch[patch[:, 2] > 30]
        if len(patch) == 0:
            return {}
        # a small or distant ball fills only part of the patch: read the ball, not its dim rim
        patch = patch[patch[:, 2] >= 0.5 * patch[:, 2].max()]
        ang = patch[:, 0].astype(float) * 2 * np.pi / 180
        hue = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)
        sat = float(np.percentile(patch[:, 1], 20)) / 255
        val = float(np.percentile(patch[:, 2], 20)) / 255
        self.config.hue = hue
        self.config.min_saturation = round(max(0.3, sat * 0.8), 3)
        self.config.min_value = round(max(0.1, val * 0.5), 3)
        return {"hue": hue, "min_saturation": self.config.min_saturation, "min_value": self.config.min_value}
