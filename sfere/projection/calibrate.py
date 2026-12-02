"""The automatic projection setup: patterns on the projector, frames from the camera, the fit.

Runs as a script stepped once per output frame (tick), while the camera thread hands frames in
(feed). Each pattern counts from the moment it was on screen (shown, after the buffer swap), and
only camera frames taken after the round-trip latency belong to it, so a projector that adds a
lot of delay (this one: about 0.2 s) is no problem.

  1. black and white: where the projection is in the camera, and whether it's bright enough
  2. a DLP projector shows its colors one after another; with an exposure shorter than a turn of
     its color wheel the camera sees them as stripes, and some stripes look like the ball. If white
     comes out striped, the exposure goes to a whole number of turns (shortest first, the gain
     lowered to match) and the ball's color is read again at it
  3. black -> white flashes: the round-trip latency, projector to camera
  4. marker grids: camera <-> projector point pairs -> a plane
  5. Gray-code stripes (each with its inverse, which cancels light bouncing between the walls of a
     corner): where every 8x8 block of the projector lands. If the plane doesn't explain them, the
     surface isn't flat (a corner, a column, a ball) and the mapping follows the measurements;
     either way the measured area is split into flat faces and the rest
  6. color chart, three times at different heights: how the camera sees projected colors

With mode "lens" (the camera near the projector's lens, for a camera that will stand somewhere
else: rig.py), only steps 1, 3 and 5 run: the stripes are what the 3D setup needs.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .colors import ColorModel
from .mapping import Dense, Mapping, _pack as pack, find_surfaces
from .rig import pairs_json
from .patterns import (CHART_SHIFTS, GRIDS, GrayDecoder, MarkerReader, chart_colors, color_chart, correspondences,
                       gray_patterns, marker_grid, sample_patches)

BLACK = ("solid", (0.0, 0.0, 0.0))
WHITE = ("solid", (1.0, 1.0, 1.0))
STRIPES_STEADY = 0.01      # stripe_amplitude below this: the camera sees projected colors steadily


def stripe_amplitude(frame_bgr: np.ndarray, area: np.ndarray) -> float:
    """How much projected white changes color from row to row (a DLP color wheel against a short,
    rolling-shutter exposure): RMS of each row's chromaticity around its local average. About 0.07
    at 2.4 ms on a 4x wheel, 0.001 at one full turn (4.2 ms)."""
    f = frame_bgr.astype(np.float32)
    rows = []
    for y in range(f.shape[0]):
        m = area[y]
        if m.sum() > 30:
            c = f[y][m].mean(0)
            rows.append(c / max(float(c.sum()), 1e-3))
    if len(rows) < 80:
        return 0.0
    r = np.array(rows)
    k = 31
    trend = np.stack([np.convolve(r[:, i], np.ones(k) / k, mode="same") for i in range(3)], 1)
    d = (r - trend)[k:-k]
    return float(np.sqrt((d ** 2).mean(0)).mean())


def wheel_exposures(current: int, refresh: float = 60.0) -> list[int]:
    """Exposures (V4L2 units of 100 µs) lasting whole turns of a color wheel spinning 2 to 6 times
    per frame, longer than now and at most a frame long; shortest first."""
    out = set()
    for k in (6, 5, 4, 3, 2):
        for turns in (1, 2):
            e = int(round(10000 * turns / (refresh * k)))
            if current < e <= int(10000 / refresh) + 1:
                out.add(e)
    return sorted(out)


class CalibrationError(Exception):
    pass


class Calibrator:
    def __init__(self, proj_size: tuple[int, int], max_pattern_width: int = 1920, clock=time.monotonic,
                 camera=None, recalibrate_ball=None, refresh: float = 60.0, mode: str = "full"):
        """camera: (get, set) for the webcam's (exposure, gain), or None to leave it alone;
        recalibrate_ball(): read the ball's color again if it's being tracked (True if it was);
        mode: "full", or "lens" for the stripes alone, with the camera near the projector's lens."""
        self.mode = mode
        self.clock = clock
        self.camera = camera
        self.recalibrate_ball = recalibrate_ball
        self.refresh = refresh
        self.stripes = None
        self.exposure_change = None      # (before, after) exposure, when the setup changed it
        self.ball_recalibrated = False
        self.surface = {"flat": True, "faces": [], "seen": 0.0}
        w, h = proj_size
        k = min(1.0, max_pattern_width / max(w, 1))
        self.pattern_size = (max(64, int(w * k)), max(36, int(h * k)))
        self.proj_size = (int(w), int(h))
        self.pattern = BLACK
        self.state = "running"          # running | done | failed | cancelled
        self.message = "Starting"
        self.progress = 0.0
        self.result: dict | None = None
        self.cam_size = None
        self.latency = None
        self.markers_seen = 0
        self.markers_shown = 0
        self._lock = threading.Lock()
        self._window = None             # (t_from, max frames)
        self._frames: list[tuple[float, np.ndarray]] = []
        self._shown_at = None
        self._awaiting = True
        self._last_frame_t = None
        self._gen = self._script()
        self.started = clock()
        # SFERE_SETUP_DEBUG=<folder>: keep what the camera saw at each step
        self.debug_dir = Path(os.environ["SFERE_SETUP_DEBUG"]) if os.environ.get("SFERE_SETUP_DEBUG") else None

    # ------------------------------------------------------------------ plumbing
    def feed(self, frame: np.ndarray, t: float) -> None:
        """Camera thread: keep the frame if a step is collecting."""
        self._last_frame_t = t
        with self._lock:
            w = self._window
            if w is not None and t >= w[0] and len(self._frames) < w[1]:
                self._frames.append((t, frame))

    def shown(self, t: float) -> None:
        """Main thread, after the swap: the current pattern is on its way to the projector."""
        if self._awaiting:
            self._shown_at, self._awaiting = t, False

    def tick(self, now: float) -> None:
        if self.state != "running":
            return
        try:
            next(self._gen)
        except StopIteration:
            self.state, self.progress = "done", 1.0
        except CalibrationError as e:
            self.state, self.message = "failed", str(e)
        except Exception as e:      # a bug or a camera hiccup: report it, keep the show running
            self.state, self.message = "failed", f"{type(e).__name__}: {e}"
        if self.state != "running":
            self.pattern = BLACK

    def cancel(self) -> None:
        if self.state == "running":
            self.state, self.message, self.pattern = "cancelled", "Cancelled", BLACK

    def _show(self, pattern):
        """Put a pattern up; returns (via yield from) when it was first on screen."""
        self.pattern, self._awaiting, self._shown_at = pattern, True, None
        while self._awaiting:
            yield
        return self._shown_at

    def _wait(self, seconds: float):
        end = self.clock() + seconds
        while self.clock() < end:
            yield

    def _capture(self, pattern, settle: float, n: int = 3, timeout: float = 3.0):
        """Show a pattern and collect n camera frames taken at least `settle` s after it was shown."""
        t_shown = yield from self._show(pattern)
        with self._lock:
            self._frames, self._window = [], (t_shown + settle, n)
        end = self.clock() + settle + timeout
        while True:
            with self._lock:
                got = len(self._frames)
            if got >= n:
                break
            if self.clock() > end:
                if self._last_frame_t is None or self.clock() - self._last_frame_t > 1.0:
                    raise CalibrationError("No frames from the camera. Is it connected and running?")
                break
            yield
        with self._lock:
            frames, self._window, self._frames = self._frames, None, []
        if not frames:
            raise CalibrationError("No frames from the camera. Is it connected and running?")
        return frames

    @staticmethod
    def _median(frames) -> np.ndarray:
        return np.median(np.stack([f for _, f in frames]), axis=0).astype(np.uint8)

    @staticmethod
    def _agreeing(frames):
        """Drop frames that differ from the rest (one still showing the pattern before, or a flash)."""
        if len(frames) < 3:
            return frames
        small = [cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) for _, f in frames]
        med = np.median(np.stack(small), axis=0)
        d = np.array([np.abs(s - med).mean() for s in small])
        keep = d <= max(4.0, 2.0 * float(np.median(d)))
        return [f for f, k in zip(frames, keep) if k]

    def _steady_exposure(self, white: np.ndarray, area: np.ndarray):
        """Try exposures of whole color-wheel turns until projected white stops striping; keeps the
        best. Returns a white frame at the exposure kept."""
        get, set_ = self.camera
        e0, g0 = get()
        self.message = "The projector's colors flicker for the camera: finding a steady exposure"
        best = (self.stripes, e0, g0, white)
        for e in wheel_exposures(int(e0), self.refresh):
            g = int(round(min(255, max(0, g0 * e0 / e))))       # the same brightness, less gain
            set_(e, g)
            yield from self._show(BLACK)                       # a fresh white below: the change must show
            yield from self._wait(0.25)
            frame = self._median((yield from self._capture(WHITE, 0.7)))
            amp = stripe_amplitude(frame, area)
            self._dump(f"1_white_e{e}", frame)
            if amp < best[0]:
                best = (amp, e, g, frame)
            if amp < STRIPES_STEADY:
                break
        amp, e, g, frame = best
        if e != e0:
            self.exposure_change = (int(e0), int(e))
        set_(e, g)
        self.stripes = amp
        return frame

    def _dump(self, name: str, img: np.ndarray) -> None:
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.debug_dir / f"{name}.png"), img)

    # ------------------------------------------------------------------ the script
    def _script(self):
        # 1. where the projection is, and how bright
        self.message = "Looking for the projection"
        black = self._median((yield from self._capture(BLACK, 0.9)))
        self.progress = 0.05
        white = self._median((yield from self._capture(WHITE, 0.9)))
        self.progress = 0.1
        self.cam_size = (black.shape[1], black.shape[0])
        self._dump("0_black", black)
        self._dump("1_white", white)
        g_black = cv2.cvtColor(black, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_white = cv2.cvtColor(white, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = cv2.GaussianBlur(g_white - g_black, (0, 0), 2)
        top = float(np.percentile(diff, 99.5))
        area = diff > max(10.0, 0.3 * top)
        if area.mean() < 0.005 or top < 20:
            raise CalibrationError("The camera can't see the projection. Point the camera at the wall, check "
                                   "that the output is on the projector, or raise the camera's exposure.")
        self.stripes = stripe_amplitude(white, area)
        lens = self.mode == "lens"
        if self.stripes > STRIPES_STEADY and self.camera is not None and not lens:
            white = yield from self._steady_exposure(white, area)
            black = self._median((yield from self._capture(BLACK, 0.9)))
            if self.recalibrate_ball is not None:
                self.ball_recalibrated = bool(self.recalibrate_ball())
            g_black = cv2.cvtColor(black, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g_white = cv2.cvtColor(white, cv2.COLOR_BGR2GRAY).astype(np.float32)
            diff = cv2.GaussianBlur(g_white - g_black, (0, 0), 2)
            area = diff > max(10.0, 0.3 * float(np.percentile(diff, 99.5)))
        contrast = float(np.median(diff[area]))
        dark_level, bright_level = float(g_black[area].mean()), float(g_white[area].mean())

        # 2. latency: how long until the camera sees a change on the projector
        self.message = "Measuring the delay from projector to camera"
        lat, gaps = [], []
        thresh = dark_level + 0.5 * (bright_level - dark_level)
        for k in range(3):
            yield from self._show(BLACK)
            yield from self._wait(0.45)
            t_on = yield from self._show(WHITE)
            with self._lock:
                self._frames, self._window = [], (t_on, 40)
            yield from self._wait(0.9)
            with self._lock:
                frames, self._window, self._frames = self._frames, None, []
            gaps += list(np.diff([t for t, _ in frames]))
            for t, f in frames:
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                if float(g[area].mean()) > thresh:
                    lat.append(t - t_on)
                    break
            self.progress = 0.15 + 0.05 * k
        if not lat:
            raise CalibrationError("The camera never saw the projection change. Is the output on the projector?")
        # the first frame to see the change comes on average half a frame after it: take that off
        frame_s = float(np.median(gaps)) if gaps else 1 / 30
        self.latency = max(0.0, float(np.median(lat)) - frame_s / 2)
        # a full frame (not one the change caught halfway down) comes a frame later; the projector
        # or the compositor now and then takes a frame or two longer
        settle = float(np.max(lat)) + frame_s + 0.12

        # 3. marker grids
        self.message = "Finding the markers"
        reader = MarkerReader()
        cam_pts, proj_pts = [], []
        first_id = 0
        for gi, (cols, rows, off) in enumerate(() if lens else GRIDS):
            img, corners = marker_grid(self.pattern_size, cols, rows, off, first_id=first_id)
            first_id += len(corners)
            frames = self._agreeing((yield from self._capture(("image", img), settle, n=3)))
            self._dump(f"2_markers{gi}", frames[-1][1])
            seen: dict[int, list] = {}
            for _, f in frames:
                for k, c in reader.read(f).items():
                    if k in corners:
                        seen.setdefault(k, []).append(c)
            for k, cs in seen.items():
                cam_pts.append(np.mean(cs, axis=0))
                proj_pts.append(corners[k])
            self.markers_seen += len(seen)
            self.markers_shown += len(corners)
            self.progress = 0.25 + 0.06 * gi
            yield
        mapping = None
        if cam_pts:
            try:
                mapping = Mapping.fit(np.concatenate(cam_pts), np.concatenate(proj_pts), self.cam_size, self.proj_size)
            except ValueError:
                mapping = None          # markers torn across a corner or a curve: the stripes below decide

        # 4. stripes: where every block of the projector lands, whatever the surface's shape
        self.message = "Measuring the surface"
        decoder = GrayDecoder(self.pattern_size)
        patterns = list(gray_patterns(self.pattern_size))
        for k, (axis, bit, img, inv) in enumerate(patterns):
            seen = self._median(self._agreeing((yield from self._capture(("image", img), settle, n=2))))
            seen_inv = self._median(self._agreeing((yield from self._capture(("image", inv), settle, n=2))))
            decoder.add(axis, bit, seen, seen_inv)
            if k == len(patterns) - 1:
                self._dump("4_stripes_last", seen)
            self.progress = 0.45 + 0.3 * (k + 1) / len(patterns)
        col, row = decoder.decode()
        cam_d, proj_d, cells = correspondences(col, row, self.pattern_size)
        grid = (decoder.n["x"], decoder.n["y"])
        if mapping is None:
            if len(cam_d) < 200:
                raise CalibrationError(f"The camera found only {self.markers_seen} of {self.markers_shown} markers "
                                       "and too little of the stripes. Check the camera's focus and that it sees "
                                       "the whole projection.")
            pick = np.random.default_rng(2).choice(len(cam_d), min(len(cam_d), 4000), replace=False)
            mapping = Mapping.fit(cam_d[pick], proj_d[pick], self.cam_size, self.proj_size)
        surface = {"flat": True, "faces": [], "seen": 0.0}
        if len(cam_d) >= 200:
            err = np.linalg.norm((mapping.inverse(proj_d) - cam_d) * self.cam_size, axis=1)
            labels, shares = find_surfaces(cam_d, proj_d, cells, grid, self.cam_size)
            flat = float(np.percentile(err, 90)) < 2.5
            if not flat:
                mapping.dense = Dense.build(cam_d, proj_d, cells, grid, self.cam_size)
            surface = {"flat": flat, "planar_error_p90_px": round(float(np.percentile(err, 90)), 2),
                       "faces": [round(x, 3) for x in shares], "seen": round(len(cam_d) / (grid[0] * grid[1]), 3),
                       "cells": list(grid), "labels": pack(labels)}
        self.surface = surface
        self.message = f"Mapped: {mapping.points} points within {mapping.rms_px:.2f} camera pixels"
        stripe_pairs = pairs_json(cam_d, proj_d, cells)
        if lens:
            self.result = {"version": 1, "mode": "lens", "proj_size": list(self.proj_size),
                           "cam_size": list(self.cam_size), "pattern_size": list(self.pattern_size),
                           "seen": surface["seen"], "stripe_pairs": stripe_pairs}
            self.message = (f"Done near the lens: the camera saw {surface['seen']:.0%} of the projection. Now put "
                            "the camera at its place and run the setup again")
            self.pattern = BLACK
            return

        # 4. how the camera sees projected colors
        self.message = "Measuring colors"
        _, chart_hsv = chart_colors()
        samples = [[] for _ in range(len(chart_hsv))]
        rng = np.random.default_rng(1)
        for s in range(CHART_SHIFTS):
            img, rects = color_chart(self.pattern_size, s)
            frames = self._agreeing((yield from self._capture(("image", img), settle, n=3)))
            self._dump(f"3_colors{s}", frames[-1][1])
            for _, f in frames:
                hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
                for i, px in enumerate(sample_patches(hsv, rects, mapping.proj_to_cam, per_patch=24, rng=rng)):
                    samples[i].append(px)
            self.progress = 0.8 + 0.06 * s
            yield
        k = 200
        packed = np.zeros((len(samples), k, 3), np.uint8)
        for i, parts in enumerate(samples):
            px = np.concatenate(parts) if parts else np.zeros((0, 3), np.uint8)
            if len(px) == 0:
                continue
            packed[i] = px[rng.choice(len(px), k, replace=len(px) < k)]
        whsv = cv2.cvtColor(white, cv2.COLOR_BGR2HSV)[area]
        white_samples = whsv[rng.choice(len(whsv), min(len(whsv), 3000), replace=False)]
        colors = ColorModel(chart_hsv, packed, white_samples)

        self.result = {
            "version": 1,
            "proj_size": list(self.proj_size),
            "cam_size": list(self.cam_size),
            "mapping": mapping.to_json(),
            "latency_s": round(self.latency, 4),
            "latency_trials_s": [round(x, 4) for x in lat],
            "contrast": round(contrast, 1),
            "stripes": round(float(self.stripes or 0.0), 4),
            "exposure_change": list(self.exposure_change) if self.exposure_change else None,
            "ball_recalibrated": self.ball_recalibrated,
            "markers": [self.markers_seen, self.markers_shown],
            "pairs": {"cam": np.concatenate(cam_pts).round(6).tolist() if cam_pts else [],
                      "proj": np.concatenate(proj_pts).round(6).tolist() if proj_pts else []},
            "surface": self.surface,
            "pattern_size": list(self.pattern_size),
            "stripe_pairs": stripe_pairs,
            "colors": colors.to_json(),
        }
        self.message = (f"Done: {self.markers_seen} of {self.markers_shown} markers, {mapping.points} points within "
                        f"{mapping.rms_px:.2f} camera pixels, {self.latency * 1000:.0f} ms delay")
        if not self.surface["flat"]:
            n = len(self.surface["faces"])
            self.message += (f". The surface isn't flat ({n} flat face{'s' if n != 1 else ''} found"
                             f"{', and curved areas' if sum(self.surface['faces']) < 0.9 else ''}): "
                             "the measured surface is used")
        if self.exposure_change:
            a, b = self.exposure_change
            self.message += (f". Camera exposure {a / 10:.1f} -> {b / 10:.1f} ms, so the projector's colors stay "
                             "steady for the camera" + (", and the ball's color read again" if self.ball_recalibrated
                                                       else ": calibrate the ball again (Camera tab, projector dark)"))
        elif self.stripes and self.stripes > STRIPES_STEADY:
            self.message += (". The projector's colors flicker for the camera (a DLP color wheel); an exposure of "
                             "whole wheel turns would steady them")
        self.pattern = BLACK
