"""Front projection: the projector lights a wall, the performer dances in front of it, and the
webcam on the projector sees the whole projection (PLAN.md §10).

Projection is the hub the app, the control window and the agent tools share:
  - the automatic setup (calibrate.py) measures where the projector's pixels land in the camera,
    the delay from projector to camera, and how the camera sees projected colors;
  - with that, the ball is placed where the projector reaches it, a dark disc keeps light off it
    (predicted ahead by the measured delay), and colors the camera could take for the ball are
    kept out of the effects and the output;
  - the corner pin and masks shape the picture on the wall (by hand, with guides on the wall);
  - a camera standing away from the projector (rig.py) needs a second setup near the lens: the ball
    is then placed in 3D, its distance from its size.
Settings live in settings.toml [projection]; the measurements in projection.json next to it (the
setup near the lens in projection-lens.json).
"""
from __future__ import annotations

import colorsys
import json
import time

import cv2
import numpy as np

from .. import settings as settings_mod
from ..fx.base import ScreenBall
from .calibrate import Calibrator
from .colors import ColorModel, avoid, default_bands
from .mapping import Mapping, _unpack, apply_h, convex_quad, corner_pin
from . import lens as lens_mod, pov
from .rig import Rig, RigError, _pairs as rig_pairs, solve as solve_rig
from .patterns import test_card

DEFAULT_LATENCY = 0.15       # before the setup has measured it
GUIDE_WIDTH = 1280           # pixels across the guides image
LOST_DISC_S = 0.6            # the disc stays this long where the ball was lost
RADIUS_HOLD_S = 8.0          # the disc's size lets go of a larger ball over this long
FOLLOW_STEP_M = 0.005        # a point of view following the ball moves in steps this fine


def path():
    return settings_mod.PATH.parent / "projection.json"


def lens_path():
    return settings_mod.PATH.parent / "projection-lens.json"


M_PER_IN = 0.0254


def length(m: float, units: str = "metric", small: bool = False) -> str:
    """A length for people: meters (millimeters when small), or feet and inches."""
    if units != "imperial":
        return f"{m * 1000:.0f} mm" if small else f"{m:.2f} m"
    inches = m / M_PER_IN
    if small:
        return f"{inches:.1f} in ({m * 1000:.0f} mm)"
    if abs(inches) < 12:
        return f"{inches:.1f} in"
    ft, rest = divmod(round(abs(inches)), 12)
    return f"{'-' if inches < 0 else ''}{ft} ft {rest} in"


class Projection:
    def __init__(self, settings: dict, save: bool = True):
        self.settings = settings
        self.cfg = settings["projection"]
        self.can_save = save
        self.calib: dict | None = None
        self.mapping: Mapping | None = None
        self.colors: ColorModel | None = None
        self.load_error = ""
        self.calibrator: Calibrator | None = None
        self.last_result = ""           # how the last setup went, for the control window
        self.last_failed = False
        self.test: str | None = None    # "card" (grid, circle, corners) or "white", instead of the scene
        self.guides = False             # show the corner pin and masks on the projection
        self.draft: list = []           # a mask being drawn: projector points
        self.selected = None            # the corner picked for nudging (0..3)
        self.dim = 1.0
        self._lost_for = 0.0
        self._radius = 0.0              # the ball's radius for the disc: rises at once, falls slowly
        self._last_disc = None          # (a, b, radius, time): kept a moment after the ball is lost
        self.last_mask = None           # (a, b, radius as a fraction of the width): the disc drawn last
        self.last_ball_proj = None      # where the ball is placed (projector coordinates)
        self.lens: dict | None = None   # the setup near the projector's lens (camera apart)
        self._rig: Rig | None = None
        self._unit_rig: Rig | None = None   # solved at 1 m between camera and projector; scaled to the setting
        self._rig_scale = None
        self._rig_key = None
        self.rig_error = ""
        self._depth = None              # the ball's distance from the camera (m), smoothed; camera apart
        self._depth_t = 0.0
        self._lens_cache: dict = {}
        self._view_key = None
        self._view = None
        self._ball_room = None          # the ball in the room (m), smoothed, for a point of view that follows it
        self.view_error = ""
        self._card = None
        self._guide_key = None
        self._guide_img = None
        self.load()

    # ------------------------------------------------------------------ state
    @property
    def on(self) -> bool:
        return bool(self.cfg.get("enabled"))

    @property
    def calibrated(self) -> bool:
        return self.mapping is not None

    @property
    def tracking(self) -> bool:
        """The ball is placed through the calibration (and can be masked)."""
        return self.on and self.calibrated

    @property
    def calibrating(self) -> bool:
        return self.calibrator is not None and self.calibrator.state == "running"

    @property
    def drives_output(self) -> bool:
        return self.on or self.calibrating or self.test is not None

    @property
    def latency(self) -> float:
        """Seconds from a camera frame's moment to the projector showing the frame drawn from it."""
        base = self.calib.get("latency_s", DEFAULT_LATENCY) if self.calib else DEFAULT_LATENCY
        return max(0.0, base + float(self.cfg.get("latency_adjust_ms", 0.0)) / 1000)

    @property
    def corners(self) -> np.ndarray:
        c = np.asarray(self.cfg.get("corners") or [[0, 0], [1, 0], [1, 1], [0, 1]], np.float64).reshape(4, 2)
        return c if convex_quad(c) else np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)

    @property
    def warp(self) -> np.ndarray:
        return corner_pin(self.corners)

    @property
    def warp_inv(self) -> np.ndarray:
        return np.linalg.inv(self.warp)

    @property
    def offset(self) -> np.ndarray:
        return np.asarray(self.cfg.get("mask_offset") or (0.0, 0.0), np.float64)

    # ------------------------------------------------------------------ measurements on disk
    def load(self) -> None:
        self.calib = self.mapping = self.colors = None
        self.surface = None
        self._rig_key = None
        try:
            self.lens = json.loads(lens_path().read_text())
        except (OSError, ValueError):
            self.lens = None
        try:
            data = json.loads(path().read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            self.load_error = f"projection.json is unreadable ({e}); run the setup again"
            return
        try:
            self.mapping = Mapping.from_json(data["mapping"])
            self.colors = ColorModel.from_json(data["colors"]) if data.get("colors") else None
            self.calib = data
            self._read_surface()
        except (KeyError, TypeError, ValueError) as e:
            self.mapping = self.colors = None
            self.load_error = f"projection.json is incomplete ({e}); run the setup again"

    def _read_surface(self) -> None:
        """The surfaces the setup found: a label grid over the projector (-1 unseen, 0 other, 1.. flat faces)."""
        surf = (self.calib or {}).get("surface") or {}
        self.surface = dict(surf)
        self.surface["labels"] = _unpack(surf["labels"]) if surf.get("labels") else None
        self._allow_key = None

    def allowed(self) -> np.ndarray | None:
        """Where light may go, from the surfaces found (settings projection.light: "all", "seen" = where the
        camera saw the projection land, or a list of face numbers), as a 0/255 image over the projector, or None."""
        light = self.cfg.get("light", "all")
        labels = (self.surface or {}).get("labels")
        if labels is None or light == "all" or not light:
            return None
        key = (repr(light), id(labels))
        if getattr(self, "_allow_key", None) != key:
            if light == "seen":
                ok = labels >= 0
            else:
                ok = np.isin(labels, [int(v) for v in light])
                # the cells on a crease belong to no face: keep the seam between lit faces lit
                ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            self._allow_img, self._allow_key = (ok * 255).astype(np.uint8), key
        return self._allow_img

    def save(self) -> None:
        if self.calib is None or not self.can_save:
            return
        self._write(path(), self.calib)

    @staticmethod
    def _write(p, data) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(p)

    def forget_lens(self) -> None:
        self.lens, self._rig_key = None, None
        if self.can_save:
            try:
                lens_path().unlink()
            except FileNotFoundError:
                pass

    def forget(self) -> None:
        """Drop the measurements (the corner pin and masks stay)."""
        self.calib = self.mapping = self.colors = self.surface = None
        if self.can_save:
            try:
                path().unlink()
            except FileNotFoundError:
                pass

    # ------------------------------------------------------------------ automatic setup
    def start(self, proj_size: tuple[int, int], display: str | None, camera_info: dict, mode: str = "full",
              **steady) -> Calibrator:
        """steady: camera=(get, set) of the webcam's exposure and gain, recalibrate_ball, refresh: let
        the setup steady a DLP projector's colors for the camera (Calibrator). mode "lens": the setup
        with the camera near the projector's lens (camera apart)."""
        if not self.cfg.get("steady_exposure", True) or mode == "lens":
            steady.pop("camera", None)
        if mode == "lens":
            steady.pop("recalibrate_ball", None)
        self.calibrator = Calibrator(proj_size, mode=mode, **steady)
        self._calib_meta = {"display": display, "camera": camera_info, "time": time.strftime("%Y-%m-%d %H:%M")}
        self.last_result = ""
        return self.calibrator

    def cancel(self) -> None:
        if self.calibrator:
            self.calibrator.cancel()
            self.last_result = "Setup cancelled"

    def feed(self, frame, t: float) -> None:
        """Camera thread."""
        c = self.calibrator
        if c is not None and c.state == "running":
            c.feed(frame, t)

    def tick(self, now: float):
        """Main thread, before drawing: step the setup; returns the pattern to show, or None."""
        c = self.calibrator
        if c is None:
            return None
        if c.state == "running":
            c.tick(now)
        if c.state == "running":
            return c.pattern
        if c.state == "done" and c.result is not None and c.mode == "lens":
            self.lens = {**c.result, **self._calib_meta}
            self._rig_key = None
            if self.can_save:
                self._write(lens_path(), self.lens)
        elif c.state == "done" and c.result is not None:
            self.calib = {**c.result, **self._calib_meta}
            self.mapping = Mapping.from_json(self.calib["mapping"])
            self.colors = ColorModel.from_json(self.calib["colors"])
            self._read_surface()
            self.load_error = ""
            self.save()
            self.cfg["enabled"] = True
            self._guide_key = None
            self._rig_key = None
            if self.cfg.get("camera_apart") and self.rig is None and self.rig_error:
                c.message += f". The camera's place couldn't be worked out: {self.rig_error}"
            elif self.rig is not None:
                c.message += ". " + self.rig_text()
        self.last_result = c.message
        self.last_failed = c.state == "failed"
        self.calibrator = None
        return None

    def shown(self, t: float) -> None:
        if self.calibrator is not None:
            self.calibrator.shown(t)

    # ------------------------------------------------------------------ the camera's lens (lens.py)
    def lens_measured(self, which: str = "here") -> dict | None:
        """How the setup measured the camera's lens: which "here" (the usual setup) or "lens" (the one
        near the projector's lens). None without stripes measured on a flat face."""
        d = self.calib if which == "here" else self.lens
        labels = (self.surface or {}).get("labels")
        if not d or not d.get("stripe_pairs") or labels is None:
            return None
        if self.lens and which == "lens" and \
                list(self.lens.get("pattern_size", [])) != list((self.calib or {}).get("pattern_size", [])):
            return None
        key = (which, id(d), id(labels))
        if key not in self._lens_cache:
            cells, cam, proj = rig_pairs(d["stripe_pairs"])
            self._lens_cache = {k: v for k, v in self._lens_cache.items() if k[0] != which}
            self._lens_cache[key] = lens_mod.measure(cam, proj, cells, labels.astype(int), tuple(d["cam_size"]))
        return self._lens_cache[key]

    def lens_pct(self, which: str = "here") -> float:
        mode = self.cfg.get("lens", "measured")
        if mode == "off":
            return 0.0
        if mode == "manual":
            return float(self.cfg.get("lens_corner_pct", 0.0))
        m = self.lens_measured(which)
        return float(m["corner_pct"]) if m else 0.0

    def lens_k(self, which: str = "here") -> float:
        d = self.calib if which == "here" else self.lens
        size = tuple((d or {}).get("cam_size") or (1280, 720))
        return lens_mod.k_from_pct(self.lens_pct(which), size)

    # ------------------------------------------------------------------ camera apart: the rig in 3D
    @property
    def rig(self) -> Rig | None:
        """The camera and projector in 3D (rig.py), when the camera stands apart and both setups are
        done; worked out again when the measurements or the settings behind it change."""
        cfg = self.cfg
        if not cfg.get("camera_apart") or not self.calibrated:
            self.rig_error = ""
            return None
        here = (self.calib or {}).get("stripe_pairs")
        hfov = float(cfg.get("camera_hfov_deg", 0.0))
        scale = (float(cfg.get("camera_distance_m", 0.9)), float(cfg.get("ball_diameter_mm", 80.0)) / 1000)
        k_lens, k_here = self.lens_k("lens"), self.lens_k("here")
        key = (id(self.calib), id(self.lens), hfov, k_lens, k_here)
        if key == self._rig_key:
            if self._unit_rig is not None and scale != self._rig_scale:
                self._rig, self._rig_scale = self._unit_rig.scaled(*scale), scale
            return self._rig
        self._rig_key, self._rig, self._unit_rig, self.rig_error = key, None, None, ""
        if self.lens is None:
            self.rig_error = "no setup near the projector's lens yet"
        elif here is None:
            self.rig_error = "the setup from the camera's place is from an older sfere: run it again"
        elif list(self.lens.get("proj_size", [])) != list(self.calib.get("proj_size", [])) or \
                list(self.lens.get("pattern_size", [])) != list(self.calib.get("pattern_size", [])):
            self.rig_error = "the projector's resolution changed between the two setups: run both again"
        elif list(self.lens.get("cam_size", [])) != list(self.calib.get("cam_size", [])):
            self.rig_error = "the camera's resolution changed between the two setups: run both again"
        else:
            try:
                self._unit_rig = solve_rig(self.lens["stripe_pairs"], here, tuple(self.calib["cam_size"]),
                                           tuple(self.calib["proj_size"]), hfov, 1.0, scale[1], k_lens, k_here)
                self._rig, self._rig_scale = self._unit_rig.scaled(*scale), scale
            except (RigError, ValueError, KeyError, cv2.error) as e:
                self.rig_error = str(e)
        self._depth = None
        return self._rig

    def rig_text(self) -> str:
        rig = self.rig
        if rig is None:
            return self.rig_error
        r, u = rig.report, self.cfg.get("units", "metric")
        x, y, z = r["camera_from_projector_m"]
        side = f"{length(abs(x), u)} {'right' if x > 0 else 'left'}"
        up = f"{length(abs(y), u)} {'below' if y > 0 else 'above'}"
        ahead = f"{length(abs(z), u)} {'in front' if z > 0 else 'behind'}"
        near, far = r["wall_distance_m"]
        text = (f"The camera is {side}, {up} and {ahead} of the projector (seen from the projector); the wall is "
                f"{length(near, u)} to {length(far, u)} from the camera. Camera field of "
                f"view {r['camera_hfov_deg']:.0f}°, projector {r['projector_hfov_deg']:.0f}°; the views fit within "
                f"{r['camera_residual_px']:.1f} camera and {r['projector_residual_px']:.1f} projector pixels")
        if "corner_angle_deg" in r:
            text += f"; the corner measures {r['corner_angle_deg']:.0f}°"
        lens_fov = r.get("lens_setup_hfov_deg", r["camera_hfov_deg"])
        if abs(lens_fov - r["camera_hfov_deg"]) > 2:
            text += (f". The camera was zoomed differently for the setup near the lens ({lens_fov:.0f}° across): "
                     "that's fine, each setup's was measured")
        return text

    def _ball_depth(self, ball) -> float | None:
        """The ball's distance from the camera, smoothed (camera apart)."""
        rig = self.rig
        if rig is None:
            return None
        now = time.monotonic()
        if ball.state != "lost" and ball.r > 0 and now > self._depth_t:
            d = float(rig.distance([[ball.x_now, ball.y_now]], ball.r)[0])
            if self._depth is None:
                self._depth = d
            else:
                k = min(1.0, (now - self._depth_t) / max(float(self.cfg.get("depth_smoothing_s", 0.15)), 1e-3))
                self._depth = float(np.exp(np.log(self._depth) + (np.log(d) - np.log(self._depth)) * k))
            self._depth_t = now
        return self._depth

    def _place(self, cam_pts, ball) -> np.ndarray:
        """Camera points on the ball -> projector, plus the nudge that puts the disc on the ball: through
        the rig at the ball's distance with the camera apart, else through the wall mapping."""
        pts = np.asarray(cam_pts, np.float64).reshape(-1, 2)
        d = self._ball_depth(ball)
        if d is None:
            return self.mapping.cam_to_proj(pts) + self.offset
        return self.rig.to_projector(pts, np.full(len(pts), d))[0] + self.offset

    def measure_ball_at_wall(self, ball) -> str:
        """The ball held against the wall (camera apart): its distance is the wall's, so its apparent
        size gives its diameter, as the tracker reads it. Returns what happened."""
        rig = self.rig
        if rig is None:
            return "Needs both setups with the camera apart: " + (self.rig_error or "")
        if ball.state == "lost" or ball.r <= 0:
            return "The ball isn't being tracked"
        d = float(rig.wall_distance([[ball.x_now, ball.y_now]])[0])
        if not np.isfinite(d):
            return "The wall wasn't measured where the ball is: hold it inside the projection"
        r_px = float(rig.seen_radius_px([[ball.x_now, ball.y_now]], ball.r)[0])
        diameter = 2 * r_px * (d - rig.ball_r) / rig.K[0, 0]
        if not 0.01 < diameter < 0.5:
            return f"That makes the ball {diameter * 1000:.0f} mm across, which can't be right: try again"
        # (d - radius): the ball's center is a radius out from the wall; refine with the new radius
        diameter = 2 * r_px * (d - diameter / 2) / rig.K[0, 0]
        self.cfg["ball_diameter_mm"] = round(diameter * 1000, 1)
        u = self.cfg.get("units", "metric")
        return f"The ball measures {length(diameter, u, small=True)} across, {length(d, u)} from the camera"

    # ------------------------------------------------------------------ point of view (pov.py)
    def eye_and_target(self, follow: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
        """The custom eye and what it looks at, in the room (m); defaults: the camera, the wall's middle.
        With follow, as the ball moves them (pov_follow); without, as set."""
        rig = self.rig
        if rig is None or rig.surface is None:
            return None
        eye, target = self.cfg.get("pov_eye") or [], self.cfg.get("pov_target") or []
        eye = np.asarray(eye, np.float64) if len(eye) == 3 else rig.camera_in_room
        target = np.asarray(target, np.float64) if len(target) == 3 else pov.wall_center(rig)
        ball = self.followed_ball() if follow else None
        if ball is not None:
            ball = np.round(ball / FOLLOW_STEP_M) * FOLLOW_STEP_M     # the view is worked out again per step
            if self.cfg.get("pov_follow") == "look":    # pan and tilt: the eye turns to the ball
                target = ball
            else:                                       # left-right and up-down: the eye moves with the ball
                eye = np.array([ball[0], ball[1], eye[2]])
        return eye, target

    def followed_ball(self) -> np.ndarray | None:
        """Where the point of view's eye follows the ball to (room, m), or None: not following, or the
        ball not placed in the room yet (the eye and target as set are used meanwhile)."""
        if self.cfg.get("pov", "projector") != "custom" or self.cfg.get("pov_follow", "off") not in ("look", "move"):
            return None
        return self._ball_room

    def follow_ball(self, ball, dt: float) -> None:
        """Each frame: the ball's place in the room for a point of view that follows it (pov_follow),
        smoothed so the picture doesn't shake with the tracker. Where the ball was lost it stays put."""
        if self.cfg.get("pov", "projector") != "custom" or self.cfg.get("pov_follow", "off") not in ("look", "move"):
            self._ball_room = None
            return
        if ball.state == "lost" or ball.r <= 0 or self.rig is None:
            return
        d = self._ball_depth(ball)
        if d is None:
            return
        lead = bool(self.cfg.get("lead_visuals", True))
        c = [ball.x, ball.y] if lead else [ball.x_now, ball.y_now]
        _, XA = self.rig.to_projector([c], [d])
        P = self.rig.to_room(XA)[0]
        if not np.isfinite(P).all():
            return
        if self._ball_room is None:
            self._ball_room = P
        else:
            k = min(1.0, max(dt, 0.0) / max(float(self.cfg.get("pov_follow_smoothing_s", 0.3)), 1e-3))
            self._ball_room = self._ball_room + (P - self._ball_room) * k

    @property
    def view(self) -> np.ndarray | None:
        """The grid from the projector's frame to the picture as the chosen eye sees it, or None for
        the projector's own (pov.py)."""
        mode = self.cfg.get("pov", "projector")
        if mode == "projector" or not self.calibrated:
            self.view_error = ""
            return None
        m = self.mapping
        aspect = m.proj_size[0] / m.proj_size[1]
        if mode == "camera":
            key = ("camera", id(m), id((self.surface or {}).get("labels")), self.lens_k())
        else:
            et = self.eye_and_target()
            key = ("custom", None if et is None else (tuple(et[0].round(4)), tuple(et[1].round(4))), id(self._rig))
        if key == self._view_key:
            return self._view
        self._view_key, self._view, self.view_error = key, None, ""
        if mode == "camera":
            self._view = pov.camera_view(m, (self.surface or {}).get("labels"), aspect, self.lens_k())
        elif key[1] is None:
            self.view_error = ("an eye anywhere in the room needs the camera apart from the projector and both "
                               "setups" + (f" ({self.rig_error})" if self.rig_error else ""))
        else:
            self._view = pov.eye_view(self._rig, *self.eye_and_target(), aspect)
            if self._view is None:
                self.view_error = "from there the eye sees none of the projection"
        self._guide_key = None
        return self._view

    def proj_to_view(self, p) -> np.ndarray:
        """Projector points -> the chosen eye's picture plane (where the corner pin works)."""
        v = self.view
        p = np.asarray(p, np.float64).reshape(-1, 2)
        return p if v is None else pov.sample(v, p)

    def view_to_proj(self, q) -> np.ndarray:
        v = self.view
        q = np.asarray(q, np.float64).reshape(-1, 2)
        return q if v is None else pov.inverse(v, q)

    # ------------------------------------------------------------------ the ball
    def proj_point(self, cam_xy) -> np.ndarray:
        """Camera -> projector, plus the nudge that puts the disc on the ball (through the wall)."""
        return self.mapping.cam_to_proj(np.asarray(cam_xy, np.float64).reshape(-1, 2))[0] + self.offset

    def ball_to_canvas(self, b, aspect: float, flip=(1.0, 1.0)) -> ScreenBall:
        """A ball in raw camera coordinates -> the scene's screen units, through the calibration and
        the corner pin. With lead_visuals, the visuals follow where the ball will be when the frame
        reaches the wall."""
        m = self.mapping
        cw, ch = m.cam_size
        lead = bool(self.cfg.get("lead_visuals", True))
        c = np.array([b.x, b.y] if lead else [b.x_now, b.y_now], np.float64)
        rx, ry, dt = b.r, b.r * cw / ch, 0.05
        pts = np.array([c, c + (rx, 0), c - (rx, 0), c + (0, ry), c - (0, ry), c + (b.vx * dt, b.vy * dt)])
        p = self._place(pts, b)
        q = apply_h(self.warp_inv, self.proj_to_view(p))
        s = np.c_[q[:, 0] * aspect, 1.0 - q[:, 1]]
        r = 0.25 * (np.hypot(*(s[1] - s[2])) + np.hypot(*(s[3] - s[4])))
        vel = (s[5] - s[0]) / dt
        u, v = float(q[0, 0]), float(1.0 - q[0, 1])
        if flip[0] < 0:
            u, vel[0] = 1.0 - u, -vel[0]
        if flip[1] < 0:
            v, vel[1] = 1.0 - v, -vel[1]
        self.last_ball_proj = p[0] if b.visible > 0 else None
        return ScreenBall(x=u * aspect, y=v, r=min(float(r), 0.06), r_raw=float(r), vx=float(vel[0]), vy=float(vel[1]),
                          speed=b.speed, accel=b.accel, angle=b.angle, curvature=b.curvature, visible=b.visible,
                          u=u, v=v)

    def ball_mask(self, engine, ball, now: float, dt: float, size: tuple[int, int], extra: float = 0.0):
        """The dark disc's uniforms (seg, shape) for the output, and the dimming while the ball is lost."""
        cfg = self.cfg
        self._update_dim(ball, dt)
        outline = 2.0 if self.guides and self.tracking else 0.0
        none = (0.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)
        if not (self.tracking and cfg.get("ball_mask", True)):
            self.last_mask = self._last_disc = None
            return none
        w, feather = size[0], max(1.0, float(cfg.get("mask_feather", 0.006)) * size[0])
        if ball.state == "lost":
            # The ball was just lost: lit by the projector it's hard to find again, so the disc stays
            # where it was a moment longer, widening as the ball may have moved on.
            last = self._last_disc
            if last is None or now - last[3] > LOST_DISC_S:
                self.last_mask = self._last_disc = None
                return none
            a, b, radius, t0 = last
            radius *= 1.0 + 1.5 * (now - t0) / LOST_DISC_S
            self.last_mask = (a, b, radius)
            return ((float(a[0]), float(a[1]), float(b[0]), float(b[1])), (radius * w, feather, 1.0, outline))
        lead, spread = self.latency + extra, float(cfg.get("mask_spread_ms", 40.0)) / 1000
        a_cam = engine.predict(now + max(0.0, lead - spread))
        b_cam = engine.predict(now + lead + spread)
        a, b = self._place([a_cam, b_cam], ball)
        cw = self.mapping.cam_size[0]
        r_cam = max(float(ball.r), 1e-4)
        # The tracker sees less of the ball when fingers or light cover part of it; the disc mustn't
        # shrink with it (less disc, more light on the ball, less ball...): it keeps the largest
        # recent size and lets it go over several seconds.
        self._radius = max(r_cam, self._radius * float(np.exp(-dt / RADIUS_HOLD_S)))
        rig, depth = self.rig, self._depth
        if rig is not None and depth is not None:
            # the ball's own size where the projector meets it, grown like the held radius
            r_proj = rig.radius_at(a_cam, depth) * self._radius / r_cam
        else:
            r_proj = self._radius * cw * self.mapping.px_scale(a_cam) / self.mapping.proj_size[0]
        radius = r_proj * float(cfg.get("mask_size", 2.0)) + float(cfg.get("mask_margin", 0.006))
        self.last_mask = (a, b, radius)
        self._last_disc = (a, b, radius, now)
        return ((float(a[0]), float(a[1]), float(b[0]), float(b[1])), (radius * w, feather, 1.0, outline))

    def _update_dim(self, ball, dt: float) -> None:
        lost = self.tracking and bool(self.cfg.get("dim_when_lost", True)) and ball.state == "lost"
        self._lost_for = self._lost_for + dt if lost else 0.0
        target = float(self.cfg.get("lost_level", 0.15)) if self._lost_for > 0.35 else 1.0
        rate = 0.25 if target < self.dim else 0.12
        self.dim += (target - self.dim) * min(1.0, dt / rate)

    # ------------------------------------------------------------------ colors
    def bands(self, tracker_cfg) -> list:
        if not (self.on and self.cfg.get("avoid_colors", True)):
            return []
        margin = float(self.cfg.get("avoid_margin", 10.0))
        return self.colors.bands(tracker_cfg, margin) if self.colors else default_bands(tracker_cfg, margin)

    def palette_filter(self, tracker_cfg):
        """A function moving palette colors out of the bands, or None."""
        bands = self.bands(tracker_cfg)
        if not bands:
            return None
        return lambda palette: [avoid(c, bands) for c in palette]

    def mark_color(self, tracker_cfg) -> tuple:
        """For the debug cross and the disc's outline: the hue opposite the ball's."""
        return colorsys.hsv_to_rgb((tracker_cfg.hue / 360 + 0.5) % 1.0, 1.0, 1.0)

    # ------------------------------------------------------------------ picture: corner pin, masks, test card
    def card(self, size: tuple[int, int]) -> np.ndarray | None:
        """The test picture shown instead of the scene: the test card, or plain white (the disc and
        masks show up dark against it, so any light falling on the ball is easy to see)."""
        if self.test is None:
            return None
        w = 1280
        h = max(64, int(round(w * size[1] / max(size[0], 1))))
        key = (self.test, w, h)
        if self._card is None or self._card[0] != key:
            img = test_card((w, h)) if self.test == "card" else np.full((h, w, 3), 255, np.uint8)
            self._card = (key, img)
        return self._card[1]

    def set_corner(self, i: int, p) -> bool:
        c = self.corners.copy()
        c[i] = np.clip(np.asarray(p, np.float64), -0.5, 1.5)
        if not convex_quad(c):
            return False
        self.cfg["corners"] = [[round(float(x), 5), round(float(y), 5)] for x, y in c]
        return True

    def reset_corners(self) -> None:
        self.cfg["corners"] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

    def add_mask(self, points) -> bool:
        pts = [[round(float(x), 5), round(float(y), 5)] for x, y in np.asarray(points, np.float64).reshape(-1, 2)]
        if len(pts) < 3:
            return False
        self.cfg["masks"] = list(self.cfg.get("masks") or []) + [pts]
        return True

    def remove_mask(self, i: int) -> None:
        masks = list(self.cfg.get("masks") or [])
        if 0 <= i < len(masks):
            del masks[i]
            self.cfg["masks"] = masks

    def guides_image(self, aspect: float) -> np.ndarray:
        """RGBA guides in the projector's frame: the picture's outline and numbered corners, the masks'
        outlines, a mask being drawn. Rebuilt only when something changes."""
        labels = (self.surface or {}).get("labels")
        view = self.view
        key = (round(aspect, 4), repr(self.corners.round(5).tolist()), repr(self.cfg.get("masks")), repr(self.draft),
               self.selected, id(labels), id(view))
        if key == self._guide_key and self._guide_img is not None:
            return self._guide_img
        w = GUIDE_WIDTH
        h = max(64, int(round(w / max(aspect, 1e-3))))
        img = np.zeros((h, w, 4), np.uint8)
        k = np.array([w, h], np.float64)
        th = max(2, w // 640)

        def px(p):
            return tuple(int(round(v)) for v in np.asarray(p) * k)
        for poly in self.cfg.get("masks") or []:
            cv2.polylines(img, [np.round(np.asarray(poly) * k).astype(np.int32)], True, (255, 140, 40, 255), th,
                          cv2.LINE_AA)
        for face, contour in self.face_outlines():
            pts = np.round(contour * k).astype(np.int32)
            cv2.polylines(img, [pts], True, (120, 170, 255, 200), th, cv2.LINE_AA)
            c = contour.mean(0)
            cv2.putText(img, f"S{face}", px(c), cv2.FONT_HERSHEY_SIMPLEX, h / 400, (120, 170, 255, 255), th, cv2.LINE_AA)
        c = self.corners
        if view is None:
            cv2.polylines(img, [np.round(c * k).astype(np.int32)], True, (255, 255, 255, 220), th, cv2.LINE_AA)
        else:       # the picture's outline is straight for the chosen eye, so bends on the wall
            t = np.linspace(0, 1, 24, endpoint=False)[:, None]
            edge = self.view_to_proj(np.concatenate([a + (b - a) * t for a, b in zip(c, np.roll(c, -1, 0))]))
            for run in np.split(edge, np.flatnonzero(~np.isfinite(edge).all(1))):
                run = run[np.isfinite(run).all(1)]
                if len(run) > 1:
                    cv2.polylines(img, [np.round(run * k).astype(np.int32)], False, (255, 255, 255, 220), th,
                                  cv2.LINE_AA)
            c = self.view_to_proj(c)
        for i, p in enumerate(c):
            if not np.isfinite(p).all():
                continue
            on = i == self.selected
            cv2.circle(img, px(p), h // 40, (255, 220, 60, 255) if on else (255, 255, 255, 255), th + (2 if on else 0),
                       cv2.LINE_AA)
            q = np.clip(np.asarray(p) + (np.array([0.5, 0.5]) - p) * 0.06, 0.02, 0.98)
            cv2.putText(img, str(i + 1), px(q), cv2.FONT_HERSHEY_SIMPLEX, h / 500, (255, 255, 255, 255), th,
                        cv2.LINE_AA)
        if self.draft:
            pts = np.round(np.asarray(self.draft) * k).astype(np.int32)
            cv2.polylines(img, [pts], False, (255, 255, 255, 255), th, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, tuple(int(v) for v in p), th * 3, (255, 140, 40, 255), -1, cv2.LINE_AA)
        self._guide_key, self._guide_img = key, img
        return img

    def face_outlines(self) -> list[tuple[int, np.ndarray]]:
        """(face number, outline in projector coordinates) for each flat face found."""
        labels = (self.surface or {}).get("labels")
        if labels is None:
            return []
        gh, gw = labels.shape
        out = []
        for face in range(1, int(labels.max()) + 1):
            m = cv2.resize((labels == face).astype(np.uint8) * 255, (gw * 4, gh * 4), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 3, True).reshape(-1, 2).astype(np.float64)
                out.append((face, (c + 0.5) / (gw * 4, gh * 4)))
        return out

    def surface_text(self) -> str:
        s = self.surface or {}
        if not s or s.get("labels") is None:
            return ""
        faces = s.get("faces") or []
        other = max(0.0, 1.0 - sum(faces))
        parts = ", ".join(f"S{i + 1} {x:.0%}" for i, x in enumerate(faces)) + (
            f", curved or other {other:.0%}" if other > 0.03 and faces else "")
        shape = ("One flat surface" if len(faces) <= 1 and other <= 0.1 else
                 f"{len(faces)} flat face{'s' if len(faces) != 1 else ''} ({parts})" if faces else "A curved surface")
        seen = f"The camera saw {s.get('seen', 0):.0%} of the projection land"
        if s.get("flat", True):
            return (f"{shape}. {seen}." if len(faces) <= 1 else
                    f"{shape}. {seen}. Seen from beside the projector they line up like one plane (within "
                    f"{s.get('planar_error_p90_px', 0):.1f} camera pixels), so the precise plane mapping is used.")
        return f"{shape}. {seen}; the mapping follows the measured surface."

    # ------------------------------------------------------------------ reporting
    def summary(self) -> str:
        if not self.calibrated:
            return self.load_error or "Not set up yet: run the automatic setup with the projector on."
        c = self.calib
        m = self.mapping
        seen, shown = c.get("markers", [0, 0])
        return (f"Set up {c.get('time', '?')} on {c.get('display') or 'the projector'} "
                f"({m.proj_size[0]}×{m.proj_size[1]}): {seen} of {shown} markers found, {m.points} points fit "
                f"to {m.rms_px:.2f} camera pixels, {c.get('latency_s', 0) * 1000:.0f} ms from projector to camera")

    def status(self, tracker_cfg=None) -> dict:
        out = {"enabled": self.on, "calibrated": self.calibrated, "summary": self.summary(),
               "camera_apart": ({"lens_setup": self.lens.get("time") if self.lens else None,
                                 "rig": self.rig_text() or None,
                                 "ball_distance_m": round(self._depth, 2) if self._depth else None}
                                if self.cfg.get("camera_apart") else None),
               "surface": self.surface_text() or None,
               "settings": {k: v for k, v in self.cfg.items()}, "test": self.test,
               "latency_ms": round(self.latency * 1000, 1)}
        if self.calibrator:
            c = self.calibrator
            out["setup"] = {"state": c.state, "step": c.message, "progress": round(c.progress, 2)}
        elif self.last_result:
            out["last_setup"] = self.last_result
        if tracker_cfg is not None:
            out["avoided_hues"] = [{"from_deg": round(b.degrees()[0]), "to_deg": round(b.degrees()[1]),
                                    "min_saturation": round(b.s_min, 2), "min_brightness": round(b.v_min, 2)}
                                   for b in self.bands(tracker_cfg)]
            if self.colors is not None:
                out["white_looks_like_ball"] = round(self.colors.white_danger(
                    tracker_cfg, float(self.cfg.get("avoid_margin", 10.0))), 3)
        if self.last_mask is not None:
            a, b, r = self.last_mask
            out["ball_mask"] = {"from": [round(float(x), 4) for x in a], "to": [round(float(x), 4) for x in b],
                                "radius": round(float(r), 4)}
        out["dim"] = round(self.dim, 2)
        out["lens"] = {"model": self.cfg.get("lens", "measured"), "corner_pct_used": round(self.lens_pct(), 2),
                       "measured": self.lens_measured()}
        if self.cfg.get("camera_apart") and self.lens:
            out["lens"]["measured_near_projector"] = self.lens_measured("lens")
        mode = self.cfg.get("pov", "projector")
        out["point_of_view"] = {"pov": mode, "problem": (self.view is None and mode != "projector" and self.view_error)
                                or None}
        et = self.eye_and_target() if mode == "custom" else None
        if et is not None:
            out["point_of_view"]["follow"] = self.cfg.get("pov_follow", "off")
            if self.followed_ball() is not None:
                out["point_of_view"]["ball_m"] = [round(float(v), 3) for v in self.followed_ball()]
            out["point_of_view"].update(eye_m=[round(float(v), 3) for v in et[0]],
                                        looking_at_m=[round(float(v), 3) for v in et[1]],
                                        camera_m=[round(float(v), 3) for v in self.rig.camera_in_room])
        return out
