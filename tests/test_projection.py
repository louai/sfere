"""Front projection (sfere/projection): the mapping, the automatic setup against a simulated
projector and camera, color avoidance, the output stage, and the ball's prediction."""
from __future__ import annotations

import colorsys
import math

import cv2
import moderngl
import numpy as np
import pytest

from sfere.ballfilter import BallFilter, BallState
from sfere.projection import Projection
from sfere.projection.calibrate import Calibrator
from sfere.projection.colors import Band, ColorModel, avoid, bands_from, push_hue
from sfere.projection.mapping import Mapping, apply_h, convex_quad, corner_pin
from sfere.projection.output import ProjectorOutput
from sfere.projection.patterns import MarkerReader, chart_colors, color_chart, marker_grid
from sfere.render.gl import GL
from sfere.tracker import Observation, TrackerConfig

QUAD = np.array([[0.26, 0.27], [0.71, 0.25], [0.72, 0.71], [0.25, 0.73]])    # the projection in the camera


class World:
    """A projector lighting a wall that a camera sees: the projector's frame lands as a quad in the
    camera image, through barrel distortion, a color crosstalk with a white-balance tint, ambient
    light, noise and a fixed delay."""

    def __init__(self, cam_size=(1280, 720), proj_size=(1280, 720), latency=0.2, k1=0.06, seed=0,
                 wheel_units: float | None = None, exposure: int = 24, corner=None):
        self.corner = corner        # a camera -> projector function for a surface that isn't flat
        self.cam_size, self.proj_size, self.latency = cam_size, proj_size, latency
        # a DLP color wheel: red, green and blue thirds of a turn lasting wheel_units (100 µs), seen
        # by a rolling shutter that starts each row a little later (a turn spans 90 rows)
        self.wheel_units, self.exposure, self.gain = wheel_units, exposure, 100
        self.H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), QUAD.astype(np.float32))
        cw, ch = cam_size
        u, v = np.meshgrid((np.arange(cw) + 0.5) / cw, (np.arange(ch) + 0.5) / ch)
        self.cam_to_proj_true = self._make_truth(k1)
        p = self.cam_to_proj_true(np.c_[u.ravel(), v.ravel()])
        pw, ph = proj_size
        self.map_x = (p[:, 0] * pw - 0.5).reshape(ch, cw).astype(np.float32)
        self.map_y = (p[:, 1] * ph - 0.5).reshape(ch, cw).astype(np.float32)
        self.inside = ((p[:, 0] >= 0) & (p[:, 0] <= 1) & (p[:, 1] >= 0) & (p[:, 1] <= 1)).reshape(ch, cw)
        # camera = gamma(crosstalk @ linear projector light + ambient); a bluish tint like a locked white balance
        self.M = np.array([[0.70, 0.25, 0.05], [0.15, 0.62, 0.23], [0.02, 0.30, 0.95]])   # rows: cam R, G, B
        self.rng = np.random.default_rng(seed)

    def _make_truth(self, k1):
        if getattr(self, "corner", None) is not None:
            return self.corner
        Hinv = np.linalg.inv(self.H)

        def f(cam):
            c = np.asarray(cam, np.float64).reshape(-1, 2)
            # the lens: what the camera shows at c sits further out in the ideal (pinhole) image
            d = (c - 0.5) * (1.0, 9 / 16)
            r2 = (d ** 2).sum(1, keepdims=True)
            ideal = 0.5 + (c - 0.5) * (1 + k1 * r2)
            return apply_h(Hinv, ideal)
        return f

    def render(self, pattern) -> np.ndarray:
        kind, what = pattern
        pw, ph = self.proj_size
        if kind == "solid":
            img = np.ones((ph, pw, 3), np.float32) * np.asarray(what, np.float32)
        else:
            img = what.astype(np.float32) / 255
            img = np.repeat(img[..., None], 3, 2) if img.ndim == 2 else img
            if img.shape[:2] != (ph, pw):
                img = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_NEAREST)
        lin = np.power(img, 2.2)
        cam = cv2.remap(lin, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.wheel_units:
            cam = cam * self._row_gains()[:, None, :]
        cam = cam @ self.M.T * 0.8 + 0.01
        cam = np.power(np.clip(cam, 0, 1), 1 / 2.2) * 255 + self.rng.normal(0, 2.0, cam.shape)
        cam = cv2.GaussianBlur(cam, (0, 0), 0.7)
        return np.clip(cam[..., ::-1], 0, 255).astype(np.uint8)      # BGR


World._row_gains_cache = {}


def _row_gains(self) -> np.ndarray:
    """(rows, 3) share of each primary a row catches, relative to a whole number of turns."""
    key = (self.exposure, self.wheel_units)
    if key not in self._row_gains_cache:
        T, E, ch = float(self.wheel_units), float(self.exposure), self.cam_size[1]
        t = np.linspace(0, E, 200, endpoint=False)
        out = np.zeros((ch, 3))
        for r in range(ch):
            seg = (((r * T / 90 + t) % T) / (T / 3)).astype(int)        # which third is lit
            out[r] = [np.mean(seg == c) * 3 for c in (0, 1, 2)]
        self._row_gains_cache[key] = out.astype(np.float32)
    return self._row_gains_cache[key]


World._row_gains = _row_gains


def run_setup(world: World, calib: Calibrator, limit_s: float = 60.0):
    """Drive the setup like the app does: 60 Hz output, 30 fps camera, the world's delay."""
    clock = {"t": 0.0}
    calib.clock = lambda: clock["t"]
    shown: list[tuple[float, tuple]] = []
    cam_t = 0.0
    while calib.state == "running" and clock["t"] < limit_s:
        calib.tick(clock["t"])
        shown.append((clock["t"], calib.pattern))
        calib.shown(clock["t"])
        while cam_t <= clock["t"]:
            on = [p for t, p in shown if t <= cam_t - world.latency]
            pattern = on[-1] if on else ("solid", (0.0, 0.0, 0.0))
            calib.feed(world.render(pattern), cam_t)
            cam_t += 1 / 30
        clock["t"] += 1 / 60
        if len(shown) > 600:
            del shown[:300]
    return clock["t"]


@pytest.fixture(scope="module")
def setup_result():
    world = World()
    calib = Calibrator(world.proj_size)
    took = run_setup(world, calib)
    return world, calib, took


def test_setup_finds_the_mapping_and_the_delay(setup_result):
    world, calib, took = setup_result
    assert calib.state == "done", calib.message
    print(f"\nsetup took {took:.1f} s (simulated): {calib.message}")
    assert took < 40
    assert calib.result["surface"]["flat"] and calib.result["surface"]["seen"] > 0.9
    assert Mapping.from_json(calib.result["mapping"]).dense is None
    assert abs(calib.latency - world.latency) < 0.04
    m = Mapping.from_json(calib.result["mapping"])
    assert m.points >= 300 and calib.markers_seen >= 0.9 * calib.markers_shown
    # check against the truth inside the projection, away from its very edge
    rng = np.random.default_rng(3)
    proj = rng.uniform(0.03, 0.97, (400, 2))
    cam = m.proj_to_cam(proj)
    back = world.cam_to_proj_true(cam)
    err_px = np.linalg.norm((back - proj) * world.proj_size, axis=1)
    fwd = m.cam_to_proj(cam)
    fwd_px = np.linalg.norm((fwd - back) * world.proj_size, axis=1)
    print(f"proj->cam->truth error: median {np.median(err_px):.2f} px, max {err_px.max():.2f} px; "
          f"cam->proj error: median {np.median(fwd_px):.2f} px, max {fwd_px.max():.2f} px")
    assert np.median(err_px) < 1.5 and err_px.max() < 6
    assert np.median(fwd_px) < 1.5 and fwd_px.max() < 6


def test_setup_measures_colors(setup_result):
    world, calib, _ = setup_result
    colors = ColorModel.from_json(calib.result["colors"])
    rgb, hsv = chart_colors()
    assert colors.samples.shape[0] == len(rgb) and (colors.samples[..., 2] > 0).mean() > 0.95
    # what this world's camera makes of each saturated chart color: a ball of that camera hue makes
    # exactly the output hues around it dangerous
    full = np.flatnonzero((hsv[:, 1] == 1.0) & (hsv[:, 2] == 1.0))
    i = full[11]                                     # output hue 110°
    cam_hue = float(np.median(colors.samples[i, :, 0])) * 2
    cfg = TrackerConfig(hue=cam_hue, hue_tolerance=8, min_saturation=0.3, min_value=0.2)
    bands = colors.bands(cfg, 4.0)
    assert bands, "the ball's own camera hue was not found among the projected colors"
    out_hue = hsv[i, 0]
    assert any(abs((out_hue - b.center + 0.5) % 1 - 0.5) < b.half for b in bands)
    # and colors far from it are left alone
    far = (out_hue + 0.5) % 1
    assert not any(abs((far - b.center + 0.5) % 1 - 0.5) < b.half for b in bands)


def test_setup_steadies_a_dlp_projector():
    """At 2.4 ms a 4.2 ms color wheel stripes projected white; the setup moves the exposure to a
    whole turn (lowering the gain), and the camera then sees steady colors."""
    from sfere.projection.calibrate import STRIPES_STEADY, stripe_amplitude, wheel_exposures
    world = World(wheel_units=41.67, exposure=24)
    world.M = np.array([[0.85, 0.1, 0.05], [0.08, 0.8, 0.12], [0.02, 0.1, 0.9]])   # cleaner primaries, like the real stripes
    area = world.inside
    assert stripe_amplitude(world.render(("solid", (1.0, 1.0, 1.0))), area) > 2 * STRIPES_STEADY
    world.exposure = 42
    assert stripe_amplitude(world.render(("solid", (1.0, 1.0, 1.0))), area) < STRIPES_STEADY
    world.exposure = 24
    assert wheel_exposures(24)[:3] == [28, 33, 42]

    def set_exposure(e, g):
        world.exposure, world.gain = e, g
    asked = []
    calib = Calibrator(world.proj_size, camera=(lambda: (world.exposure, world.gain), set_exposure),
                       recalibrate_ball=lambda: asked.append(1) or True)
    run_setup(world, calib)
    assert calib.state == "done", calib.message
    assert calib.exposure_change == (24, 42) and world.exposure == 42 and world.gain == 57
    assert calib.stripes < STRIPES_STEADY and asked and "4.2 ms" in calib.message
    m = Mapping.from_json(calib.result["mapping"])
    assert m.points >= 300 and m.rms_px < 1.0


def test_markers_survive_a_partial_occluder():
    img, corners = marker_grid((1280, 720), 8, 5)
    world = World(k1=0.0)
    cam = world.render(("image", img))
    cv2.circle(cam, (640, 360), 90, (0, 0, 0), -1)      # someone standing in front of the wall
    found = MarkerReader().read(cam)
    assert 25 <= len(found) < len(corners)
    assert set(found) <= set(corners)


def test_mapping_rejects_outliers_and_round_trips():
    rng = np.random.default_rng(0)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), QUAD.astype(np.float32))
    proj = rng.uniform(0, 1, (200, 2))
    cam = apply_h(H, proj) + rng.normal(0, 0.3 / 1280, (200, 2))
    cam[:15] = rng.uniform(0, 1, (15, 2))                  # wrong matches
    m = Mapping.fit(cam, proj, (1280, 720), (1920, 1080))
    assert m.points >= 180 and m.rms_px < 0.6
    p = np.array([[0.5, 0.5], [0.1, 0.9]])
    assert np.abs(m.cam_to_proj(m.proj_to_cam(p)) - p).max() < 0.002
    with pytest.raises(ValueError):
        Mapping.fit(cam[:5], proj[:5], (1280, 720), (1920, 1080))


def test_corner_pin_and_quads():
    c = np.array([[0.1, 0.05], [0.9, 0.1], [0.95, 0.9], [0.05, 0.95]])
    H = corner_pin(c)
    assert np.allclose(apply_h(H, [[0, 0], [1, 0], [1, 1], [0, 1]]), c, atol=1e-6)
    assert convex_quad(c) and not convex_quad(c[[0, 2, 1, 3]])


def test_bands_and_palette_avoidance():
    _, hsv = chart_colors()
    dangerous = np.zeros(len(hsv), bool)
    near = (np.abs((hsv[:, 0] * 360 - 150 + 180) % 360 - 180) <= 10) & (hsv[:, 1] >= 0.6)
    dangerous[near] = True
    bands = bands_from(hsv, dangerous)
    assert len(bands) == 1
    lo, hi = bands[0].degrees()
    assert lo < 140 and hi > 160 and hi - lo < 45
    # a palette color in the band moves to its edge; others stay
    green = colorsys.hsv_to_rgb(150 / 360, 1, 1)
    moved = colorsys.rgb_to_hsv(*avoid(green, bands))[0] * 360
    assert not lo < moved < hi
    pink = colorsys.hsv_to_rgb(330 / 360, 1, 1)
    assert np.allclose(avoid(pink, bands), pink)
    # dark or grey colors are left alone
    assert push_hue(150 / 360, 0.05, 1.0, bands) == pytest.approx(150 / 360)
    # wrapping around red
    red = np.zeros(len(hsv), bool)
    red[(np.abs((hsv[:, 0] * 360 + 180) % 360 - 180) <= 10) & (hsv[:, 1] == 1)] = True
    b = bands_from(hsv, red)
    assert len(b) == 1 and (b[0].center < 0.02 or b[0].center > 0.98)


@pytest.fixture(scope="module")
def gl():
    ctx = moderngl.create_standalone_context(require=330, backend="egl")
    yield GL(ctx)
    ctx.release()


def _read(gl, target):
    a = np.frombuffer(target.tex.read(), np.uint8).reshape(target.size[1], target.size[0], 4)
    return a[::-1, :, :3]      # rows top first


def test_output_guard_mask_and_corner_pin(gl):
    size = (320, 180)
    out = ProjectorOutput(gl)
    target = gl.target(size, dtype="f1")
    # a canvas of saturated hues left to right (rows bottom first, as GL renders)
    hues = np.linspace(0, 1, size[0], endpoint=False)
    row = np.array([colorsys.hsv_to_rgb(h, 1, 1) for h in hues])
    canvas_img = np.repeat(row[None], size[1], 0)
    canvas = gl.ctx.texture(size, 3, (canvas_img * 255).astype(np.uint8).tobytes())
    band = Band(150 / 360, 12 / 360, 0.3, 0.3)
    target.use()
    gl.ctx.viewport = (0, 0, *size)
    out.draw(size, canvas, guard=[band.as_uniform()])
    img = _read(gl, target).astype(np.float32) / 255
    h = np.array([colorsys.rgb_to_hsv(*px)[0] for px in img[90]]) * 360
    assert not np.any(np.abs((h - 150 + 180) % 360 - 180) < 11.0), "a guarded hue got through"
    # outside the band the picture is untouched
    assert np.abs(img[90, 10] - row[10]).max() < 0.02
    # the ball's disc: dark around (0.5, 0.5), radius 20 px
    target.use()
    out.draw(size, canvas, seg=(0.5, 0.5, 0.5, 0.5), shape=(20, 2, 1, 0))
    img = _read(gl, target).astype(np.float32)
    assert img[90, 160].max() < 3 and img[90, 160 - 30].max() > 100 and img[90, 160 + 26].max() > 100
    # corner pin: the picture shrinks into the quad, black outside
    c = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])
    target.use()
    out.draw(size, canvas, warp_inv=np.linalg.inv(corner_pin(c)))
    img = _read(gl, target).astype(np.float32)
    assert img[10, 10].max() < 3 and img[90, 160].max() > 100
    # the leftmost column of the quad shows the canvas's leftmost color (red)
    px = img[90, int(0.25 * size[0]) + 2] / 255
    assert px[0] > 0.8 and px[1] < 0.3
    # a grey setup pattern comes out grey, not red
    target.use()
    out.draw(size, None, source=2, card=np.full((90, 160), 200, np.uint8), card_nearest=True)
    img = _read(gl, target).astype(np.float32)
    assert np.abs(img[90, 160] - 200).max() <= 1
    # a user mask blacks out its polygon
    target.use()
    out.draw(size, canvas, masks=[[[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]], mask_aspect=16 / 9)
    img = _read(gl, target).astype(np.float32)
    assert img[90, 40].max() < 3 and img[90, 280].max() > 100
    out.release()
    target.release()
    canvas.release()


def test_projection_places_the_ball(tmp_path, monkeypatch):
    from sfere import settings as settings_mod
    monkeypatch.setattr(settings_mod, "PATH", tmp_path / "settings.toml")
    s = settings_mod.load()
    s["projection"]["enabled"] = True
    p = Projection(s)
    assert not p.calibrated and not p.tracking
    # a mapping where camera and projector agree inside QUAD
    rng = np.random.default_rng(1)
    proj = rng.uniform(0, 1, (300, 2))
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), QUAD.astype(np.float32))
    cam = apply_h(H, proj)
    p.mapping = Mapping.fit(cam, proj, (1280, 720), (1920, 1080))
    p.calib = {"mapping": p.mapping.to_json(), "latency_s": 0.2}
    assert p.tracking and abs(p.latency - 0.2) < 1e-9
    # the ball at the camera point that sees the projector's center lands in the canvas center
    c = apply_h(H, [[0.5, 0.5]])[0]
    b = BallState(x=c[0], y=c[1], x_now=c[0], y_now=c[1], r=0.008, visible=1.0, state="tracking")
    sb = p.ball_to_canvas(b, 16 / 9)
    assert abs(sb.u - 0.5) < 1e-3 and abs(sb.v - 0.5) < 1e-3
    # through a corner pin that puts the picture in the right half, the same ball sits at the
    # picture's left edge (projector x 0.5 = picture x 0)
    p.set_corner(0, (0.5, 0.0))
    p.set_corner(3, (0.5, 1.0))
    sb = p.ball_to_canvas(b, 16 / 9)
    assert abs(sb.u - 0.0) < 1e-3 and abs(sb.v - 0.5) < 1e-3
    # a twisted quad is refused
    assert not p.set_corner(0, (1.2, 1.2))
    # its radius: 0.008 camera widths -> projector px -> canvas height units
    p.reset_corners()
    sb = p.ball_to_canvas(b, 16 / 9)
    scale = p.mapping.px_scale(c)
    assert sb.r_raw == pytest.approx(0.008 * 1280 * scale / 1080, rel=0.05)
    # the setup is started with the camera's controls (as the app does)
    c = p.start((1920, 1080), "DP-1", {"exposure": 24}, camera=(lambda: (24, 100), lambda e, g: None),
                recalibrate_ball=lambda: True, refresh=60.0)
    assert c.camera is not None and c.refresh == 60.0 and p.calibrating
    p.cfg["steady_exposure"] = False
    assert p.start((1920, 1080), "DP-1", {}, camera=(lambda: (24, 100), lambda e, g: None)).camera is None
    p.cancel()
    p.tick(0.0)
    assert not p.calibrating and p.last_result == "Cancelled"
    # saving and loading the measurements
    p.save()
    q = Projection(s)
    assert q.calibrated and q.mapping.points == p.mapping.points


def test_prediction_follows_a_swing():
    """A pendulum like the one hanging in front of the wall: period 2.5 s, 45 px amplitude at 1280,
    tracked at 30 fps with 0.6 px of noise. Looking 0.2 s ahead, the prediction must stay within
    a ball radius (9 px)."""
    rng = np.random.default_rng(2)
    f = BallFilter()
    w = 2 * math.pi / 2.52
    errs = []
    for k in range(300):
        t = k / 30
        x = 0.45 + (45 / 1280) * math.sin(w * t)
        f.update(Observation(x=x + rng.normal(0, 0.6 / 1280), y=0.46, r=0.007, conf=1.0, t=t), t)
        if k > 30:
            px, py, _, _ = f.predict(t + 0.2)
            truth = 0.45 + (45 / 1280) * math.sin(w * (t + 0.2))
            errs.append(abs(px - truth) * 1280)
            st = f.state_at(t + 0.01, lead=0.2)
            plain = f.state_at(t + 0.01)
            assert abs(st.x - px) < 0.01 and st.x_now == plain.x and plain.x_now == plain.x
    print(f"\nswing prediction 0.2 s ahead: median {np.median(errs):.2f} px, p95 {np.percentile(errs, 95):.2f} px, "
          f"max {np.max(errs):.2f} px")
    assert np.median(errs) < 4.0 and np.percentile(errs, 95) < 8.0
    # a lost ball isn't predicted anywhere new
    for k in range(20):
        f.update(None, 10 + k / 30)
    assert f.state == "lost"
    x0, y0, _, _ = f.predict(12)
    x1, y1, _, _ = f.predict(12.4)
    assert (x0, y0) == (x1, y1)


X_ERROR_SCRIPT = """
import ctypes, sys
sys.path.insert(0, {root!r})
if {install}:
    from sfere.compat import survive_x_errors, x_errors
    assert survive_x_errors()
x = ctypes.CDLL("libX11.so.6"); xr = ctypes.CDLL("libXrandr.so.2")
x.XOpenDisplay.restype = ctypes.c_void_p; x.XOpenDisplay.argtypes = [ctypes.c_char_p]
x.XDefaultRootWindow.restype = ctypes.c_ulong; x.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
x.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
xr.XRRGetScreenResources.restype = ctypes.c_void_p
xr.XRRGetScreenResources.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
xr.XRRGetCrtcInfo.restype = ctypes.c_void_p
xr.XRRGetCrtcInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
d = x.XOpenDisplay(None)
res = xr.XRRGetScreenResources(d, x.XDefaultRootWindow(d))
xr.XRRGetCrtcInfo(d, res, 0x7ffff)       # a CRTC that isn't there, as after unplugging a display
x.XSync(d, 0)
print("survived", x_errors if {install} else "")
"""


@pytest.mark.skipif(not __import__("os").environ.get("DISPLAY"), reason="needs an X display (XWayland)")
def test_x_errors_dont_end_the_show():
    import subprocess
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1])
    bare = subprocess.run([sys.executable, "-c", X_ERROR_SCRIPT.format(root=root, install=False)],
                          capture_output=True, text=True, timeout=30)
    assert bare.returncode != 0 and "BadRRCrtc" in bare.stderr          # what killed sfere
    guarded = subprocess.run([sys.executable, "-c", X_ERROR_SCRIPT.format(root=root, install=True)],
                             capture_output=True, text=True, timeout=30)
    assert guarded.returncode == 0 and "survived" in guarded.stdout and "X error" in guarded.stdout



def corner_truth():
    """A projector aimed into a 90-degree corner: the left half of its frame lands on one wall, the
    right half on the other, each wall a plane seen at a different angle; the crease is shared."""
    left_q = np.float32([[0.30, 0.22], [0.52, 0.30], [0.52, 0.78], [0.30, 0.70]])     # proj x 0..0.5
    right_q = np.float32([[0.52, 0.30], [0.74, 0.20], [0.74, 0.74], [0.52, 0.78]])    # proj x 0.5..1
    half = np.float32([[0, 0], [0.5, 0], [0.5, 1], [0, 1]])
    HL = cv2.getPerspectiveTransform(half, left_q)
    HR = cv2.getPerspectiveTransform(half + np.float32([0.5, 0]), right_q)

    def proj_to_cam(p):
        p = np.asarray(p, np.float64).reshape(-1, 2)
        return np.where((p[:, 0] < 0.5)[:, None], apply_h(HL, p), apply_h(HR, p))

    def cam_to_proj(c):
        c = np.asarray(c, np.float64).reshape(-1, 2)
        a, b = apply_h(np.linalg.inv(HL), c), apply_h(np.linalg.inv(HR), c)
        return np.where((a[:, 0] < 0.5)[:, None], a, b)
    return cam_to_proj, proj_to_cam


def test_setup_maps_a_corner():
    """Two walls meeting at 90 degrees: one plane can't explain them, so the setup finds both
    faces and follows the measured surface; points land within a couple of pixels on either wall."""
    cam_to_proj, proj_to_cam = corner_truth()
    world = World(k1=0.0, corner=cam_to_proj)
    calib = Calibrator(world.proj_size)
    took = run_setup(world, calib)
    assert calib.state == "done", calib.message
    surf = calib.result["surface"]
    print(f"\ncorner: {calib.message}; faces {surf['faces']}, plane error p90 {surf['planar_error_p90_px']} px, "
          f"took {took:.1f} s")
    assert not surf["flat"] and len(surf["faces"]) >= 2 and min(surf["faces"][:2]) > 0.3
    m = Mapping.from_json(calib.result["mapping"])
    assert m.dense is not None
    rng = np.random.default_rng(5)
    proj = rng.uniform(0.04, 0.96, (500, 2))
    proj = proj[np.abs(proj[:, 0] - 0.5) > 0.02]                 # off the crease itself
    cam_true = proj_to_cam(proj)
    err_c = np.linalg.norm((m.proj_to_cam(proj) - cam_true) * world.cam_size, axis=1)
    err_p = np.linalg.norm((m.cam_to_proj(cam_true) - proj) * world.proj_size, axis=1)
    plane = np.linalg.norm((m.inverse(proj) - cam_true) * world.cam_size, axis=1)
    print(f"proj->cam median {np.median(err_c):.2f} p95 {np.percentile(err_c, 95):.2f} cam px; cam->proj median "
          f"{np.median(err_p):.2f} p95 {np.percentile(err_p, 95):.2f} proj px; one plane would be off by "
          f"p95 {np.percentile(plane, 95):.1f} cam px")
    assert np.median(err_c) < 1.0 and np.percentile(err_c, 95) < 2.5
    assert np.median(err_p) < 4.0 and np.percentile(err_p, 95) < 10.0
    assert np.percentile(plane, 95) > 4 * np.percentile(err_c, 95)
