"""The camera apart from the projector (sfere/projection/rig.py): a projector lighting a room's
corner in 3D, a camera near its lens and the same camera a meter away; the rig they give places a
ball floating in front of the wall where the projector's light meets it."""
from __future__ import annotations

import numpy as np
import pytest

from sfere.projection import Projection
from sfere.projection.rig import RigError, intrinsics, pairs_json, solve
from sfere.ballfilter import BallState

from test_projection import World, gl, run_setup  # noqa: F401 (gl: a fixture)

D = 2.5          # the corner's crease is this far in front of the projector


def look(at, frm, up=(0.0, 1.0, 0.0)):
    """World -> camera rotation for a camera at `frm` looking at `at` (y down)."""
    z = np.asarray(at, float) - np.asarray(frm, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


class Cam:
    def __init__(self, C, R, size, hfov, barrel=0.0):
        self.C, self.R, self.size = np.asarray(C, float), R, size
        self.K = intrinsics(size, hfov)
        # a lens bowing lines outward: seen = c + u (1 - barrel |u|^2 / R^2), R the half diagonal
        # (a polynomial, not the division model sfere fits)
        self.barrel = barrel

    def _bend(self, px):
        if not self.barrel:
            return px
        c = np.array(self.size, float) / 2
        u = px - c
        return c + u * (1 - self.barrel * (u ** 2).sum(1, keepdims=True) / (c ** 2).sum())

    def _unbend(self, px):
        if not self.barrel:
            return px
        c = np.array(self.size, float) / 2
        d, u = px - c, px - c
        for _ in range(30):
            u = d / (1 - self.barrel * (u ** 2).sum(1, keepdims=True) / (c ** 2).sum())
        return c + u

    def project(self, X):
        Xc = (np.asarray(X, float) - self.C) @ self.R.T
        px = Xc[:, :2] / Xc[:, 2:3] * (self.K[0, 0], self.K[1, 1]) + (self.K[0, 2], self.K[1, 2])
        return self._bend(px) / self.size, Xc[:, 2]

    def rays(self, pts):
        px = self._unbend(np.asarray(pts, float).reshape(-1, 2) * self.size)
        d = np.c_[(px[:, 0] - self.K[0, 2]) / self.K[0, 0], (px[:, 1] - self.K[1, 2]) / self.K[1, 1], np.ones(len(px))]
        return d @ self.R


def hit(C, d, flat=False):
    """Rays from C along d onto two walls meeting at 90° (x - z = -D for x <= 0, x + z = D for
    x >= 0), or one flat wall z = D."""
    if flat:
        t = (D - C[2]) / np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], np.nan)
        return np.where((t > 0)[:, None], C + t[:, None] * d, np.nan)
    out = np.full((len(d), 3), np.nan)
    best = np.full(len(d), np.inf)
    for s in (-1, 1):
        den = s * d[:, 0] + d[:, 2]
        with np.errstate(all="ignore"):
            t = (D - (s * C[0] + C[2])) / den
        X = C + t[:, None] * d
        ok = (t > 0) & (s * X[:, 0] >= -1e-9) & (t < best)
        out[ok], best[ok] = X[ok], t[ok]
    return out


def make_rig(cam_at=(-0.6, 0.6, 0.0), lens_at=(0.0, 0.04, 0.02), proj_size=(1280, 720), cam_size=(1280, 720),
             barrel=0.0):
    P = Cam((0, 0, 0), np.eye(3), proj_size, 45.0)
    A = Cam(lens_at, look((0.05, 0.0, D), lens_at), cam_size, 70.0, barrel)
    B = Cam(cam_at, look((0.0, 0.0, D * 0.8), cam_at), cam_size, 70.0, barrel)
    return P, A, B


def cell_pairs(P, C, flat=False, noise=0.3, seed=0, cell=8):
    """What a setup keeps: every projector cell's center, where camera C saw it."""
    w, h = P.size
    cc, rr = np.meshgrid(np.arange((w - 1) // cell + 1), np.arange((h - 1) // cell + 1))
    cells = np.c_[cc.ravel(), rr.ravel()]
    proj = np.c_[np.minimum((cells[:, 0] + 0.5) * cell, w) / w, np.minimum((cells[:, 1] + 0.5) * cell, h) / h]
    c, z = C.project(hit(P.C, P.rays(proj), flat))
    ok = np.isfinite(c).all(1) & (z > 0) & (c >= 0).all(1) & (c <= 1).all(1)
    c = c + np.random.default_rng(seed).normal(0, noise / C.size[0], c.shape)
    return pairs_json(c[ok], proj[ok], cells[ok])


def ball_error(rig, P, B, n=200, seed=4, size_noise=0.0):
    """Projector pixels between where the rig puts balls 0.8-2 m from the projector and where they are."""
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        pp = rng.uniform(0.15, 0.85, 2)
        X = P.rays(pp)[0]
        X = X / np.linalg.norm(X) * rng.uniform(0.8, 2.0)
        c, _ = B.project(X[None])
        r = B.K[0, 0] * rig.ball_r / np.linalg.norm(X - B.C) / B.size[0] * (1 + rng.normal(0, size_noise))
        p, _, _ = rig.ball(c[0], r)
        errs.append(np.linalg.norm((p - pp) * P.size))
    return np.array(errs)


@pytest.mark.parametrize("hfov", [70.0, 0.0])
def test_rig_places_a_ball_in_front_of_the_wall(hfov):
    P, A, B = make_rig()
    rig = solve(cell_pairs(P, A, seed=1), cell_pairs(P, B, seed=2), B.size, P.size, hfov,
                float(np.linalg.norm(B.C)), 0.08)
    r = rig.report
    print(f"\n{r}")
    assert abs(r["camera_hfov_deg"] - 70.0) < 1.5
    assert np.allclose(r["camera_from_projector_m"], [-0.6, 0.6, 0.0], atol=0.03)
    assert abs(r["corner_angle_deg"] - 90) < 3
    err = ball_error(rig, P, B)
    print(f"ball: median {np.median(err):.1f} p95 {np.percentile(err, 95):.1f} projector px")
    # the field of view measured rather than known: two views pin it to a few tenths of a degree
    limit = 4 if hfov else 8
    assert np.median(err) < limit and np.percentile(err, 95) < 2 * limit


def test_rig_scales_and_survives_a_trip_through_json():
    P, A, B = make_rig(cam_at=(0.9, 0.3, 0.2))
    a, b = cell_pairs(P, A, seed=1), cell_pairs(P, B, seed=2)
    unit = solve(a, b, B.size, P.size, 70.0, 1.0, 0.08)
    true = float(np.linalg.norm(B.C))
    rig = unit.scaled(true, 0.08)
    assert np.allclose(rig.report["camera_from_projector_m"], [0.9, 0.3, 0.2], atol=0.03)
    assert np.median(ball_error(rig, P, B)) < 4
    again = type(rig).from_json(rig.to_json())
    assert np.median(ball_error(again, P, B)) < 4
    # a 10 % error in the measured distance misplaces the ball; measuring the ball at the wall
    # (its diameter as the rig sees it) puts it back
    off = unit.scaled(true * 1.1, 0.08)
    assert np.median(ball_error(off, P, B)) > 20
    c, _ = B.project(hit(P.C, P.rays([[0.6, 0.5]]))[:1])
    X = hit(P.C, P.rays([[0.6, 0.5]]))[0]
    r_seen = B.K[0, 0] * 0.04 / (np.linalg.norm(X - B.C) - 0.04) / B.size[0]
    d = float(off.wall_distance(c)[0])
    diameter = 2 * r_seen * B.size[0] * (d - 0.04 * 1.1) / off.K[0, 0]
    fixed = unit.scaled(true * 1.1, diameter)
    errs = []
    rng = np.random.default_rng(8)
    for _ in range(100):
        pp = rng.uniform(0.15, 0.85, 2)
        X = P.rays(pp)[0]
        X = X / np.linalg.norm(X) * rng.uniform(0.8, 2.0)
        cc, _ = B.project(X[None])
        p, _, _ = fixed.ball(cc[0], B.K[0, 0] * 0.04 / np.linalg.norm(X - B.C) / B.size[0])
        errs.append(np.linalg.norm((p - pp) * P.size))
    assert np.median(errs) < 6


def test_rig_refuses_what_it_cant_work_out():
    P, A, B = make_rig()
    with pytest.raises(RigError, match="flat"):
        solve(cell_pairs(P, A, True, seed=1), cell_pairs(P, B, True, seed=2), B.size, P.size, 70.0, 0.85, 0.08)
    with pytest.raises(RigError, match="flat wall"):        # the camera didn't move
        solve(cell_pairs(P, A, seed=1), cell_pairs(P, A, seed=2), B.size, P.size, 70.0, 0.85, 0.08)
    far = make_rig(cam_at=(3.0, 0.0, -5.0))[2]
    far.R = look((10.0, 0.0, -5.0), far.C)      # looking away
    with pytest.raises(RigError, match="share only"):
        solve(cell_pairs(P, A, seed=1), cell_pairs(P, far, seed=2), B.size, P.size, 70.0, 0.85, 0.08)


def world_for(P, C):
    """A simulated camera C seeing the projector P light the corner."""
    def cam_to_proj(c):
        X = hit(C.C, C.rays(c))
        p, z = P.project(np.nan_to_num(X, nan=1e6))
        bad = ~np.isfinite(X).all(1) | (z <= 0)
        p[bad] = -1.0
        return p
    return World(k1=0.0, corner=cam_to_proj, proj_size=P.size, cam_size=C.size)


def test_two_setups_with_the_camera_moved(tmp_path, monkeypatch):
    """The whole thing: the setup near the lens, the camera moved, the usual setup; Projection then
    places the ball through the rig."""
    from sfere import settings as settings_mod
    monkeypatch.setattr(settings_mod, "PATH", tmp_path / "settings.toml")
    P, A, B = make_rig()
    s = settings_mod.load()
    s["projection"].update(camera_apart=True, camera_distance_m=float(np.linalg.norm(B.C)), ball_diameter_mm=80.0)
    proj = Projection(s)
    proj.start(P.size, "sim", {}, mode="lens")
    run_setup(world_for(P, A), proj.calibrator)
    proj.tick(0.0)
    assert proj.lens is not None and proj.lens["seen"] > 0.8, proj.last_result
    assert (tmp_path / "projection-lens.json").exists() and not proj.calibrated
    proj.start(P.size, "sim", {})
    run_setup(world_for(P, B), proj.calibrator)
    proj.tick(0.0)
    assert proj.calibrated, proj.last_result
    rig = proj.rig
    print(f"\n{proj.last_result}\n{proj.rig_error}")
    assert rig is not None
    assert np.allclose(rig.report["camera_from_projector_m"], [-0.6, 0.6, 0.0], atol=0.06)
    err = ball_error(rig, P, B)
    print(f"ball: median {np.median(err):.1f} p95 {np.percentile(err, 95):.1f} projector px "
          f"({P.size[0]} wide)")
    assert np.median(err) < 8
    # through Projection, as the show does: ball_to_canvas and the disc
    X = P.rays([[0.4, 0.45]])[0]
    X = X / np.linalg.norm(X) * 1.4
    c, _ = B.project(X[None])
    r = B.K[0, 0] * 0.04 / np.linalg.norm(X - B.C) / B.size[0]
    ball = BallState(x=c[0, 0], y=c[0, 1], x_now=c[0, 0], y_now=c[0, 1], r=r, visible=1.0, state="tracking")
    sb = proj.ball_to_canvas(ball, P.size[0] / P.size[1])
    assert abs(sb.u - 0.4) * P.size[0] < 12 and abs((1 - sb.v) - 0.45) * P.size[1] < 12
    assert abs(proj._depth - np.linalg.norm(X - B.C)) < 0.1

    class Eng:
        def predict(self, t):
            return c[0]
    seg, shape = proj.ball_mask(Eng(), ball, 0.0, 1 / 60, P.size)
    assert abs(seg[0] - 0.4) * P.size[0] < 12
    true_r = 0.04 / 1.4 * P.K[0, 0]          # the ball's radius in projector pixels
    assert shape[0] == pytest.approx(true_r * s["projection"]["mask_size"] + 0.006 * P.size[0], rel=0.15)
    # the camera left beside the projector: the wall mapping alone would miss by far more
    wall = proj.mapping.cam_to_proj(c)[0]
    assert np.linalg.norm((wall - (0.4, 0.45)) * P.size) > 60
    # measuring the ball against the wall gives back its diameter
    Xw = hit(P.C, P.rays([[0.6, 0.5]]))[0]
    Xb = Xw + (B.C - Xw) / np.linalg.norm(B.C - Xw) * 0.04
    cw, _ = B.project(Xb[None])
    rw = B.K[0, 0] * 0.04 / np.linalg.norm(Xb - B.C) / B.size[0]
    held = BallState(x=cw[0, 0], y=cw[0, 1], x_now=cw[0, 0], y_now=cw[0, 1], r=rw, visible=1.0, state="tracking")
    msg = proj.measure_ball_at_wall(held)
    print(msg)
    assert s["projection"]["ball_diameter_mm"] == pytest.approx(80.0, rel=0.1)
    # the picture made for the camera's eye: a straight line in it is straight to the camera
    proj.cfg["pov"] = "camera"
    assert proj.view is not None and not proj.view_error
    pts = proj.view_to_proj(np.c_[np.linspace(0.15, 0.85, 25), np.full(25, 0.45)])
    pts = pts[np.isfinite(pts).all(1)]
    seen, _ = B.project(hit(P.C, P.rays(pts)))
    assert len(pts) > 15 and _straightness(seen * B.size) < 0.004
    # and for a spot in the room: the default eye is the camera's place
    proj.cfg["pov"] = "custom"
    eye, target = proj.eye_and_target()
    assert np.allclose(eye, rig.camera_in_room) and proj.view is not None
    proj.cfg["pov_eye"] = [1.0, 0.2, -1.5]
    assert proj.view is not None and proj.status()["point_of_view"]["eye_m"] == [1.0, 0.2, -1.5]
    # the ball through the view and the corner pin still lands on the canvas where the view puts it
    sb = proj.ball_to_canvas(ball, P.size[0] / P.size[1])
    v = proj.proj_to_view([proj.last_ball_proj])[0]
    assert abs(sb.u - v[0]) < 1e-6 and abs(sb.v - (1 - v[1])) < 1e-6
    # following the ball in two axes: the eye turns to it (pan and tilt), or moves with it
    still = proj.view
    proj.cfg["pov_follow"] = "look"
    assert proj.followed_ball() is None and np.allclose(proj.eye_and_target()[1], target)
    proj.follow_ball(ball, 1 / 60)
    B3 = proj.followed_ball()
    assert B3 is not None and abs(np.linalg.norm(B3) - 1.4) < 0.1          # the projector is the room's origin
    eye2, target2 = proj.eye_and_target()
    assert np.allclose(eye2, [1.0, 0.2, -1.5]) and np.allclose(target2, B3, atol=0.003)
    assert np.allclose(proj.eye_and_target(follow=False)[1], target)        # as set, for the control window
    assert proj.view is not None and proj.view is not still
    assert proj.status()["point_of_view"]["follow"] == "look"
    # smoothed: a ball seen elsewhere moves the point a part of the way in a frame
    X2 = P.rays([[0.6, 0.4]])[0]
    X2 = X2 / np.linalg.norm(X2) * 1.4
    c2, _ = B.project(X2[None])
    r2 = B.K[0, 0] * 0.04 / np.linalg.norm(X2 - B.C) / B.size[0]
    ball2 = BallState(x=c2[0, 0], y=c2[0, 1], x_now=c2[0, 0], y_now=c2[0, 1], r=r2, visible=1.0, state="tracking")
    proj._depth_t = 0.0                     # a new reading of the ball's distance
    proj.follow_ball(ball2, 0.1)
    proj._depth_t = 0.0
    proj.follow_ball(ball2, 1e6)            # long after: there
    far = proj.followed_ball().copy()
    assert np.linalg.norm(far - B3) > 0.2
    lost = BallState(x=0.5, y=0.5, x_now=0.5, y_now=0.5, r=0.0, visible=0.0, state="lost")
    proj.follow_ball(lost, 1.0)
    assert np.allclose(proj.followed_ball(), far)                        # stays where the ball was lost
    proj.cfg["pov_follow"] = "move"
    eye3, target3 = proj.eye_and_target()
    assert np.allclose(eye3[:2], far[:2], atol=0.003) and eye3[2] == pytest.approx(-1.5)
    assert np.allclose(target3, target) and proj.view is not None
    proj.cfg["pov_follow"] = "off"
    proj.follow_ball(ball, 1 / 60)
    assert proj.followed_ball() is None and np.allclose(proj.eye_and_target()[0], [1.0, 0.2, -1.5])
    proj.cfg["pov"] = "projector"
    # loading again finds both setups
    again = Projection(s)
    assert again.lens is not None and again.rig is not None


def test_lengths_in_feet_and_inches():
    from sfere.projection import length
    assert length(0.9144, "imperial") == "3 ft 0 in"
    assert length(0.965, "imperial") == "3 ft 2 in"
    assert length(0.08, "imperial", small=True) == "3.1 in (80 mm)"
    assert length(0.9, "metric") == "0.90 m" and length(0.08, small=True) == "80 mm"


def _straightness(xy: np.ndarray) -> float:
    """How far points stray from their best line, relative to its length."""
    xy = xy[np.isfinite(xy).all(1)]
    c = xy - xy.mean(0)
    sv = np.linalg.svd(c, compute_uv=False)
    return float(sv[1] / sv[0])


def test_a_picture_made_for_an_eye_in_the_room():
    """Lines straight in the picture made for an eye stay straight seen from that eye, though they
    bend on the projector across the corner's crease."""
    from sfere.projection import pov
    P, A, B = make_rig()
    rig = solve(cell_pairs(P, A, seed=1), cell_pairs(P, B, seed=2), B.size, P.size, 70.0,
                float(np.linalg.norm(B.C)), 0.08)
    # the room is level with the crease: here the projector's frame with y up
    assert np.allclose(np.abs(rig.room_R @ rig.proj_R @ rig.crease), [0, 1, 0], atol=0.03)
    eye = np.array([-1.6, -0.3, 0.4])                  # left of the projector, a little lower
    target = pov.wall_center(rig)
    view = pov.eye_view(rig, eye, target, P.size[0] / P.size[1])
    R = pov.look(eye, target)
    for line in (np.c_[np.linspace(0.3, 0.7, 30), np.full(30, 0.5)],         # inside what the eye sees lit
                 np.c_[np.linspace(0.32, 0.68, 30), np.linspace(0.2, 0.8, 30)]):
        p = pov.inverse(view, line)
        assert np.isfinite(p).mean() > 0.8
        X = hit(P.C, P.rays(np.nan_to_num(p, nan=0.5)))[np.isfinite(p).all(1)]
        Q = (X * [1, -1, 1] - eye) @ R.T               # the true wall points, seen by the eye
        seen = Q[:, :2] / Q[:, 2:3]
        # how far from straight, as a share of the picture: within a few pixels of a 1920 wide one
        scale = np.linalg.norm(seen[-1] - seen[0]) / np.linalg.norm(line[-1] - line[0])
        c = seen - seen.mean(0)
        off = np.abs(c @ np.linalg.svd(c)[2][1]).max() / scale
        assert off < 0.004, off
        assert _straightness(p) > 2 * _straightness(seen)     # on the projector they bend
    # back and forth
    q = np.array([[0.3, 0.4], [0.6, 0.55]])
    assert np.allclose(pov.sample(view, pov.inverse(view, q)), q, atol=0.004)


def test_output_draws_through_the_view(gl):
    """The projector's picture through a view grid: a view that mirrors left and right shows the
    test card mirrored; off the wall stays dark."""
    from sfere.projection.output import ProjectorOutput
    from test_projection import _read
    size = (160, 90)
    out = ProjectorOutput(gl)
    target = gl.target(size, dtype="f1")
    card = np.zeros((90, 160, 3), np.uint8)
    card[:, :80] = 255                          # the picture's left half white
    gw, gh = 32, 18
    x, y = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
    view = np.stack([1 - x, y, np.ones_like(x)], -1).astype(np.float32)
    view[:, :4, 2] = 0                          # the projector's left edge isn't on the wall
    target.use()
    out.draw(size, None, source=1, card=card, view=view)
    img = _read(gl, target).astype(int).sum(2)
    assert img[45, 120] > 600 and img[45, 60] < 60       # mirrored: white on the right
    assert img[45, 5] < 60                                 # off the wall: dark
    target.use()
    out.draw(size, None, source=1, card=card)
    img = _read(gl, target).astype(int).sum(2)
    assert img[45, 40] > 600 and img[45, 120] < 60


def corner_labels(P, cell=8):
    """The corner's two walls over the projector's cells: 1 left, 2 right (as find_surfaces would)."""
    w, h = P.size
    gw, gh = (w - 1) // cell + 1, (h - 1) // cell + 1
    x, y = np.meshgrid((np.arange(gw) + 0.5) * cell / w, (np.arange(gh) + 0.5) * cell / h)
    X = hit(P.C, P.rays(np.c_[x.ravel(), y.ravel()]))
    lab = np.where(X[:, 0] < -0.03, 1, np.where(X[:, 0] > 0.03, 2, 0)).reshape(gh, gw)
    return lab.astype(np.int8)


def test_the_lens_is_measured_and_straightened():
    """A camera whose lens bows lines outward (8 % at the corners): the setups' flat faces measure
    it, and the rig with it places the ball as well as with a perfect lens; without it, worse."""
    from sfere.projection import lens as L
    from sfere.projection.rig import _pairs
    P, A, B = make_rig(barrel=0.08)
    labels = corner_labels(P)
    a, b = cell_pairs(P, A, seed=1), cell_pairs(P, B, seed=2)
    m = {}
    for name, d in (("lens", a), ("here", b)):
        cells, cam, proj = _pairs(d)
        m[name] = L.measure(cam, proj, cells, labels, B.size)
        print(f"\n{name}: {m[name]}")
        assert m[name]["rms_px_after"] < 0.4 < m[name]["rms_px_before"]      # down to the noise
    assert 4 < m["here"]["corner_pct"] < 14
    # a perfect lens measures as none
    P0, A0, B0 = make_rig()
    cells, cam, proj = _pairs(cell_pairs(P0, B0, seed=2))
    assert abs(L.measure(cam, proj, cells, labels, B0.size)["corner_pct"]) < 0.5
    k = {n: L.k_from_pct(m[n]["corner_pct"], B.size) for n in m}
    with_lens = solve(a, b, B.size, P.size, 0.0, float(np.linalg.norm(B.C)), 0.08, k["lens"], k["here"])
    without = solve(a, b, B.size, P.size, 0.0, float(np.linalg.norm(B.C)), 0.08)
    e1, e0 = ball_error(with_lens, P, B), ball_error(without, P, B)
    print(f"with the lens: {np.median(e1):.1f} px ({with_lens.report}); without: {np.median(e0):.1f} px "
          f"({without.report})")
    assert np.median(e1) < 6 and np.median(e1) < np.median(e0) / 2
    assert abs(with_lens.report["corner_angle_deg"] - 90) < 3
    # straighten and bend undo each other
    q = np.array([[3.0, 5.0], [640, 360], [1270, 700]])
    assert np.allclose(L.bend(L.straighten(q, k["here"], B.size), k["here"], B.size), q, atol=1e-6)
