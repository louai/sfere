"""Camera and projector in different places: the pair in 3D.

With the camera on the projector, the wall point the camera sees behind the ball is where the
projector's light meets the ball, near enough. A camera a meter away sees the ball against a
different part of the wall, so the disc and the visuals would land beside the ball. Two setups
fix that:

  1. near the lens: the camera close to the projector's lens, looking the same way;
  2. from the camera's place: the usual setup.

Both measure, for every projector cell, where the camera saw it on the wall, so together they are
a stereo pair: the camera's two positions (an essential matrix), the wall in 3D (triangulated),
then the projector as a camera fit to those 3D points. The distance between the camera and the
projector's lens, measured by hand, gives the scale.

The ball's distance from the camera comes from its apparent size (its real diameter entered),
never past the wall behind it; its 3D position is then projected into the projector.

Camera frame: x right, y down, z forward (OpenCV); "A" is the frame of the camera near the lens.
"""
from __future__ import annotations

import base64
import warnings

import cv2
import numpy as np

from .lens import straighten



def intrinsics(cam_size, hfov_deg: float) -> np.ndarray:
    w, h = cam_size
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def _rays(K: np.ndarray, pts_norm: np.ndarray, size) -> np.ndarray:
    """Points in 0..1 of the image -> normalized camera coordinates (x/z, y/z)."""
    px = np.asarray(pts_norm, np.float64).reshape(-1, 2) * size
    return np.c_[(px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1]]


def _pack(a):
    a = np.ascontiguousarray(a, np.float32)
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


def _unpack(d):
    return np.frombuffer(base64.b64decode(d["data"]), np.float32).reshape(d["shape"]).astype(np.float64)


SURFACE_GRID = (96, 54)      # cells across and down the projector's frame for the wall in 3D


class Rig:
    def __init__(self, K: np.ndarray, R: np.ndarray, t: np.ndarray, M: np.ndarray, proj_size, wall: np.ndarray,
                 ball_diameter_m: float, cam_size, report: dict | None = None, surface: np.ndarray | None = None,
                 crease: np.ndarray | None = None, dist_k: float = 0.0):
        self.K = np.asarray(K, np.float64)          # the camera (at its place)
        self.R, self.t = np.asarray(R, np.float64), np.asarray(t, np.float64).reshape(3)   # X_cam = R X_A + t (m)
        self.M = np.asarray(M, np.float64)          # 3x4: a point in frame A -> projector pixels
        self.proj_size = tuple(int(v) for v in proj_size)
        self.cam_size = tuple(int(v) for v in cam_size)
        self.wall = wall                            # (rows, cols): camera -> wall distance (m), NaN unknown
        self.ball_r = ball_diameter_m / 2
        self.report = report or {}
        self.dist_k = float(dist_k)                 # the camera's lens (lens.py), at its place
        self.proj_center = np.linalg.solve(self.M[:, :3], -self.M[:, 3])     # the projector's lens, in frame A
        # the projector's axes (x right, y down, z forward), from M's rows: M[:, :3] = s K R, s > 0
        # since the wall is in front, K upper triangular with a positive diagonal
        r3 = self.M[2, :3] / np.linalg.norm(self.M[2, :3])
        r2 = self.M[1, :3] - (self.M[1, :3] @ r3) * r3
        r2 /= np.linalg.norm(r2)
        self.proj_R = np.stack([np.cross(r2, r3), r2, r3])     # frame A -> the projector's frame
        # the wall over the projector's frame (rows, cols, 3), frame A, NaN where unmeasured
        self.surface = surface
        self.crease = None if crease is None else np.asarray(crease, np.float64)   # a corner's crease, frame A
        # the room: x right, y up, z ahead as seen from the projector, level with a corner's crease
        # when there is one (the crease is plumb), else with the projector
        down = np.array([0.0, 1.0, 0.0])
        if self.crease is not None:
            c = self.proj_R @ self.crease
            if abs(c[1]) > 0.7:
                down = c * np.sign(c[1])
        ahead = np.array([0.0, 0.0, 1.0]) - down[2] * down
        ahead /= np.linalg.norm(ahead)
        self.room_R = np.stack([np.cross(down, ahead), -down, ahead])   # the projector's frame -> room

    def to_room(self, XA: np.ndarray) -> np.ndarray:
        """Points in frame A -> the room (m): x right, y up, z ahead; the projector at 0."""
        return (np.asarray(XA, np.float64).reshape(-1, 3) - self.proj_center) @ self.proj_R.T @ self.room_R.T

    def from_room(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(P, np.float64).reshape(-1, 3) @ self.room_R @ self.proj_R + self.proj_center

    @property
    def camera_in_room(self) -> np.ndarray:
        return self.to_room(-self.R.T @ self.t)[0]

    def wall_distance(self, cam_xy) -> np.ndarray:
        gh, gw = self.wall.shape
        p = np.asarray(cam_xy, np.float64).reshape(-1, 2)
        i = np.clip((p[:, 1] * gh).astype(int), 0, gh - 1)
        j = np.clip((p[:, 0] * gw).astype(int), 0, gw - 1)
        return self.wall[i, j]

    def _cam_rays(self, cam_xy) -> np.ndarray:
        """Camera points (0..1, as seen) -> normalized pinhole coordinates, the lens straightened."""
        px = straighten(np.asarray(cam_xy, np.float64).reshape(-1, 2) * self.cam_size, self.dist_k, self.cam_size)
        return _rays(self.K, px / self.cam_size, self.cam_size)

    def seen_radius_px(self, cam_xy, r_norm) -> np.ndarray:
        """A ball's apparent radius (r_norm, a fraction of the frame width) in pinhole pixels: the lens
        shrinks or swells things toward the picture's edges."""
        c = np.asarray(cam_xy, np.float64).reshape(-1, 2) * self.cam_size
        r = np.broadcast_to(np.asarray(r_norm, np.float64) * self.cam_size[0], (len(c),))[:, None]
        a = straighten(c - np.c_[r, 0 * r], self.dist_k, self.cam_size)
        b = straighten(c + np.c_[r, 0 * r], self.dist_k, self.cam_size)
        return np.linalg.norm(b - a, axis=1) / 2

    def distance(self, cam_xy, r_norm) -> np.ndarray:
        """The ball's distance from the camera (m): from its apparent radius (r_norm, a fraction of the
        frame width), no closer than 0.3 m and never behind the wall."""
        f = self.K[0, 0]
        d = f * self.ball_r / np.maximum(self.seen_radius_px(cam_xy, r_norm), 0.5)
        wall = self.wall_distance(cam_xy)
        lim = np.where(np.isfinite(wall), wall - self.ball_r, np.inf)
        return np.clip(np.minimum(d, lim), 0.3, None)

    def to_projector(self, cam_xy, dist_m) -> tuple[np.ndarray, np.ndarray]:
        """Points seen by the camera at these distances -> projector coordinates (0..1), and the points
        in frame A."""
        n = self._cam_rays(cam_xy)
        d = np.c_[n, np.ones(len(n))]
        X = d / np.linalg.norm(d, axis=1, keepdims=True) * np.asarray(dist_m, np.float64).reshape(-1, 1)
        XA = (X - self.t) @ self.R                     # R^T (X - t), row-wise
        return self.project(XA), XA

    def project(self, XA: np.ndarray) -> np.ndarray:
        q = np.c_[XA, np.ones(len(XA))] @ self.M.T
        return q[:, :2] / np.maximum(q[:, 2:3], 1e-9) / self.proj_size

    def ball(self, cam_xy, r_norm, dist_m=None):
        """Where the projector meets a ball the camera sees at cam_xy with apparent radius r_norm:
        (projector point, its radius as a fraction of the projector width, distance from the camera)."""
        c = np.asarray(cam_xy, np.float64).reshape(1, 2)
        d = self.distance(c, r_norm) if dist_m is None else np.atleast_1d(float(dist_m))
        p, XA = self.to_projector(c, d)
        side = np.cross(XA[0] - self.proj_center, [0.0, 1.0, 0.0])    # across the projector's ray
        side = side / max(np.linalg.norm(side), 1e-9) * self.ball_r
        q = self.project((XA[0] + side)[None])
        r = float(np.hypot(*((q[0] - p[0]) * self.proj_size))) / self.proj_size[0]
        return p[0], r, float(d[0])

    def scaled(self, baseline_m: float, ball_diameter_m: float) -> "Rig":
        """The same rig with another measured distance between camera and projector (a rig solved
        at 1 m scales to any) and ball size: no need to solve again."""
        k = baseline_m / max(float(np.linalg.norm(-self.R.T @ self.t - self.proj_center)), 1e-9)
        rep = dict(self.report)
        for key in ("camera_from_projector_m", "wall_distance_m"):
            if key in rep:
                rep[key] = [round(float(v) * k, 3) for v in rep[key]]
        return Rig(self.K, self.R, self.t * k, self.M @ np.diag([1 / k, 1 / k, 1 / k, 1.0]), self.proj_size,
                   self.wall * k, ball_diameter_m, self.cam_size, rep,
                   None if self.surface is None else self.surface * k, self.crease, self.dist_k)

    def radius_at(self, cam_xy, dist_m: float) -> float:
        """The ball's radius where the projector meets it, as a fraction of the projector's width."""
        return self.ball(cam_xy, 0.0, dist_m)[1]

    def to_json(self) -> dict:
        return {"K": self.K.tolist(), "R": self.R.tolist(), "t": self.t.tolist(), "M": self.M.tolist(),
                "proj_size": list(self.proj_size), "cam_size": list(self.cam_size), "wall": _pack(self.wall),
                "ball_diameter_m": self.ball_r * 2, "report": self.report,
                "surface": None if self.surface is None else _pack(self.surface),
                "crease": None if self.crease is None else self.crease.tolist(), "dist_k": self.dist_k}

    @classmethod
    def from_json(cls, d: dict, ball_diameter_m: float | None = None) -> "Rig":
        return cls(d["K"], d["R"], d["t"], d["M"], d["proj_size"], _unpack(d["wall"]),
                   ball_diameter_m or d.get("ball_diameter_m", 0.1), d["cam_size"], d.get("report"),
                   _unpack(d["surface"]) if d.get("surface") else None, d.get("crease"), d.get("dist_k", 0.0))


class RigError(Exception):
    pass


def _dlt(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """A 3x4 camera matrix from 3D points (not all on one plane) and their pixels."""
    mx, sx = X.mean(0), np.sqrt(3) / max(np.sqrt(((X - X.mean(0)) ** 2).sum(1)).mean(), 1e-9)
    mu, su = x.mean(0), np.sqrt(2) / max(np.sqrt(((x - x.mean(0)) ** 2).sum(1)).mean(), 1e-9)
    TX = np.diag([sx, sx, sx, 1.0])
    TX[:3, 3] = -sx * mx
    Tu = np.diag([su, su, 1.0])
    Tu[:2, 2] = -su * mu
    Xn = np.c_[X, np.ones(len(X))] @ TX.T
    un = np.c_[x, np.ones(len(x))] @ Tu.T
    rows = []
    for Xi, (u, v, _) in zip(Xn, un):
        rows.append(np.r_[Xi, np.zeros(4), -u * Xi])
        rows.append(np.r_[np.zeros(4), Xi, -v * Xi])
    A = np.asarray(rows)
    P = np.linalg.eigh(A.T @ A)[1][:, 0].reshape(3, 4)
    return np.linalg.inv(Tu) @ P @ TX


def pairs_json(cam: np.ndarray, proj: np.ndarray, cells: np.ndarray, every: int = 2) -> dict:
    """A setup's stripe measurements, kept for working out the rig: every other projector cell."""
    keep = (cells[:, 0] % every == 0) & (cells[:, 1] % every == 0)
    return {"cells": _pack(cells[keep]), "cam": _pack(cam[keep]), "proj": _pack(proj[keep])}


def _pairs(d: dict):
    return _unpack(d["cells"]).astype(np.int64), _unpack(d["cam"]), _unpack(d["proj"])


def solve(lens: dict, here: dict, cam_size, proj_size, hfov_deg: float, baseline_m: float,
          ball_diameter_m: float, k_lens: float = 0.0, k_here: float = 0.0) -> Rig:
    """The camera and projector in 3D, from the stripe measurements (pairs_json) of the setup near
    the projector's lens (`lens`) and of the setup from the camera's place (`here`).

    Both setups saw the same wall point for each projector cell, so the two camera positions are a
    stereo pair: their relative pose (an essential matrix), the wall in 3D, and then the projector
    as a camera fit to those 3D points. The camera needn't be exactly at the lens for the first
    setup; close to it keeps the projector's whole picture in view. The wall must not be flat (a
    corner, or something standing in front of it during both setups). k_lens, k_here: the camera's
    lens in each setup (lens.py)."""
    ca, pa_cam, _ = _pairs(lens)
    cb, pb_cam, pb = _pairs(here)
    ka, kb = ca[:, 1] * 100000 + ca[:, 0], cb[:, 1] * 100000 + cb[:, 0]
    common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    if len(common) < 50:
        raise RigError(f"the two setups share only {len(common)} measured points: the camera must see the "
                       "projection from both places")
    px_a, px_b, proj = pa_cam[ia] * cam_size, pb_cam[ib] * cam_size, pb[ib]
    raw_b = pb_cam[ib]                          # as seen: the wall's distance is looked up by these
    px_a, px_b = straighten(px_a, k_lens, cam_size), straighten(px_b, k_here, cam_size)
    # a flat wall (or a camera turned but not moved) lines up both views through one homography:
    # then the camera's position can't be told apart from its turn
    H, h_in = cv2.findHomography(px_a, px_b, cv2.RANSAC, 1.5)
    if H is not None and h_in.mean() > 0.9:
        raise RigError("seen from both places the projection lines up like one flat wall, so the camera's position "
                       "can't be worked out: aim at a corner, or stand something (a box, a chair) in front of the "
                       "wall during both setups")
    # each setup's own field of view: the camera's zoom may differ between them
    hfov_lens, hfov_deg = _find_hfovs(px_a, px_b, cam_size, hfov_deg or None)
    K_lens, K = intrinsics(cam_size, hfov_lens), intrinsics(cam_size, hfov_deg)
    f = K[0, 0]
    rel = _relative(K_lens, K, px_a, px_b, cam_size)
    if rel is None:
        raise RigError("the two setups don't fit together")
    R, t, inl, good, nA, nB, _, _ = rel
    if inl.mean() < 0.5:     # a rig from a few of the points would cover a sliver of the wall
        raise RigError(f"only {inl.mean():.0%} of the points from the two setups fit together: did the camera move "
                       "during one of them?")
    if good.mean() < 0.6:
        raise RigError("the camera's two positions can't be worked out: did both setups see the same projection?")
    t = t.ravel()
    a, b, pp, rb = nA[inl][good], nB[inl][good], proj[inl][good], raw_b[inl][good]
    da, db = np.c_[a, np.ones(len(a))] @ R.T, np.c_[b, np.ones(len(b))]
    cosang = (da * db).sum(1) / np.linalg.norm(da, axis=1) / np.linalg.norm(db, axis=1)
    if np.degrees(np.arccos(np.clip(np.median(cosang), -1, 1))) < 2.0:
        raise RigError("the camera hardly moved between the two setups: if it stays on the projector, the second "
                       "setup isn't needed")
    Xh = cv2.triangulatePoints(np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([R, t[:, None]]), a.T, b.T)
    XA = (Xh[:3] / Xh[3]).T
    XB = XA @ R.T + t
    front = (XA[:, 2] > 0) & (XB[:, 2] > 0)
    XA, XB, b, pp, rb = XA[front], XB[front], b[front], pp[front], rb[front]
    if len(XA) < 30:
        raise RigError("the measured wall ends up behind the camera")
    spread = np.linalg.svd(XA - XA.mean(0), compute_uv=False)
    if spread[2] / spread[0] < 0.03:
        raise RigError("the wall is flat, so the projector's position can't be worked out: aim at a corner, or "
                       "stand something (a box, a chair) in front of the wall during both setups")
    # the projector, as a camera looking at the measured points
    px = pp * proj_size
    M = _dlt(XA, px)
    rep = np.c_[XA, np.ones(len(XA))] @ M.T
    if np.median(rep[:, 2]) < 0:
        M = -M
        rep = -rep
    proj_res = np.linalg.norm(rep[:, :2] / rep[:, 2:3] - px, axis=1)
    keep = proj_res < max(3.0, 3 * float(np.median(proj_res)))
    M = _dlt(XA[keep], px[keep])
    rep = np.c_[XA, np.ones(len(XA))] @ M.T
    if np.median(rep[:, 2]) < 0:
        M = -M
        rep = -rep
    proj_res = np.linalg.norm(rep[:, :2] / rep[:, 2:3] - px, axis=1)
    # scale: the measured distance between the camera and the projector's lens
    Kp, Rp, c = cv2.decomposeProjectionMatrix(M)[:3]
    cp = (c[:3] / c[3]).ravel()
    cb = -R.T @ t
    k = baseline_m / max(np.linalg.norm(cb - cp), 1e-9)
    t, XA, XB = t * k, XA * k, XB * k
    M = M @ np.diag([1 / k, 1 / k, 1 / k, 1.0])
    cp, cb = cp * k, cb * k
    cam_res = np.linalg.norm(XB[:, :2] / XB[:, 2:3] - b, axis=1) * f
    # the camera's distance to the wall over its image
    gw, gh = 64, 36
    dist = np.linalg.norm(XB, axis=1)
    camp = rb * cam_size
    ix = np.clip((camp[:, 0] / cam_size[0] * gw).astype(int), 0, gw - 1)
    iy = np.clip((camp[:, 1] / cam_size[1] * gh).astype(int), 0, gh - 1)
    wall = np.full((gh, gw), np.nan)
    cell = iy * gw + ix
    for c_ in np.unique(cell):
        wall.flat[c_] = np.median(dist[cell == c_])
    wall = _fill(wall)
    # the camera's position relative to the projector, in the projector's frame
    Rp = Rp / np.linalg.det(Rp) ** (1 / 3)
    rel = Rp @ (cb - cp)
    hfov_p = float(np.degrees(2 * np.arctan(proj_size[0] / 2 / Kp[0, 0] * Kp[2, 2])))
    report = {"points": int(len(XA)), "camera_hfov_deg": round(float(hfov_deg), 1),
              "lens_setup_hfov_deg": round(float(hfov_lens), 1), "camera_residual_px": round(float(np.median(cam_res)), 2),
              "projector_residual_px": round(float(np.median(proj_res)), 2),
              "camera_from_projector_m": [round(float(v), 3) for v in rel],
              "projector_hfov_deg": round(abs(hfov_p), 1),
              "wall_distance_m": [round(float(np.nanmin(wall)), 2), round(float(np.nanmax(wall)), 2)]}
    corner = _corner_angle(XA)
    crease = None
    if corner is not None:
        report["corner_angle_deg"] = round(corner[0], 1)
        crease = corner[1]
    # the wall over the projector's frame, for points of view (pov.py)
    sw, sh = SURFACE_GRID
    sx = np.clip((pp[:, 0] * sw).astype(int), 0, sw - 1)
    sy = np.clip((pp[:, 1] * sh).astype(int), 0, sh - 1)
    # each cell's point at its center: a plane fit (3D against projector position) to the points in it
    key = sy * sw + sx
    du, dv = pp[:, 0] * sw - sx - 0.5, pp[:, 1] * sh - sy - 0.5
    n = sw * sh

    def acc(w):
        return np.bincount(key, w, minlength=n)
    one = np.ones(len(pp))
    A = np.stack([np.stack([acc(one), acc(du), acc(dv)], -1), np.stack([acc(du), acc(du * du), acc(du * dv)], -1),
                  np.stack([acc(dv), acc(du * dv), acc(dv * dv)], -1)], -2)            # (n, 3, 3)
    rhs = np.stack([np.stack([acc(XA[:, i]), acc(du * XA[:, i]), acc(dv * XA[:, i])], -1) for i in range(3)], -1)
    surface = np.full((n, 3), np.nan)
    full = (A[:, 0, 0] >= 3) & (np.abs(np.linalg.det(A)) > 1e-6)
    surface[full] = np.linalg.solve(A[full], rhs[full])[:, 0, :]
    few = (A[:, 0, 0] > 0) & ~full
    surface[few] = rhs[few][:, 0, :] / A[few, 0, 0][:, None]
    surface = surface.reshape(sh, sw, 3)
    surface = np.stack([_fill(surface[..., i]) for i in range(3)], -1)
    # less noise: each point the mean of its 3x3 neighbourhood (the measured cells among it)
    pad = np.pad(surface, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    stack = np.stack([pad[1 + dy:1 + dy + sh, 1 + dx:1 + dx + sw] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        smooth = np.nanmean(stack, axis=0)
    surface = np.where(np.isfinite(surface), smooth, np.nan)
    return Rig(K, R, t, M, proj_size, wall, ball_diameter_m, cam_size, report, surface, crease, k_here)


def _relative(KA, KB, px_a, px_b, cam_size):
    """The second camera position relative to the first (rotation, unit translation) and how well
    the points fit it (median Sampson error, camera pixels)."""
    f = KB[0, 0]
    nA, nB = _rays(KA, px_a / cam_size, cam_size), _rays(KB, px_b / cam_size, cam_size)
    pick = np.random.default_rng(0).choice(len(nA), min(len(nA), 1500), replace=False)
    E, _ = cv2.findEssentialMat(nA[pick], nB[pick], np.eye(3), cv2.RANSAC, 0.999, 1.5 / f)
    if E is None or E.shape != (3, 3):
        return None
    inl = _sampson(E, nA, nB) < (1.5 / f) ** 2
    if inl.sum() < 30:
        return None
    E = _refine(nA[inl], nB[inl])           # a minimal sample's E, redone from all the points that fit it
    inl = _sampson(E, nA, nB) < (1.5 / f) ** 2
    if inl.sum() < 30:
        return None
    _, R, t, pose_inl = cv2.recoverPose(E, nA[inl], nB[inl], np.eye(3))
    all_err = np.sqrt(_sampson(E, nA, nB)) * f
    err = float(np.median(all_err[inl]))
    return R, t, inl, pose_inl.ravel() > 0, nA, nB, err, float(np.median(all_err))


def _find_hfovs(px_a, px_b, cam_size, hfov_b: float | None = None) -> tuple[float, float]:
    """The camera's horizontal field of view in each setup (its zoom may have changed between
    them): those for which the two views' fundamental matrix becomes an essential one (two equal
    singular values), the image's center taken as the lens's. hfov_b: the second's, if known."""
    F, m = cv2.findFundamentalMat(px_a, px_b, cv2.FM_RANSAC, 1.0, 0.999)
    if F is None or F.shape != (3, 3):
        return 70.0, hfov_b or 70.0
    m = m.ravel() > 0
    F, _ = cv2.findFundamentalMat(px_a[m], px_b[m], cv2.FM_8POINT)
    w, h = cam_size

    def cost(ha, hb):
        fa = (w / 2) / np.tan(np.radians(ha) / 2)
        fb = (w / 2) / np.tan(np.radians(hb) / 2)
        KA = np.zeros((*fa.shape, 3, 3))
        KA[..., 0, 0] = KA[..., 1, 1] = fa
        KA[..., 0, 2], KA[..., 1, 2], KA[..., 2, 2] = w / 2, h / 2, 1.0
        KB = np.zeros_like(KA)
        KB[..., 0, 0] = KB[..., 1, 1] = fb
        KB[..., 0, 2], KB[..., 1, 2], KB[..., 2, 2] = w / 2, h / 2, 1.0
        sv = np.linalg.svd(np.swapaxes(KB, -1, -2) @ F @ KA, compute_uv=False)
        return (sv[..., 0] - sv[..., 1]) / (sv[..., 0] + sv[..., 1])
    # Two equal singular values pick out a valley of (first, second) pairs rather than a point;
    # along it, how well the points fit the pair's essential matrix decides
    def along(ha: float) -> float:
        if hfov_b:
            return hfov_b
        gb = np.arange(30.0, 110.01, 0.25)
        return float(gb[np.argmin(cost(np.full_like(gb, ha), gb))])

    def fit(ha: float) -> tuple[float, float]:
        hb = along(ha)
        r = _relative(intrinsics(cam_size, ha), intrinsics(cam_size, hb), px_a, px_b, cam_size)
        return (np.inf if r is None else r[7]), hb
    grid = np.arange(34.0, 106.1, 4.0)
    i = int(np.argmin([fit(h)[0] for h in grid]))
    lo, hi = grid[i] - 4.0, grid[i] + 4.0
    for _ in range(10):                                  # golden section
        m1, m2 = hi - 0.618 * (hi - lo), lo + 0.618 * (hi - lo)
        if fit(m1)[0] < fit(m2)[0]:
            hi = m2
        else:
            lo = m1
    ha = (lo + hi) / 2
    hb = fit(ha)[1]

    # the valley's floor is sharp: settle both on the points' fit itself, a coordinate at a time
    def err(ha, hb):
        r = _relative(intrinsics(cam_size, ha), intrinsics(cam_size, hb), px_a, px_b, cam_size)
        return np.inf if r is None else r[7]

    def settle(f, x, span):
        lo, hi = x - span, x + span
        for _ in range(12):
            m1, m2 = hi - 0.618 * (hi - lo), lo + 0.618 * (hi - lo)
            if f(m1) < f(m2):
                hi = m2
            else:
                lo = m1
        return (lo + hi) / 2
    if hfov_b:
        for span in (2.0, 0.6):
            ha = settle(lambda h: err(h, hb), ha, span)
    else:       # a long, tilted valley: a simplex walks along it
        ha, hb = _nelder_mead(lambda x: err(x[0], x[1]), np.array([ha, hb]), 1.0, 60)
    return round(ha, 2), round(hb, 2)


def _nelder_mead(f, x0: np.ndarray, step: float, evals: int) -> np.ndarray:
    """Minimize f over a few dimensions without derivatives."""
    pts = [x0] + [x0 + step * e for e in np.eye(len(x0))]
    vals = [f(p) for p in pts]
    n = len(pts)
    for _ in range(evals):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        c = np.mean(pts[:-1], axis=0)
        r = c + (c - pts[-1])
        fr = f(r)
        if fr < vals[0]:
            e = c + 2 * (c - pts[-1])
            fe = f(e)
            pts[-1], vals[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = r, fr
        else:
            k = c + 0.5 * (pts[-1] - c)
            fk = f(k)
            if fk < vals[-1]:
                pts[-1], vals[-1] = k, fk
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
        if max(np.abs(p - pts[0]).max() for p in pts[1:]) < 0.02:
            break
    return pts[int(np.argmin(vals))]


def _sampson(E, a, b) -> np.ndarray:
    ha, hb = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    Ea, Etb = ha @ E.T, hb @ E
    num = (hb * Ea).sum(1) ** 2
    return num / (Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2)


def _refine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The essential matrix by least squares over all the points (eight-point, then made essential)."""
    A = np.c_[b[:, :1] * a, b[:, :1], b[:, 1:2] * a, b[:, 1:2], a, np.ones(len(a))]
    E = np.linalg.eigh(A.T @ A)[1][:, 0].reshape(3, 3)
    u, _, vt = np.linalg.svd(E)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def _fill(grid: np.ndarray) -> np.ndarray:
    """Unknown cells next to known ones take their neighbours' median (a few rings)."""
    g = grid.copy()
    for _ in range(4):
        miss = ~np.isfinite(g)
        if not miss.any():
            break
        pad = np.pad(g, 1, constant_values=np.nan)
        stack = np.stack([pad[1 + dy:1 + dy + g.shape[0], 1 + dx:1 + dx + g.shape[1]]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")         # all-NaN neighbourhoods stay NaN
            med = np.nanmedian(stack, axis=0)
        g[miss] = med[miss]
    return g


def _corner_angle(X: np.ndarray):
    """The angle between the two largest planes in the measured wall (90 in a room's corner), and
    the direction of their crease; or None."""
    rng = np.random.default_rng(0)
    left, normals = np.arange(len(X)), []
    scale = np.median(np.linalg.norm(X - X.mean(0), axis=1))
    for _ in range(2):
        if len(left) < 30:
            return None
        best = None
        for _ in range(300):
            s = X[rng.choice(left, 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            on = np.abs((X[left] - s[0]) @ n) < 0.01 * scale
            if best is None or on.sum() > best[1].sum():
                best = (n, on)
        if best is None or best[1].sum() < 0.15 * len(X):
            return None
        pts = X[left][best[1]]
        n = np.linalg.svd(pts - pts.mean(0))[2][2]
        normals.append(n)
        left = left[~best[1]]
    crease = np.cross(normals[0], normals[1])
    if np.linalg.norm(crease) < 0.1:
        return None
    return (float(np.degrees(np.arccos(np.clip(abs(normals[0] @ normals[1]), 0, 1)))),
            crease / np.linalg.norm(crease))
