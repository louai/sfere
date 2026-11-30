"""Camera <-> projector geometry, and the corner-pin warp of the output.

Points are normalized: x right and y down, 0..1 across the camera image or the projector's
frame (the output window, fullscreen on the projector). The camera sits next to the
projector and both see a flat wall, so a homography relates them; a cubic correction fitted
to what the homography leaves over takes up the webcam's lens distortion and a slightly
uneven wall.
"""
from __future__ import annotations

import cv2
import numpy as np

UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def _terms(p: np.ndarray, deg: int) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    return np.stack([x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:3]


class Warp:
    """One direction of the mapping: a homography, then a smooth polynomial correction."""

    def __init__(self, H, coef=None, center=(0.5, 0.5), scale=2.0, deg=3):
        self.H = np.asarray(H, np.float64)
        self.coef = None if coef is None else np.asarray(coef, np.float64)
        self.center = np.asarray(center, np.float64)
        self.scale = float(scale)
        self.deg = int(deg)

    def __call__(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        q = apply_h(self.H, p)
        if self.coef is not None:
            q = q + _terms((p - self.center) * self.scale, self.deg) @ self.coef
        return q

    @classmethod
    def fit(cls, src: np.ndarray, dst: np.ndarray, thresh: float, dst_px=(1.0, 1.0)) -> tuple["Warp", np.ndarray]:
        """Fit src -> dst with RANSAC (threshold in dst units); returns the warp and the inliers."""
        src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, thresh, maxIters=4000, confidence=0.999)
        if H is None:
            raise ValueError("the points don't fit a flat surface")
        inl = inl.ravel().astype(bool)
        H, _ = cv2.findHomography(src[inl], dst[inl], 0)        # refit on the inliers
        w = cls(H)
        # The cubic only earns its place with enough well-spread points, and when it helps.
        if inl.sum() >= 40:
            center = src[inl].mean(0)
            scale = 1.0 / max(np.abs(src[inl] - center).max(), 1e-6)
            A = _terms((src[inl] - center) * scale, 3)
            r = dst[inl] - apply_h(H, src[inl])
            lam = 1e-4 * len(A)
            coef = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ r)
            cand = cls(H, coef, center, scale, 3)
            px = np.asarray(dst_px, np.float64)
            before = np.sqrt((((r) * px) ** 2).sum(1).mean())
            after = np.sqrt((((dst[inl] - cand(src[inl])) * px) ** 2).sum(1).mean())
            if after < 0.85 * before:
                w = cand
            # points the corrected warp still misses badly are outliers too
            err = np.linalg.norm((dst - w(src)) * px, axis=1)
            inl &= err < max(3.0 * np.median(err[inl]), thresh * px.mean())
        return w, inl

    def to_json(self) -> dict:
        return {"H": self.H.tolist(), "coef": None if self.coef is None else self.coef.tolist(),
                "center": self.center.tolist(), "scale": self.scale, "deg": self.deg}

    @classmethod
    def from_json(cls, d: dict) -> "Warp":
        return cls(d["H"], d.get("coef"), d.get("center", (0.5, 0.5)), d.get("scale", 2.0), d.get("deg", 3))


class Mapping:
    """Camera <-> projector for points on the wall, fitted from structured-light correspondences."""

    def __init__(self, forward: Warp, inverse: Warp, cam_size, proj_size, rms_px: float = 0.0, points: int = 0):
        self.forward, self.inverse = forward, inverse
        self.cam_size = tuple(int(v) for v in cam_size)
        self.proj_size = tuple(int(v) for v in proj_size)
        self.rms_px = float(rms_px)       # camera pixels: how far the fitted points are from where they were seen
        self.points = int(points)

    @classmethod
    def fit(cls, cam: np.ndarray, proj: np.ndarray, cam_size, proj_size) -> "Mapping":
        """The measurement noise is in the camera (a marker corner to a fraction of a camera pixel),
        and a camera pixel can cover a dozen projector pixels, so outliers are judged in camera pixels."""
        cam, proj = np.asarray(cam, np.float64), np.asarray(proj, np.float64)
        if len(cam) < 12:
            raise ValueError(f"only {len(cam)} points were found; at least 12 are needed")
        ppx, cpx = np.asarray(proj_size, np.float64), np.asarray(cam_size, np.float64)
        inv, inl = Warp.fit(proj, cam, 2.5 / cpx.mean(), cpx)
        if inl.sum() < 12:
            raise ValueError("the points don't fit a flat wall")
        fwd, _ = Warp.fit(cam[inl], proj[inl], 1e3, ppx)
        err_cam = np.linalg.norm((inv(proj[inl]) - cam[inl]) * cpx, axis=1)
        return cls(fwd, inv, cam_size, proj_size, float(np.sqrt((err_cam ** 2).mean())), int(inl.sum()))

    def cam_to_proj(self, pts) -> np.ndarray:
        return self.forward(pts)

    def proj_to_cam(self, pts) -> np.ndarray:
        return self.inverse(pts)

    def px_scale(self, cam_pt) -> float:
        """Projector pixels per camera pixel around a point (geometric mean of the two axes)."""
        c = np.asarray(cam_pt, np.float64).reshape(2)
        cw, ch = self.cam_size
        e = 4.0 / cw, 4.0 / ch
        p = self.forward(np.array([c, c + (e[0], 0), c + (0, e[1])]))
        pw, ph = self.proj_size
        dx = np.hypot(*((p[1] - p[0]) * (pw, ph))) / 4.0
        dy = np.hypot(*((p[2] - p[0]) * (pw, ph))) / 4.0
        return float(np.sqrt(max(dx * dy, 1e-9)))

    def frame_in_camera(self, n: int = 16) -> np.ndarray:
        """The projector's frame outline as the camera sees it (closed polygon, camera coords)."""
        t = np.linspace(0, 1, n, endpoint=False)
        edge = np.concatenate([np.c_[t, 0 * t], np.c_[0 * t + 1, t], np.c_[1 - t, 0 * t + 1], np.c_[0 * t, 1 - t]])
        return self.proj_to_cam(edge)

    def to_json(self) -> dict:
        return {"forward": self.forward.to_json(), "inverse": self.inverse.to_json(), "cam_size": list(self.cam_size),
                "proj_size": list(self.proj_size), "rms_px": self.rms_px, "points": self.points}

    @classmethod
    def from_json(cls, d: dict) -> "Mapping":
        return cls(Warp.from_json(d["forward"]), Warp.from_json(d["inverse"]), d["cam_size"], d["proj_size"],
                   d.get("rms_px", 0.0), d.get("points", 0))


def corner_pin(corners) -> np.ndarray:
    """Homography taking the picture's unit square (x right, y down) to these four corners in the
    projector's frame: top-left, top-right, bottom-right, bottom-left."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(UNIT_SQUARE.astype(np.float32), c).astype(np.float64)


def convex_quad(corners) -> bool:
    """A corner pin only makes sense for a convex quad in order (no twist, no fold)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    e = np.roll(c, -1, 0) - c                       # edges
    cross = e[:, 0] * np.roll(e, -1, 0)[:, 1] - e[:, 1] * np.roll(e, -1, 0)[:, 0]
    return bool((cross > 1e-6).all() or (cross < -1e-6).all())
