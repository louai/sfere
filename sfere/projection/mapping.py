"""Camera <-> projector geometry, and the corner-pin warp of the output.

Points are normalized: x right and y down, 0..1 across the camera image or the projector's
frame (the output window, fullscreen on the projector). On a flat wall a homography relates
them, and a cubic correction fitted to what it leaves over takes up the webcam's lens
distortion. A corner, a column or a round object isn't one plane: there the setup's stripe
patterns measure the correspondence for every small block of the projector (Dense), and the
mapping follows those measurements, falling back on the plane only where nothing was measured.
find_surfaces() splits the measured area into flat faces (each wall of a corner) and the rest.
"""
from __future__ import annotations

import base64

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


def _pack(a: np.ndarray) -> dict:
    return {"shape": list(a.shape), "dtype": str(a.dtype), "data": base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()}


def _unpack(d: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["data"]), d["dtype"]).reshape(d["shape"]).copy()


def _neighbours(grid: np.ndarray) -> np.ndarray:
    """The 3x3 neighbourhood of every cell, stacked first (NaN outside)."""
    gh, gw = grid.shape[:2]
    pad = np.full((gh + 2, gw + 2) + grid.shape[2:], np.nan, grid.dtype)
    pad[1:-1, 1:-1] = grid
    return np.stack([pad[dy:dy + gh, dx:dx + gw] for dy in range(3) for dx in range(3)])


def _clean(grid: np.ndarray, tol: float, fill_passes: int = 2) -> np.ndarray:
    """Drop cells far from their neighbours' median (a misread stripe), then fill small holes
    from their neighbours (a cell no camera pixel landed on)."""
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(_neighbours(grid), axis=0)
            bad = np.linalg.norm(grid - med, axis=-1) > tol
            grid = grid.copy()
            grid[bad] = np.nan
            for _ in range(fill_passes):
                nb = _neighbours(grid)
                fill = np.nanmean(nb, axis=0)
                enough = np.isfinite(nb[..., 0]).sum(0) >= 4
                hole = ~np.isfinite(grid[..., 0]) & enough
                grid[hole] = fill[hole]
    return grid


def _bilinear(grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sample a (rows, cols, 2) grid of cell centres at points in 0..1; NaN where nothing near was measured."""
    gh, gw = grid.shape[:2]
    fx, fy = pts[:, 0] * gw - 0.5, pts[:, 1] * gh - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - x0, fy - y0
    out = np.zeros((len(pts), 2))
    wsum = np.zeros(len(pts))
    for dx, dy, wt in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)), (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
        xi, yi = np.clip(x0 + dx, 0, gw - 1), np.clip(y0 + dy, 0, gh - 1)
        v = grid[yi, xi]
        ok = np.isfinite(v[:, 0]) & (np.abs(x0 + dx - xi) == 0) & (np.abs(y0 + dy - yi) == 0)
        wt = np.where(ok, wt, 0.0)
        out += np.where(ok[:, None], v, 0.0) * wt[:, None]
        wsum += wt
    with np.errstate(invalid="ignore", divide="ignore"):
        out /= wsum[:, None]
    out[wsum < 0.2] = np.nan
    return out


class Dense:
    """The measured correspondence: pc (projector cells -> camera point) and cp (camera grid ->
    projector point), NaN where nothing was measured."""

    CAM_GRID = (320, 180)

    def __init__(self, pc: np.ndarray, cp: np.ndarray):
        self.pc, self.cp = pc.astype(np.float32), cp.astype(np.float32)

    @classmethod
    def build(cls, cam: np.ndarray, proj: np.ndarray, cells: np.ndarray, proj_cells: tuple[int, int],
              cam_size) -> "Dense":
        gw, gh = proj_cells
        pc = np.full((gh, gw, 2), np.nan, np.float32)
        pc[cells[:, 1], cells[:, 0]] = cam
        pc = _clean(pc, 3.0 / cam_size[0])
        cw, ch = cls.CAM_GRID
        ix = np.clip((cam[:, 0] * cw).astype(int), 0, cw - 1)
        iy = np.clip((cam[:, 1] * ch).astype(int), 0, ch - 1)
        k = iy * cw + ix
        n = np.bincount(k, minlength=cw * ch)
        cp = np.full((ch, cw, 2), np.nan, np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            for d in (0, 1):
                cp[..., d] = (np.bincount(k, proj[:, d], minlength=cw * ch) / n).reshape(ch, cw)
        cp = _clean(cp, 4.0 * max(1.0 / gw, 1.0 / gh), fill_passes=3)
        return cls(pc, cp)

    def cam_to_proj(self, pts: np.ndarray) -> np.ndarray:
        return _bilinear(self.cp, pts)

    def proj_to_cam(self, pts: np.ndarray) -> np.ndarray:
        return _bilinear(self.pc, pts)

    def to_json(self) -> dict:
        return {"pc": _pack(self.pc), "cp": _pack(self.cp)}

    @classmethod
    def from_json(cls, d: dict) -> "Dense":
        return cls(_unpack(d["pc"]), _unpack(d["cp"]))


def find_surfaces(cam: np.ndarray, proj: np.ndarray, cells: np.ndarray, proj_cells: tuple[int, int], cam_size,
                  max_faces: int = 4, tol_px: float = 2.0):
    """Split measured pairs into flat faces, largest first: a plane is what one homography
    explains (within tol_px camera pixels). Returns a (rows, cols) label grid over the projector's
    cells: -1 not seen by the camera, 0 seen but on no flat face (curved, or a sliver), 1.. faces;
    and each face's share of the seen area."""
    gw, gh = proj_cells
    labels = np.full((gh, gw), -1, np.int8)
    labels[cells[:, 1], cells[:, 0]] = 0
    left = np.arange(len(cam))
    shares = []
    tol = tol_px / cam_size[0]
    for face in range(1, max_faces + 1):
        if len(left) < 60:
            break
        H, inl = cv2.findHomography(proj[left], cam[left], cv2.RANSAC, tol, maxIters=3000)
        if H is None:
            break
        inl = inl.ravel().astype(bool)
        if inl.sum() < max(60, 0.06 * len(cam)):
            break
        # keep the plane's connected bulk (RANSAC also picks stray cells that happen to fit)
        m = np.zeros((gh, gw), np.uint8)
        idx = left[inl]
        m[cells[idx, 1], cells[idx, 0]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            break
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        region = cv2.morphologyEx((lab == big).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        region &= labels == 0
        if region.sum() < max(60, 0.06 * len(cam)):
            break
        labels[region] = face
        shares.append(float(region.sum()) / len(cam))
        taken = region[cells[left, 1], cells[left, 0]]
        left = left[~taken]
    if len(shares) > 1:
        # Near a crease both planes fit almost as well, and the first found took the strip: refit each
        # face on its own cells, give every cell to the one that explains it best, and tidy up.
        lab_pts = labels[cells[:, 1], cells[:, 0]]
        hs = [cv2.findHomography(proj[lab_pts == f], cam[lab_pts == f], 0)[0] for f in range(1, len(shares) + 1)]
        res = np.stack([np.linalg.norm(apply_h(H, proj) - cam, axis=1) for H in hs])
        best = res.argmin(0) + 1
        best[res.min(0) > tol] = 0
        relabel = np.full((gh, gw), -1, np.int8)
        relabel[cells[:, 1], cells[:, 0]] = best
        labels = relabel.copy()
        for f in range(1, len(shares) + 1):
            m = cv2.morphologyEx((relabel == f).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            labels[(relabel == f) & (m == 0)] = 0
        # cells right on the crease fit both faces about equally and flip between them: a median
        # over the neighbourhood straightens the seam
        seen = labels >= 0
        smooth = cv2.medianBlur((labels + 1).astype(np.uint8), 5).astype(np.int8) - 1
        labels = np.where(seen, np.maximum(smooth, 0), -1).astype(np.int8)
        shares = [float((labels == f).sum()) / len(cam) for f in range(1, len(shares) + 1)]
    return labels, shares


class Mapping:
    """Camera <-> projector for points on the wall: a plane fitted to the markers, and where the
    surface isn't one plane, the dense measurements."""

    def __init__(self, forward: Warp, inverse: Warp, cam_size, proj_size, rms_px: float = 0.0, points: int = 0,
                 dense: Dense | None = None):
        self.forward, self.inverse = forward, inverse
        self.cam_size = tuple(int(v) for v in cam_size)
        self.proj_size = tuple(int(v) for v in proj_size)
        self.rms_px = float(rms_px)       # camera pixels: how far the fitted points are from where they were seen
        self.points = int(points)
        self.dense = dense                # set when the surface isn't flat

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
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        out = self.forward(p)
        if self.dense is not None:
            d = self.dense.cam_to_proj(p)
            ok = np.isfinite(d[:, 0])
            out[ok] = d[ok]
        return out

    def proj_to_cam(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        out = self.inverse(p)
        if self.dense is not None:
            d = self.dense.proj_to_cam(p)
            ok = np.isfinite(d[:, 0])
            out[ok] = d[ok]
        return out

    def px_scale(self, cam_pt) -> float:
        """Projector pixels per camera pixel around a point (geometric mean of the two axes)."""
        c = np.asarray(cam_pt, np.float64).reshape(2)
        cw, ch = self.cam_size
        k = 4.0 if self.dense is None else 10.0     # measured cells are coarser than a fitted plane
        e = k / cw, k / ch
        p = self.cam_to_proj(np.array([c, c + (e[0], 0), c + (0, e[1])]))
        pw, ph = self.proj_size
        dx = np.hypot(*((p[1] - p[0]) * (pw, ph))) / k
        dy = np.hypot(*((p[2] - p[0]) * (pw, ph))) / k
        return float(np.sqrt(max(dx * dy, 1e-9)))

    def frame_in_camera(self, n: int = 16) -> np.ndarray:
        """The projector's frame outline as the camera sees it (closed polygon, camera coords)."""
        t = np.linspace(0, 1, n, endpoint=False)
        edge = np.concatenate([np.c_[t, 0 * t], np.c_[0 * t + 1, t], np.c_[1 - t, 0 * t + 1], np.c_[0 * t, 1 - t]])
        return self.proj_to_cam(edge)

    def to_json(self) -> dict:
        out = {"forward": self.forward.to_json(), "inverse": self.inverse.to_json(), "cam_size": list(self.cam_size),
               "proj_size": list(self.proj_size), "rms_px": self.rms_px, "points": self.points}
        if self.dense is not None:
            out["dense"] = self.dense.to_json()
        return out

    @classmethod
    def from_json(cls, d: dict) -> "Mapping":
        return cls(Warp.from_json(d["forward"]), Warp.from_json(d["inverse"]), d["cam_size"], d["proj_size"],
                   d.get("rms_px", 0.0), d.get("points", 0), Dense.from_json(d["dense"]) if d.get("dense") else None)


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
