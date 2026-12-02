"""Whose eyes the picture is made for.

Mapped on a corner or anything not flat, a picture can only look undistorted from one place.
  - "projector": the picture as the projector shows it (straight lines stay straight for the
    projector's eye; seen from elsewhere they bend at a corner);
  - "camera": made for the camera's eye, through the setup's measurements alone;
  - "custom": made for an eye anywhere in the room (the audience), through the wall in 3D, which
    needs the camera apart from the projector (rig.py).

A view is a grid over the projector's frame: for each point, where it lands in the picture as
that eye sees it (0..1, x right, y down) and whether it's on the measured wall. The output samples
it (output.py), so the corner pin works in the view: a rectangle there looks like a rectangle from
that eye. The picture covers what the eye sees of the projection, keeping the picture's aspect.
"""
from __future__ import annotations

import numpy as np

from .lens import straighten

GRID = (192, 108)        # camera views: points across and down the projector's frame


def _fit(xy: np.ndarray, ok: np.ndarray, aspect: float) -> np.ndarray | None:
    """Coordinates on the eye's image plane -> 0..1 of a picture of this aspect (width / height)
    covering the lit part, centered."""
    if ok.sum() < 16:
        return None
    pts = xy[ok]
    lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
    w, h = hi - lo
    if w <= 0 or h <= 0:
        return None
    c = (lo + hi) / 2
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return (xy - c) / (w, h) + 0.5


def _grid(uv: np.ndarray | None, ok: np.ndarray, shape) -> np.ndarray | None:
    if uv is None:
        return None
    g = np.zeros((*shape, 3), np.float32)
    g[..., :2] = np.where(ok[:, None], uv, -1.0).reshape(*shape, 2)
    g[..., 2] = ok.reshape(shape)
    return g


def camera_view(mapping, labels, aspect: float, lens_k: float = 0.0) -> np.ndarray | None:
    """The picture made for the camera's eye: each projector point where the camera saw it, with
    the lens straightened (lens.py) so straight lines are straight for a pinhole at the camera."""
    gw, gh = GRID
    x, y = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
    p = np.c_[x.ravel(), y.ravel()]
    cam = mapping.proj_to_cam(p)
    ok = np.isfinite(cam).all(1)
    if labels is not None:          # only where the camera saw the projection land
        lh, lw = labels.shape
        seen = labels[np.clip((p[:, 1] * lh).astype(int), 0, lh - 1), np.clip((p[:, 0] * lw).astype(int), 0, lw - 1)]
        ok &= seen >= 0
    xy = straighten(np.nan_to_num(cam) * mapping.cam_size, lens_k, mapping.cam_size)     # square pixels
    return _grid(_fit(xy, ok, aspect), ok, (gh, gw))


def look(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Room -> eye rotation (rows: right, down, forward) for an eye looking at target, level."""
    f = np.asarray(target, np.float64) - eye
    f /= max(np.linalg.norm(f), 1e-9)
    # the room is x right, y up, z ahead (left-handed), so the crosses run this way round
    r = np.cross([0.0, 1.0, 0.0], f)
    if np.linalg.norm(r) < 1e-6:                          # straight up or down
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(r, f), f])


def eye_view(rig, eye, target, aspect: float) -> np.ndarray | None:
    """The picture made for an eye at `eye` looking at `target` (room coordinates, m)."""
    if rig.surface is None:
        return None
    sh, sw, _ = rig.surface.shape
    P = rig.to_room(rig.surface.reshape(-1, 3))
    ok = np.isfinite(P).all(1)
    E = np.asarray(eye, np.float64)
    Q = (np.nan_to_num(P) - E) @ look(E, target).T
    ok &= Q[:, 2] > 0.05                                  # in front of the eye
    xy = Q[:, :2] / np.where(Q[:, 2:3] > 0.05, Q[:, 2:3], 1.0)
    return _grid(_fit(xy, ok, aspect), ok, (sh, sw))


def wall_center(rig) -> np.ndarray:
    P = rig.to_room(rig.surface.reshape(-1, 3))
    P = P[np.isfinite(P).all(1)]
    return np.median(P, axis=0)


def sample(grid: np.ndarray, p) -> np.ndarray:
    """Projector points (0..1) -> picture points through the view, bilinear like the GPU's."""
    p = np.asarray(p, np.float64).reshape(-1, 2)
    gh, gw = grid.shape[:2]
    x = np.clip(p[:, 0] * gw - 0.5, 0, gw - 1.001)
    y = np.clip(p[:, 1] * gh - 0.5, 0, gh - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = grid[..., :2].astype(np.float64)
    return ((g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy)
            + (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy)


def inverse(grid: np.ndarray, v) -> np.ndarray:
    """Picture points -> the projector points that show them (the nearest grid point, then a step of
    Newton through the neighbouring cells); NaN off the measured wall."""
    v = np.asarray(v, np.float64).reshape(-1, 2)
    gh, gw = grid.shape[:2]
    ok = grid[..., 2].ravel() > 0.5
    uv = grid[..., :2].reshape(-1, 2).astype(np.float64)[ok]
    idx = np.flatnonzero(ok)
    if len(idx) == 0 or len(v) == 0:
        return np.full_like(v, np.nan)
    near = np.empty(len(v), int)
    dist = np.empty(len(v))
    for s in range(0, len(v), 64):
        d2 = ((v[s:s + 64, None, :] - uv[None]) ** 2).sum(-1)
        near[s:s + 64] = d2.argmin(1)
        dist[s:s + 64] = d2.min(1)
    k = idx[near]
    p = np.c_[(k % gw + 0.5) / gw, (k // gw + 0.5) / gh]
    d = 1.0 / np.array([gw, gh])
    jx = (sample(grid, p + (d[0], 0)) - sample(grid, p - (d[0], 0))) / (2 * d[0])
    jy = (sample(grid, p + (0, d[1])) - sample(grid, p - (0, d[1]))) / (2 * d[1])
    r = v - sample(grid, p)
    det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
    safe = np.abs(det) > 1e-9
    det = np.where(safe, det, 1.0)
    step = np.c_[(jy[:, 1] * r[:, 0] - jy[:, 0] * r[:, 1]) / det, (-jx[:, 1] * r[:, 0] + jx[:, 0] * r[:, 1]) / det]
    good = safe & np.all(np.abs(step) < 2 * d, axis=1)
    p[good] += step[good]
    # off the measured wall: the nearest point there shows something else
    miss = np.linalg.norm(sample(grid, p) - v, axis=1)
    p[(miss > 1.0 * np.linalg.norm(np.c_[jx[:, 0], jy[:, 1]] * d, axis=1) + 1e-4) | (dist > (4 / min(gw, gh)) ** 2)] = np.nan
    return p
