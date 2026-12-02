"""The camera's lens: how it bends straight lines.

A webcam's wide lens bows straight lines outward toward the edges of the picture (barrel
distortion). The wall mapping doesn't mind: it follows what the camera measured. But working in
3D (rig.py) and making a picture for the camera's eye (pov.py) need the camera as a pinhole, whose
straight lines stay straight.

The model is one number, the division model in camera pixels around the image's center:

    straight = center + (seen - center) / (1 + k |seen - center|^2)

told to people as `corner_pct`: how far the picture's corner moves when straightened (positive
for barrel distortion, the usual webcam kind).

It's measured from the setup itself: on a flat face of the wall (the faces find_surfaces found),
the projector's grid lands in a pinhole camera through one homography, so whatever bends the
measured grid away from the best homography, face by face, is the lens. Each setup is measured
on its own, since a zoom changes how much of the lens the picture spans.
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_PCT = 30.0           # corner shifts beyond this aren't a webcam lens
MIN_FACE_POINTS = 150
SIGNIFICANT = 0.85       # a lens is taken as bending only if straightening it fits the faces this much better


def k_from_pct(pct: float, cam_size) -> float:
    R2 = (cam_size[0] / 2) ** 2 + (cam_size[1] / 2) ** 2
    return (1.0 / (1.0 + pct / 100.0) - 1.0) / R2


def pct_from_k(k: float, cam_size) -> float:
    R2 = (cam_size[0] / 2) ** 2 + (cam_size[1] / 2) ** 2
    return (1.0 / (1.0 + k * R2) - 1.0) * 100.0


def straighten(px, k: float, cam_size) -> np.ndarray:
    """Camera pixels as seen -> where a pinhole camera would have seen them."""
    px = np.asarray(px, np.float64).reshape(-1, 2)
    if not k:
        return px
    c = np.array(cam_size, np.float64) / 2
    d = px - c
    return c + d / (1.0 + k * (d ** 2).sum(1, keepdims=True))


def bend(px, k: float, cam_size) -> np.ndarray:
    """The inverse: pinhole pixels -> where the lens shows them."""
    px = np.asarray(px, np.float64).reshape(-1, 2)
    if not k:
        return px
    c = np.array(cam_size, np.float64) / 2
    u = px - c
    ru = np.sqrt((u ** 2).sum(1, keepdims=True))
    with np.errstate(all="ignore"):
        disc = np.maximum(1.0 - 4.0 * k * ru ** 2, 0.0)
        rd = np.where(ru > 1e-9, (1.0 - np.sqrt(disc)) / (2.0 * k * np.where(ru > 1e-9, ru, 1.0)), 0.0)
        scale = np.where(ru > 1e-9, rd / np.where(ru > 1e-9, ru, 1.0), 1.0)
    return c + u * scale


def maps(k: float, cam_size, size=None):
    """cv2.remap maps showing the camera's picture straightened (same center), for a copy of the
    picture `size` pixels big (the camera's own by default)."""
    w, h = size or cam_size
    sx, sy = cam_size[0] / w, cam_size[1] / h
    x, y = np.meshgrid((np.arange(w) + 0.5) * sx, (np.arange(h) + 0.5) * sy)
    src = bend(np.c_[x.ravel(), y.ravel()], k, cam_size) / (sx, sy) - 0.5
    return src[:, 0].reshape(h, w).astype(np.float32), src[:, 1].reshape(h, w).astype(np.float32)


def _faces(cells: np.ndarray, labels: np.ndarray | None):
    """Each measured pair's face (0 = none)."""
    if labels is None:
        return np.zeros(len(cells), int)
    gh, gw = labels.shape
    ok = (cells[:, 0] < gw) & (cells[:, 1] < gh)
    face = np.zeros(len(cells), int)
    face[ok] = labels[cells[ok, 1], cells[ok, 0]]
    return np.maximum(face, 0)


def _cost(k: float, groups, cam_size) -> float:
    """Mean squared distance (camera px) from the best homography of each face, the worst 10 %
    of points left out."""
    total, n = 0.0, 0
    for proj, cam in groups:
        u = straighten(cam, k, cam_size)
        H, _ = cv2.findHomography(proj, u, 0)
        if H is None:
            continue
        e = ((cv2.perspectiveTransform(proj[None], H)[0] - u) ** 2).sum(1)
        keep = e <= np.percentile(e, 90)
        H, _ = cv2.findHomography(proj[keep], u[keep], 0)
        e = ((cv2.perspectiveTransform(proj[None], H)[0] - u) ** 2).sum(1)
        e = np.sort(e)[:int(len(e) * 0.9)]
        total, n = total + e.sum(), n + len(e)
    return total / max(n, 1)


def measure(cam: np.ndarray, proj: np.ndarray, cells: np.ndarray, labels: np.ndarray | None, cam_size) -> dict | None:
    """The lens from one setup's stripe pairs (camera and projector points in 0..1, cells) on the
    flat faces in `labels`. None if there's no flat face big enough."""
    face = _faces(cells, labels)
    groups = []
    for f in np.unique(face[face > 0]):
        m = face == f
        if m.sum() >= MIN_FACE_POINTS:
            groups.append(((proj[m] * 1000).astype(np.float64), cam[m] * cam_size))
    # the faces must reach out from the middle of the picture, where the lens bends most
    if not groups:
        return None
    reach = max(np.sqrt((((c - np.array(cam_size) / 2) / (np.array(cam_size) / 2)) ** 2).sum(1)).max()
                for _, c in groups)
    if reach < 0.35:
        return None
    lo, hi = -MAX_PCT, MAX_PCT
    best = min(np.arange(lo, hi + 0.1, 2.5), key=lambda p: _cost(k_from_pct(p, cam_size), groups, cam_size))
    lo, hi = best - 2.5, best + 2.5
    for _ in range(18):                                  # golden section
        a, b = hi - 0.618 * (hi - lo), lo + 0.618 * (hi - lo)
        if _cost(k_from_pct(a, cam_size), groups, cam_size) < _cost(k_from_pct(b, cam_size), groups, cam_size):
            hi = b
        else:
            lo = a
    pct = (lo + hi) / 2
    before = np.sqrt(_cost(0.0, groups, cam_size))
    after = np.sqrt(_cost(k_from_pct(pct, cam_size), groups, cam_size))
    # below that, what's left is the measurements' own noise (or the projector's lens): call it straight
    bends = after < SIGNIFICANT * before
    return {"corner_pct": round(float(pct), 2) if bends else 0.0, "fitted_pct": round(float(pct), 2),
            "bends": bool(bends), "faces": len(groups), "reach": round(float(reach), 2),
            "rms_px_before": round(float(before), 3), "rms_px_after": round(float(after), 3)}
