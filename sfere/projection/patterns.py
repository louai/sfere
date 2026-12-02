"""What the projector shows during the automatic setup, and how the camera reads it back.

Marker grids (ArUco) give camera <-> projector point pairs; each marker is found on its own,
so the performer, the ball or a table in front of the wall only hide the markers behind them.
The color chart shows how the camera sees projected colors: a DLP projector's color wheel
turns some colors into stripes of its primaries at short exposures, so every patch is sampled
pixel by pixel, in several frames and at several heights of the image.
"""
from __future__ import annotations

import colorsys

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_4X4_250

# marker grids shown one after another: columns, rows, offset (in cells)
GRIDS = [(8, 5, (0.0, 0.0)), (8, 5, (0.5, 0.5)), (12, 7, (0.0, 0.0))]

# the color chart: hues every 10 degrees at three saturations and two brightnesses
CHART_HUES = 36
CHART_LEVELS = [(1.0, 1.0), (0.6, 1.0), (0.3, 1.0), (1.0, 0.6), (0.6, 0.6), (0.3, 0.6)]
CHART_COLS, CHART_ROWS = 18, 12
CHART_SHIFTS = 3          # the chart is shown this many times, each color at another height


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(DICTIONARY)


def marker_grid(size: tuple[int, int], cols: int, rows: int, offset=(0.0, 0.0), fill: float = 0.62,
                first_id: int = 0):
    """Black markers on white. Returns the image (rows top first) and {id: 4 corners} in
    projector coordinates (x right, y down, 0..1), corners in ArUco order (TL, TR, BR, BL).
    Each grid of the setup has its own ids, so a late camera frame still showing the grid
    before can't be mistaken for this one."""
    w, h = size
    img = np.full((h, w), 255, np.uint8)
    cw, ch = w / cols, h / rows
    side = int(min(cw, ch) * fill)
    d = _dictionary()
    corners, k = {}, first_id
    for r in range(rows):
        for c in range(cols):
            cx, cy = (c + 0.5 + offset[0]) * cw, (r + 0.5 + offset[1]) * ch
            x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
            if x0 < 2 or y0 < 2 or x0 + side > w - 2 or y0 + side > h - 2:
                continue
            img[y0:y0 + side, x0:x0 + side] = cv2.aruco.generateImageMarker(d, k, side)
            corners[k] = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]],
                                  np.float64) / (w, h)
            k += 1
    return img, corners


class MarkerReader:
    def __init__(self):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(_dictionary(), p)

    def read(self, frame_bgr: np.ndarray) -> dict[int, np.ndarray]:
        """{marker id: 4 corners in camera coordinates (x right, y down, 0..1)}."""
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        found, ids, _ = self.detector.detectMarkers(gray)
        h, w = gray.shape[:2]
        if ids is None:
            return {}
        return {int(i): (c.reshape(4, 2).astype(np.float64) + 0.5) / (w, h) for c, i in zip(found, ids.ravel())}


def chart_colors() -> np.ndarray:
    """(n, 3) RGB of the chart's colors, and their (h, s, v) as (n, 3) — level by level."""
    rgb, hsv = [], []
    for s, v in CHART_LEVELS:
        for i in range(CHART_HUES):
            h = i / CHART_HUES
            rgb.append(colorsys.hsv_to_rgb(h, s, v))
            hsv.append((h, s, v))
    return np.array(rgb), np.array(hsv)


def color_chart(size: tuple[int, int], shift: int):
    """The chart as an RGB image (rows top first) and, per color, its patch (x0, y0, x1, y1) in
    projector coordinates. Each shift moves every color to another row."""
    w, h = size
    rgb, _ = chart_colors()
    img = np.zeros((h, w, 3), np.uint8)
    rects = [None] * len(rgb)
    step = CHART_ROWS // CHART_SHIFTS
    for r in range(CHART_ROWS):
        for c in range(CHART_COLS):
            i = ((r + step * shift) % CHART_ROWS) * CHART_COLS + c
            x0, x1 = int(round(c * w / CHART_COLS)), int(round((c + 1) * w / CHART_COLS))
            y0, y1 = int(round(r * h / CHART_ROWS)), int(round((r + 1) * h / CHART_ROWS))
            img[y0:y1, x0:x1] = np.round(np.asarray(rgb[i]) * 255)
            rects[i] = (x0 / w, y0 / h, x1 / w, y1 / h)
    return img, rects


def sample_patches(frame_hsv: np.ndarray, rects, proj_to_cam, keep: float = 0.4, per_patch: int = 60,
                   rng=None) -> list[np.ndarray]:
    """Camera HSV pixels (OpenCV units) from the middle `keep` of each patch: one array per patch."""
    rng = rng or np.random.default_rng(0)
    h, w = frame_hsv.shape[:2]
    out = []
    for x0, y0, x1, y1 in rects:
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * keep / 2, (y1 - y0) * keep / 2
        quad = proj_to_cam(np.array([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]]))
        poly = np.round(quad * (w, h) - 0.5).astype(np.int32)
        bx0, by0 = np.clip(poly.min(0), 0, (w - 1, h - 1))
        bx1, by1 = np.clip(poly.max(0) + 1, 0, (w, h))
        if bx1 - bx0 < 2 or by1 - by0 < 2:
            out.append(np.zeros((0, 3), np.uint8))
            continue
        m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillPoly(m, [poly - (bx0, by0)], 1)
        px = frame_hsv[by0:by1, bx0:bx1][m > 0]
        if len(px) > per_patch:
            px = px[rng.choice(len(px), per_patch, replace=False)]
        out.append(px)
    return out


def test_card(size: tuple[int, int]) -> np.ndarray:
    """A grid with a cross through the middle and a frame, for checking the corner pin (RGB, rows top first)."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    step = max(8, w // 16)
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h - 1), (90, 90, 90), max(1, w // 960))
    for y in range(h // 2 % step, h, step):
        cv2.line(img, (0, y), (w - 1, y), (90, 90, 90), max(1, w // 960))
    t = max(2, w // 320)
    cv2.rectangle(img, (t // 2, t // 2), (w - 1 - t // 2, h - 1 - t // 2), (255, 255, 255), t)
    cv2.line(img, (w // 2, 0), (w // 2, h - 1), (255, 255, 255), t)
    cv2.line(img, (0, h // 2), (w - 1, h // 2), (255, 255, 255), t)
    cv2.circle(img, (w // 2, h // 2), h // 3, (255, 255, 255), t)
    for i, (x, y) in enumerate(((0.06, 0.08), (0.94, 0.08), (0.94, 0.92), (0.06, 0.92))):
        cv2.putText(img, "1234"[i], (int(x * w) - h // 40, int(y * h) + h // 40), cv2.FONT_HERSHEY_SIMPLEX,
                    h / 360, (255, 255, 255), t)
    return img


# --------------------------------------------------------------------------- structured light (Gray code)
GRAY_CELL = 8             # projector pixels per code step (of the pattern image): finer than the camera resolves


def gray_bits(n: int) -> int:
    return max(1, int(np.ceil(np.log2(max(n, 2)))))


def gray_patterns(size: tuple[int, int], cell: int = GRAY_CELL):
    """Stripe patterns coding each projector column, then each row, in Gray code (neighbouring cells
    differ in one bit), each followed by its inverse. Yields (axis, bit, image, inverse), images grey,
    rows top first, coarsest bit first."""
    w, h = size
    for axis, n_px in (("x", w), ("y", h)):
        cells = np.arange(n_px) // cell
        code = cells ^ (cells >> 1)
        for b in reversed(range(gray_bits(int(cells.max()) + 1))):
            line = (((code >> b) & 1) * 255).astype(np.uint8)
            img = np.tile(line[None, :], (h, 1)) if axis == "x" else np.tile(line[:, None], (1, w))
            yield axis, b, np.ascontiguousarray(img), np.ascontiguousarray(255 - img)


class GrayDecoder:
    """Collects the camera's view of each pattern and its inverse; decode() gives, per camera pixel,
    the projector cell it sees (or -1 where it can't tell: shadow, off the projection, too dim)."""

    def __init__(self, size: tuple[int, int], cell: int = GRAY_CELL, min_contrast: float = 6.0):
        self.size, self.cell, self.min_contrast = size, cell, min_contrast
        self.n = {"x": (size[0] - 1) // cell + 1, "y": (size[1] - 1) // cell + 1}
        self.bits = {"x": {}, "y": {}}
        self.weak = None

    def add(self, axis: str, bit: int, seen: np.ndarray, seen_inverse: np.ndarray) -> None:
        g = (seen.astype(np.float32) if seen.ndim == 2 else cv2.cvtColor(seen, cv2.COLOR_BGR2GRAY).astype(np.float32))
        gi = (seen_inverse.astype(np.float32) if seen_inverse.ndim == 2
              else cv2.cvtColor(seen_inverse, cv2.COLOR_BGR2GRAY).astype(np.float32))
        d = g - gi
        self.bits[axis][bit] = d > 0
        weak = np.abs(d) < self.min_contrast
        self.weak = weak if self.weak is None else (self.weak | weak)

    def decode(self) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for axis in ("x", "y"):
            bits = self.bits[axis]
            nb = gray_bits(self.n[axis])
            g = np.zeros(self.weak.shape, np.int32)
            for b in range(nb):
                g |= bits[b].astype(np.int32) << b
            v = g.copy()                     # Gray -> binary
            shift = 1
            while shift < nb:
                v ^= v >> shift
                shift <<= 1
            v[(v >= self.n[axis]) | self.weak] = -1
            out.append(v)
        col, row = out
        bad = (col < 0) | (row < 0)
        col[bad], row[bad] = -1, -1
        return col, row


def correspondences(col: np.ndarray, row: np.ndarray, size: tuple[int, int], cell: int = GRAY_CELL, min_px: int = 2):
    """Projector cells and where the camera saw each (the mean of its camera pixels), as pairs:
    (camera xy, projector xy) in 0..1, plus each cell's (column, row)."""
    h, w = col.shape
    ok = col >= 0
    nx = (size[0] - 1) // cell + 1
    key = (row[ok] * nx + col[ok]).astype(np.int64)
    ys, xs = np.nonzero(ok)
    counts = np.bincount(key)
    sx = np.bincount(key, xs + 0.5)
    sy = np.bincount(key, ys + 0.5)
    keep = np.flatnonzero(counts >= min_px)
    cam = np.c_[sx[keep] / counts[keep] / w, sy[keep] / counts[keep] / h]
    cc, rr = keep % nx, keep // nx
    proj = np.c_[np.minimum((cc + 0.5) * cell, size[0]) / size[0], np.minimum((rr + 0.5) * cell, size[1]) / size[1]]
    return cam, proj, np.c_[cc, rr]
