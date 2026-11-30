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
