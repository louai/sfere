"""Camera / video-file capture thread with V4L2 controls (PLAN.md §1.4, §3).

V4L2 controls are applied at start and the previous values restored on stop, so
sfere leaves the webcam as it found it.
"""
from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

# Order matters: an automatic mode must be off before its manual value can be set.
CONTROL_ORDER = [
    "auto_exposure", "exposure_dynamic_framerate", "exposure_time_absolute", "gain",
    "white_balance_automatic", "white_balance_temperature",
    "focus_automatic_continuous", "focus_absolute", "power_line_frequency",
    "zoom_absolute", "pan_absolute", "tilt_absolute",
]


def _video_index(p: Path) -> int:
    return int(p.name[5:]) if p.name[5:].isdigit() else 1 << 30


def list_cameras() -> list[dict]:
    """The webcams connected: one entry per camera (its capture node; not sfere's own virtual camera
    or a camera's metadata node). path: a name that survives replugging (/dev/v4l/by-id/...) when
    there is one; device: /dev/videoN now; name: what the camera calls itself."""
    by_id: dict[str, str] = {}
    d = Path("/dev/v4l/by-id")
    if d.is_dir():
        for link in sorted(d.iterdir()):
            by_id.setdefault(os.path.realpath(link), str(link))
    out = []
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=_video_index):
        try:
            if (node / "index").read_text().strip() != "0":
                continue
            if "/virtual/" in os.path.realpath(node / "device"):       # v4l2loopback: sfere's own output
                continue
            name = (node / "name").read_text().strip()
        except OSError:
            continue
        dev = f"/dev/{node.name}"
        out.append({"path": by_id.get(dev, dev), "device": dev, "name": name.split(": ")[0]})
    return out


def same_device(a: str, b: str) -> bool:
    return os.path.realpath(a) == os.path.realpath(b)


def camera_name(device: str) -> str:
    for c in list_cameras():
        if same_device(c["path"], device):
            return c["name"]
    return device


def pick_device(wanted: str) -> tuple[str, str]:
    """The webcam to open: the one in the settings if it's connected, else the first one that is
    (another webcam plugged in instead). Returns (device, a note saying so, or "")."""
    if wanted.isdigit() or Path(wanted).exists():
        return wanted, ""
    cams = list_cameras()
    if cams:
        return cams[0]["path"], f"{wanted} isn't connected: using {cams[0]['name']}"
    return wanted, ""


def camera_modes(device: str) -> list[tuple[int, int, float]]:
    """(width, height, fps) the camera sends as MJPG (or, without MJPG, any format), largest first."""
    try:
        out = subprocess.run(["v4l2-ctl", "-d", device, "--list-formats-ext"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    modes: dict[str, set] = {}
    fmt = size = None
    for line in out.splitlines():
        m = re.search(r"\[\d+\]: '(\w+)'", line)
        if m:
            fmt = m.group(1)
            continue
        m = re.search(r"Size: Discrete (\d+)x(\d+)", line)
        if m:
            size = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.search(r"\(([\d.]+) fps\)", line)
        if m and fmt and size:
            modes.setdefault(fmt, set()).add((*size, round(float(m.group(1)), 2)))
    pick = modes.get("MJPG") or next(iter(modes.values()), set())
    return sorted(pick, key=lambda m: (-m[0] * m[1], -m[2]))


class V4L2Controls:
    def __init__(self, device: str):
        self.device = device
        self._tool = bool(shutil.which("v4l2-ctl"))
        self._saved: dict[str, int] = {}
        self._ranges: dict[str, tuple[int, int]] = {}

    @property
    def available(self) -> bool:
        """Asked each time: a webcam plugged in after sfere started (or back after unplugging) has
        its controls too."""
        return self._tool and Path(self.device).exists()

    def _run(self, *args: str) -> str:
        r = subprocess.run(["v4l2-ctl", "-d", self.device, *args], capture_output=True, text=True, timeout=5)
        return r.stdout

    def get(self, names: list[str]) -> dict[str, int]:
        if not self.available:
            return {}
        out = {}
        for line in self._run(f"--get-ctrl={','.join(names)}").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    out[k.strip()] = int(v.strip())
                except ValueError:
                    pass
        return out

    def ranges(self) -> dict[str, tuple[int, int]]:
        if self._ranges or not self.available:
            return dict(self._ranges)
        out = {}
        for line in self._run("--list-ctrls").splitlines():
            parts = line.split()
            if len(parts) > 1 and "min=" in line:
                kv = dict(p.split("=", 1) for p in parts if "=" in p)
                try:
                    out[parts[0]] = (int(kv["min"]), int(kv["max"]))
                except (KeyError, ValueError):
                    pass
        self._ranges = out
        return dict(out)

    def set(self, values: dict[str, int]) -> None:
        if not self.available or not values:
            return
        if not self._saved:
            self._saved = self.get(CONTROL_ORDER)
            atexit.register(self.restore)
        ranges = self.ranges()
        for name in CONTROL_ORDER:
            if name in values and values[name] is not None:
                v = int(values[name])
                if name in ranges:          # another camera's values: exposure and gain fit to this one's
                    lo, hi = ranges[name]   # range, the rest left alone when out of it
                    if name in ("exposure_time_absolute", "gain"):
                        v = min(max(v, lo), hi)
                    elif not lo <= v <= hi:
                        continue
                self._run(f"--set-ctrl={name}={v}")

    def restore(self) -> None:
        if self._saved:
            saved, self._saved = self._saved, {}
            for name in CONTROL_ORDER:
                if name in saved:
                    self._run(f"--set-ctrl={name}={saved[name]}")


def camera_controls_from_settings(cam: dict) -> dict[str, int]:
    v = {"auto_exposure": 1}  # manual exposure
    if cam.get("exposure") is not None:
        v["exposure_time_absolute"] = cam["exposure"]
    if cam.get("gain") is not None:
        v["gain"] = cam["gain"]
    if cam.get("steady_framerate", True):
        v["exposure_dynamic_framerate"] = 0
    if cam.get("lock_white_balance", True):
        v["white_balance_automatic"] = 0
    if cam.get("lock_focus", True):
        v["focus_automatic_continuous"] = 0
        if cam.get("focus") is not None:
            v["focus_absolute"] = cam["focus"]
    for key, ctrl in (("hw_zoom", "zoom_absolute"), ("hw_pan", "pan_absolute"), ("hw_tilt", "tilt_absolute")):
        if cam.get(key) is not None:          # the camera's own zoom: changes what it sees
            v[ctrl] = cam[key]
    return v


def zoom_window(cam: dict) -> tuple[float, float, float, float]:
    """The digital zoom (settings camera.zoom, camera.zoom_center) as a window in frame coordinates,
    the camera's shape, kept inside the frame."""
    z = max(1.0, float(cam.get("zoom") or 1.0))
    cx, cy = cam.get("zoom_center") or (0.5, 0.5)
    h = w = 1.0 / z
    x0 = min(max(float(cx) - w / 2, 0.0), 1.0 - w)
    y0 = min(max(float(cy) - h / 2, 0.0), 1.0 - h)
    return (x0, y0, x0 + w, y0 + h)


class CaptureThread:
    """Reads frames from a webcam or a video file and hands each to `on_frame(frame, t)`.

    For a file, frames are paced to real time using their timestamps and the file loops.
    `t` is time.monotonic() at capture, the same clock the renderer uses.
    """

    def __init__(self, source: str, on_frame: Callable[[np.ndarray, float], None],
                 width: int = 1280, height: int = 720, fps: int = 30, loop: bool = True):
        self.source = source
        self.on_frame = on_frame
        self.size = (width, height)
        self.fps_req = fps
        self.loop = loop
        self.is_file = not source.startswith("/dev/") and not source.isdigit()
        # a webcam whose device is gone: find(): another to open instead, or None
        self.find: Callable[[], str | None] | None = None
        self.fps = 0.0
        self.status = "starting"
        self.frame_count = 0
        self.on_loop: Callable[[], None] | None = None
        self.on_open: Callable[[], None] | None = None   # the device (re)opened: a webcam plugged back in
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def _open(self):
        if self.is_file:
            return cv2.VideoCapture(self.source)
        cap = cv2.VideoCapture(int(self.source) if self.source.isdigit() else self.source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps_req)
        # two buffers: with one, the driver has nowhere to put the next frame while this one is read,
        # and a fast camera loses every other frame (an ELP at 90 fps came in at 45)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap

    def _run(self):
        times: list[float] = []
        while not self._stop.is_set():
            if not self.is_file and self.find and not Path(self.source).exists():
                other = self.find()
                if other:
                    self.source = other
            cap = self._open()
            if not cap.isOpened():
                self.status = f"cannot open {self.source}"
                self._stop.wait(2.0)
                continue
            self.status = "running"
            if self.on_open:
                self.on_open()
            start_wall, start_pos = time.monotonic(), None
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if self.is_file and self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        start_wall, start_pos = time.monotonic(), None
                        if self.on_loop:
                            self.on_loop()
                        continue
                    self.status = "ended" if self.is_file else "lost camera"
                    break
                if self.is_file:  # pace to the file's own timestamps
                    pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if start_pos is None:
                        start_pos = pos
                    due = start_wall + (pos - start_pos)
                    wait = due - time.monotonic()
                    if wait > 0:
                        self._stop.wait(wait)
                t = time.monotonic()
                times.append(t)
                times = times[-30:]
                if len(times) > 1:
                    self.fps = (len(times) - 1) / (times[-1] - times[0])
                self.frame_count += 1
                try:
                    self.on_frame(frame, t)
                except Exception as e:  # never let a tracking bug kill capture
                    self.status = f"frame error: {e}"
            cap.release()
            if self.is_file and not self.loop:
                return
            self._stop.wait(1.0)
