"""Wires capture -> tracker -> filter, and audio, into one object the renderer reads."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .audio.sources import AudioEngine, DEFAULT_MONITOR
from .ballfilter import BallFilter, BallState
from .camera import (CaptureThread, V4L2Controls, camera_controls_from_settings, pick_device, same_device,
                     zoom_window)
from .tracker import Tracker, TrackerConfig


class Engine:
    def __init__(self, settings: dict, video: str | None = None, audio_file: str | None = None,
                 audio_sources: list[str] | None = None, play_audio: bool = True):
        self.settings = settings
        cam = settings["camera"]
        self.tracker = Tracker(TrackerConfig.from_settings(settings["tracking"]))
        self.filter = BallFilter()
        self.mirror = bool(cam.get("mirror", True)) and video is None
        self.preview = None            # latest downscaled frame (BGR, 320x180)
        self.preview_mask = None
        self.last_full_frame = None
        self.recording = None          # a Recording that wants camera frames, or None
        self.motion = None             # MotionTempo fed with the ball's velocity, if set
        self.frame_hook = None         # also gets every frame (projection setup), on the camera thread
        self._lock = threading.Lock()
        self.controls = None
        self.camera_note = ""          # the webcam opened isn't the one in the settings, and why
        self.bounce_active = False     # bouncing ball mode: the movement's tempo comes from that ball
        self._reapply_at = None            # frame count at which to set the camera controls again
        self.video = video                 # the file playing instead of the webcam, or None
        self.audio_file = audio_file
        self.play_audio = play_audio
        self._live_sources = audio_sources  # live audio as started (None: the saved sources)

        self.audio = AudioEngine(settings["audio"].get("latency_ms", 0.0))
        self.capture = None
        self._start_capture(video)
        if audio_file:
            self.audio.play_file(audio_file, play_audio=play_audio)
        else:
            self._enable_live_audio()

    def _start_capture(self, video: str | None):
        cam = self.settings["camera"]
        device = cam["device"]
        if video is None:
            device, self.camera_note = pick_device(cam["device"])
            self._use_controls(device)
        # The C920 picks its own exposure when the stream starts, whatever was set before it:
        # set the controls again once frames arrive.
        self._reapply_at = None
        self.capture = CaptureThread(video or device, self._on_frame, cam["width"], cam["height"], cam["fps"])
        self.capture.on_loop = self._on_loop
        if video is None:
            # also when a webcam unplugged mid-show comes back: it returns with its own defaults;
            # if it doesn't come back but another webcam is plugged in, that one is used
            self.capture.on_open = self._on_open
            self.capture.find = lambda: pick_device(cam["device"])[0]
        self.capture.start()

    def _use_controls(self, device: str) -> None:
        """The webcam controls (exposure, gain...) for this device, the settings applied to it."""
        if self.controls is not None and same_device(self.controls.device, device):
            return
        if self.controls is not None:
            self.controls.restore()
        self.controls = V4L2Controls(device)
        self.controls.set(camera_controls_from_settings(self.settings["camera"]))

    def _on_open(self):
        """Camera thread: the device opened (at start, plugged back in, or another found)."""
        cam = self.settings["camera"]
        if not same_device(self.capture.source, cam["device"]):
            self.camera_note = f"{cam['device']} isn't connected: using {self.capture.source}"
        elif self.camera_note:
            self.camera_note = ""
        if self.controls is None or not same_device(self.controls.device, self.capture.source):
            if self.controls is not None:
                self.controls.restore()
            self.controls = V4L2Controls(self.capture.source)
        self._reapply_at = self.capture.frame_count + 3

    def set_camera(self, device: str, mode: tuple | None = None) -> None:
        """Switch to another webcam (and/or another of its modes: width, height, fps), saved in the
        settings. The camera's own zoom, pan, tilt and focus belong to the old one and are dropped."""
        cam = self.settings["camera"]
        if not same_device(device, self.capture.source if self.video is None else cam["device"]):
            for key in ("hw_zoom", "hw_pan", "hw_tilt", "focus"):
                cam[key] = None
        cam["device"] = device
        if mode:
            cam["width"], cam["height"], cam["fps"] = int(mode[0]), int(mode[1]), int(round(mode[2]))
        if self.video is not None:
            self.set_source(None)
            return
        self.capture.stop()
        with self._lock:
            self.filter = BallFilter()
        self.preview = self.preview_mask = self.last_full_frame = None
        self._start_capture(None)

    def _enable_live_audio(self):
        gains = self.settings["audio"].get("gains", {})
        ids = self._live_sources if self._live_sources is not None \
            else self.settings["audio"].get("sources", [DEFAULT_MONITOR])
        for sid in ids:
            self.audio.enable(sid, gains.get(sid, 1.0), kind="system" if "monitor" in sid.lower() else "input")

    def set_source(self, video: str | None, audio_file: str | None = None) -> None:
        """Switch the input while running: a video file (with its music, if given) or, with
        video=None, the webcam and the live audio sources."""
        self.capture.stop()
        if self.video is None and video is not None and self.controls:
            self.controls.restore()           # the webcam goes back to how it was
            self.controls = None
        # a recording's music replaces the live audio; otherwise the live audio plays
        for sid, src in list(self.audio.sources.items()):
            if src.kind == "file" or audio_file:
                self.audio.disable(sid)
        if audio_file:
            self.audio.play_file(audio_file, play_audio=self.play_audio)
        elif not self.audio.sources:
            self._enable_live_audio()
        self.video, self.audio_file = video, audio_file
        self.mirror = bool(self.settings["camera"].get("mirror", True)) and video is None
        with self._lock:
            self.filter = BallFilter()
        self.preview = self.preview_mask = self.last_full_frame = None
        self._start_capture(video)

    def _on_loop(self):
        with self._lock:
            self.filter = BallFilter()

    def _on_frame(self, frame: np.ndarray, t: float):
        if self._reapply_at is not None and self.capture.frame_count >= self._reapply_at and self.controls:
            self._reapply_at = None
            values = camera_controls_from_settings(self.settings["camera"])
            threading.Thread(target=self.controls.set, args=(values,), name="camera:controls", daemon=True).start()
        with self._lock:
            filt = self.filter
        cam = self.settings["camera"]
        self.tracker.window = zoom_window(cam)
        crop = cam.get("crop") or None
        self.tracker.crop = tuple(crop) if crop and len(crop) == 4 else None
        predicted = filt.prediction()
        if predicted is not None and self.tracker.projection:
            predicted = filt.predict(t)[:2]      # where the ball is in this frame, not at the last one
        obs = self.tracker.process(frame, t, predicted, filt.gate())
        filt.update(obs, t)
        if self.motion is not None and not self.bounce_active:    # the movement's tempo (DJ set)
            self.motion.feed(t, float(filt.x[2]), float(filt.x[3]), 1.0 if obs is not None else 0.0)
        self.preview = self.tracker.small
        self.preview_mask = self.tracker.mask
        self.last_full_frame = frame
        hook = self.frame_hook
        if hook is not None:
            hook(frame, t)
        rec = self.recording
        if rec is not None:            # as the Camera tab shows it, so a replay looks the same
            rec.push_camera(frame[:, ::-1] if self.mirror else frame, t)

    def ball(self, t: float | None = None, raw: bool = False, lead: float = 0.0) -> BallState:
        """The ball for rendering at t, mirrored like the camera view unless raw (camera
        coordinates, for projection). With a lead, predicted that far ahead (BallFilter.state_at)."""
        with self._lock:
            filt = self.filter
        st = filt.state_at(time.monotonic() if t is None else t, lead)
        if self.mirror and not raw:
            st.x, st.x_now = 1.0 - st.x, 1.0 - st.x_now
            st.vx = -st.vx
        return st

    def predict(self, t: float) -> tuple[float, float]:
        """Where the ball will be at t, in camera coordinates (not mirrored)."""
        with self._lock:
            filt = self.filter
        x, y, _, _ = filt.predict(t)
        return x, y

    def tracked_spot(self):
        """The frame the tracker read last (downscaled) and where the ball was in it, from the
        tracker's own mask, so a moving ball is sampled where it really was; None if not tracking."""
        small, mask = self.tracker.small, self.tracker.mask
        if self.filter.state != "tracking" or small is None or mask is None or mask.shape != small.shape[:2]:
            return None
        n, _, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
        if n < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        h, w = mask.shape
        return small.copy(), (cents[i][0] + 0.5) / w, (cents[i][1] + 0.5) / h

    def view_to_frame(self, x: float, y: float) -> tuple[float, float]:
        """A point in the camera preview (the zoom window, mirrored if mirroring) -> frame coordinates."""
        if self.mirror:
            x = 1.0 - x
        fx, fy = self.tracker.to_frame(x, y)
        return float(fx), float(fy)

    def frame_to_view(self, x, y):
        vx, vy = self.tracker.to_view(x, y)
        return (1.0 - vx if self.mirror else vx), vy

    def calibrate_at(self, x: float, y: float) -> dict:
        """Click-to-calibrate in preview coordinates (as displayed: zoomed, mirrored if mirroring)."""
        if self.last_full_frame is None:
            return {}
        return self.tracker.sample_color(self.last_full_frame, *self.view_to_frame(x, y))

    def close(self):
        self.capture.stop()
        self.audio.close()
        if self.controls:
            self.controls.restore()
