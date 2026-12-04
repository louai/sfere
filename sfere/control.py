"""Remote control of the running app (used by the MCP server in sfere/mcp.py).

A Unix socket at $XDG_RUNTIME_DIR/sfere/control.sock takes one JSON command per
connection and answers with one JSON reply. Commands run on the main thread, between
frames, through the same calls the control window's buttons use, so an agent sees and
changes exactly what the user does (and scenes are built in the right GL context).

Layers are numbered from 1 at the bottom of the stack, as in the Scenes tab.
"""
from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from pathlib import Path

import numpy as np

from .camera import camera_modes, list_cameras, same_device


def socket_path() -> Path:
    if os.environ.get("SFERE_CONTROL_SOCKET"):       # tests, or a second sfere
        return Path(os.environ["SFERE_CONTROL_SOCKET"])
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/sfere-{os.getuid()}"
    return Path(base) / "sfere" / "control.sock"


def send_control(msg: dict, timeout: float = 20.0) -> dict | None:
    """Send a command to the running sfere; its reply, or None if sfere isn't running."""
    path = socket_path()
    if not path.exists():
        return None
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    try:
        s.connect(str(path))
        s.sendall(json.dumps(msg).encode() + b"\n")
        chunks = []
        while True:
            b = s.recv(65536)
            if not b:
                break
            chunks.append(b)
    except OSError:
        return None
    finally:
        s.close()
    try:
        return json.loads(b"".join(chunks).decode() or "{}")
    except ValueError:
        return {"ok": False, "message": "unreadable reply"}


class ControlServer:
    """Accepts commands on a socket thread; poll() runs them on the main thread."""

    def __init__(self, app):
        self.app = app
        self.commands = Commands(app)
        self.path = socket_path()
        self.error = ""
        self._queue: queue.Queue = queue.Queue()
        self._sock = None
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self.path.exists():
                if send_control({"cmd": "ping"}, timeout=1.0) is not None:
                    self.error = "another sfere is running and has the control socket"
                    return
                self.path.unlink()
            self._sock = socket.socket(socket.AF_UNIX)
            self._sock.bind(str(self.path))
            os.chmod(self.path, 0o600)
            self._sock.listen(4)
        except OSError as e:
            self.error = f"control socket: {e}"
            self._sock = None
            return
        threading.Thread(target=self._accept, name="control", daemon=True).start()

    def _accept(self):
        while self._sock is not None:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        with conn:
            conn.settimeout(10)
            data = b""
            try:
                while not data.endswith(b"\n"):
                    b = conn.recv(65536)
                    if not b:
                        break
                    data += b
                msg = json.loads(data.decode() or "{}")
            except (OSError, ValueError) as e:
                reply = {"ok": False, "message": f"bad request: {e}"}
            else:
                if msg.get("cmd") == "ping":
                    reply = {"ok": True}
                else:
                    done = threading.Event()
                    box = {}
                    self._queue.put((msg, box, done))
                    if not done.wait(30):
                        box["reply"] = {"ok": False, "message": "sfere didn't answer in time (busy or stalled)"}
                    reply = box["reply"]
            try:
                conn.sendall(json.dumps(reply, default=_plain).encode())
            except OSError:
                pass

    def poll(self):
        """Run queued commands (main thread, between frames)."""
        while True:
            try:
                msg, box, done = self._queue.get_nowait()
            except queue.Empty:
                return
            box["reply"] = self.commands.run(msg)
            done.set()

    def close(self):
        sock, self._sock = self._sock, None
        if sock:
            sock.close()
            try:
                self.path.unlink()
            except OSError:
                pass


def _plain(v):
    if isinstance(v, (np.generic,)):
        return v.item()
    if isinstance(v, (tuple, set, np.ndarray)):
        return list(v)
    if isinstance(v, Path):
        return str(v)
    return str(v)


class CommandError(Exception):
    pass


class Commands:
    def __init__(self, app):
        self.app = app

    def run(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        fn = getattr(self, f"cmd_{cmd}", None)
        if fn is None:
            return {"ok": False, "message": f"Unknown command {cmd!r}"}
        try:
            out = fn(**{k: v for k, v in msg.items() if k != "cmd"})
        except CommandError as e:
            return {"ok": False, "message": str(e)}
        except TypeError as e:
            return {"ok": False, "message": f"bad arguments: {e}"}
        except Exception as e:  # report to the agent instead of losing the show
            return {"ok": False, "message": f"{type(e).__name__}: {e}"}
        out = out or {}
        out.setdefault("ok", True)
        return out

    # ------------------------------------------------------------------ helpers
    @property
    def scenes(self):
        return self.app.scenes

    def _scene_index(self, scene) -> int:
        names = self.scenes.names
        if isinstance(scene, int) or (isinstance(scene, str) and scene.isdigit()):
            i = int(scene) - 1
            if 0 <= i < len(names):
                return i
            raise CommandError(f"there are {len(names)} scenes; numbers go from 1")
        for i, n in enumerate(names):
            if n.lower() == str(scene).lower():
                return i
        matches = [i for i, n in enumerate(names) if str(scene).lower() in n.lower()]
        if len(matches) == 1:
            return matches[0]
        raise CommandError(f"no scene {scene!r}; scenes: {', '.join(names)}")

    def _layer(self, layer) -> int:
        n = len(self.scenes.current.layers)
        try:
            i = int(layer) - 1
        except (TypeError, ValueError):
            raise CommandError("layer is a number from 1 (bottom) to the top")
        if not 0 <= i < n:
            raise CommandError(f"the scene has {n} layers, numbered 1 (bottom) to {n} (top)")
        return i

    def _changed(self):
        self.app.settings["scene"] = self.scenes.current.name
        self.app.save_scenes()

    # ------------------------------------------------------------------ reading
    def cmd_status(self):
        app, a, b = self.app, self.app.last_audio, self.app.last_ball
        rec = app.recording
        return {
            "scene": self.scenes.current.name,
            "scenes": self.scenes.names,
            "fps": round(app.fps, 1),
            "ball": {"state": b.state, "visible": round(float(b.visible), 2), "x": round(b.x, 3), "y": round(b.y, 3),
                     "speed": round(float(b.speed), 2)},
            "audio": {"bpm": round(a.bpm, 1), "tempo_locked": a.locked, "sub": round(a.sub, 2), "bass": round(a.bass, 2),
                      "mid": round(a.mid, 2), "high": round(a.high, 2), "level": round(a.level, 2),
                      "sources": {sid: {"name": s.name, "status": s.status, "gain": s.gain, "peak_db": round(s.peak_db, 1)}
                                  for sid, s in app.engine.audio.sources.items()}},
            "camera": {"source": app.engine.capture.source, "status": app.engine.capture.status,
                       "fps": round(app.engine.capture.fps, 1)},
            "output": {"fullscreen_on": app.fullscreen_monitor, "displays": [app.monitor_name(m) for m in app.monitors()],
                       "render_size": list(self.scenes.size), "blackout": self.scenes.blackout_target > 0.5,
                       "freeze": app.freeze, "paused": app.paused, "mirror": app.engine.mirror},
            "recording": ({"elapsed_s": round(rec.elapsed, 1), "status": rec.status()} if rec else None),
            "recording_log": app.record_log[-5:],
            "virtual_camera": ({"where": app.vcam.where, "running": app.vcam.alive} if app.vcam
                               else {"error": app.vcam_error} if app.vcam_error else None),
            "projection": {"mapping": app.projection.on, "set_up": app.projection.calibrated,
                           "setup_running": app.projection.calibrating},
            "messages": self.scenes.messages[-8:],
        }

    def cmd_list_scenes(self):
        return {"scenes": [{"number": i + 1, "name": s["name"], "key": str(i + 1) if i < 9 else None,
                            "layers": [l["effect"] for l in s.get("layers", [])],
                            "built_in": s.get("preset"), "current": s["name"] == self.scenes.current.name}
                           for i, s in enumerate(self.scenes.presets)]}

    def cmd_get_scene(self, scene=None):
        """The current scene live (values, ranges, bindings), or another scene's saved spec."""
        mgr = self.scenes
        if scene is not None and mgr.names[self._scene_index(scene)] != mgr.current.name:
            return {"spec": mgr.presets[self._scene_index(scene)], "current": False}
        s = mgr.current
        bound = {b.target: {"source": b.source, "at_rest": b.lo, "at_full": b.hi, "smoothing_s": b.smooth}
                 for b in s.bindings}
        layers = []
        for i, eff in enumerate(s.layers):
            params = {}
            for k, p in eff.params.items():
                v = eff.values.get(k)
                params[k] = {"value": _plain(v) if not isinstance(v, (int, float)) else round(float(v), 4),
                             "kind": p.kind, "min": p.lo, "max": p.hi, "default": _plain(p.default)
                             if not isinstance(p.default, (int, float)) else p.default}
                if p.help:
                    params[k]["help"] = p.help
                if f"{i}:{k}" in bound:
                    params[k]["bound"] = bound[f"{i}:{k}"]
            layers.append({"layer": i + 1, "effect": getattr(eff, "key", eff.name), "enabled": eff.enabled,
                           "params": params, **({"missing": True} if type(eff).__name__ == "Missing" else {}),
                           **({"error": eff.error} if getattr(eff, "error", None) else {})})
        from .render.post import DEFAULT_POST
        return {"current": True, "name": s.name, "number": mgr.index + 1, "crossfade_s": mgr.fade_time,
                "palette": [_hex(c) for c in s.palette],
                "post": {k: {"value": round(float(s.post.get(k, d)), 4), **({"bound": bound[f"post.{k}"]}
                                                                          if f"post.{k}" in bound else {})}
                         for k, d in DEFAULT_POST.items()},
                "layers": layers, "layer_order": "layer 1 is drawn first (bottom); the last is on top"}

    def cmd_list_effects(self, query: str = ""):
        from .fx.builtin import BUILTIN
        q = query.lower()
        out = [{"effect": k, "kind": "built-in", "about": (BUILTIN[k].__doc__ or "").strip().split("\n")[0]}
               for k in sorted(BUILTIN) if q in k.lower()]
        out += [{"effect": k, "kind": k.split(":")[0]} for k in sorted(self.scenes.shader_index) if q in k.lower()]
        return {"count": len(out), "effects": out[:200]}

    def cmd_screenshot(self, path: str | None = None, width: int = 1280, window: str = "output", tab: str | None = None,
                       scroll: float | None = None):
        """Save what the output shows as a PNG (or the control window, on a given tab); returns the file path."""
        import cv2
        app = self.app
        if window == "control":
            if tab:
                if tab not in __import__("sfere.ui", fromlist=["TABS"]).TABS:
                    raise CommandError("tab is one of the control window's tabs")
                app.panels.show_tab(tab)
            for k in range(3):              # a tab change takes a couple of frames to show
                if scroll is not None and k == 1:
                    app.panels.scroll_request = scroll
                app._ui_shot = False
                app.render_control()
            img, app._ui_shot = app._ui_shot, None
            if not isinstance(img, np.ndarray):
                raise CommandError("couldn't read the control window")
            out = Path(path).expanduser() if path else Path.home() / ".cache" / "sfere" / f"control-{time.strftime('%H%M%S')}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR))
            return {"path": str(out), "size": [img.shape[1], img.shape[0]], "tab": app.panels.current_tab}
        tex = self.app.last_tex
        img = np.frombuffer(tex.read(), np.uint8).reshape(tex.height, tex.width, 4)[::-1, :, :3]
        if width and tex.width > width:
            img = cv2.resize(img, (int(width), int(tex.height * width / tex.width)), interpolation=cv2.INTER_AREA)
        out = Path(path).expanduser() if path else Path.home() / ".cache" / "sfere" / f"output-{time.strftime('%H%M%S')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR))
        return {"path": str(out), "size": [img.shape[1], img.shape[0]], "scene": self.scenes.current.name}

    def cmd_camera_snapshot(self, path: str | None = None, overlay: bool = True, width: int = 1280):
        """Save the camera's latest frame as a PNG, with what sfere makes of it drawn on top: the
        tracker's ball pixels, the ball, and with a projection setup the projector's frame, the
        picture's corners, the masks and the dark disc."""
        import cv2
        eng, proj = self.app.engine, self.app.projection
        frame = eng.last_full_frame
        if frame is None:
            raise CommandError("no camera frame yet")
        img = frame.copy()
        h, w = img.shape[:2]
        k = np.array([w, h], np.float64)
        filt = eng.filter
        info = {"ball": {"state": filt.state, "x": round(float(filt.x[0]), 4), "y": round(float(filt.x[1]), 4),
                         "radius_px": round(float(filt.radius) * w, 1)}}
        if overlay:
            mask = eng.tracker.mask
            if mask is not None and mask.any():          # the tracker's mask covers the zoom window
                x0, y0, x1, y1 = eng.tracker.window
                a, b = int(x0 * w), int(y0 * h)
                ww, hh = max(1, int(round(x1 * w)) - a), max(1, int(round(y1 * h)) - b)
                m = cv2.resize(mask, (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
                region = img[b:b + hh, a:a + ww]
                region[m] = (0.4 * region[m] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
            if eng.tracker.window != (0.0, 0.0, 1.0, 1.0):
                x0, y0, x1, y1 = eng.tracker.window
                cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), (200, 200, 200), 1)
            crop = eng.tracker.crop
            if crop:
                cv2.rectangle(img, (int(crop[0] * w), int(crop[1] * h)), (int(crop[2] * w), int(crop[3] * h)),
                              (255, 200, 80), 1)
            if filt.state != "lost":
                c = (int(filt.x[0] * w), int(filt.x[1] * h))
                cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
                cv2.circle(img, c, max(3, int(filt.radius * w)), (255, 255, 255), 1)
            if proj.calibrated:
                m = proj.mapping

                def cam(pts):
                    return np.round(m.proj_to_cam(np.asarray(pts, np.float64).reshape(-1, 2)) * k).astype(np.int32)

                def dense(poly, n=12):
                    poly = np.asarray(poly, np.float64)
                    t = np.linspace(0, 1, n, endpoint=False)[:, None]
                    return np.concatenate([a + (b - a) * t for a, b in zip(poly, np.roll(poly, -1, 0))])
                cv2.polylines(img, [np.round(m.frame_in_camera() * k).astype(np.int32)], True, (255, 150, 150), 1)
                cv2.polylines(img, [cam(dense(proj.corners))], True, (255, 255, 255), 1)
                for poly in proj.cfg.get("masks") or []:
                    cv2.polylines(img, [cam(dense(poly))], True, (40, 140, 255), 1)
                if proj.last_mask is not None:
                    a, b, r = proj.last_mask
                    ca = m.proj_to_cam([a])[0]
                    rad = r * m.proj_size[0] / max(m.px_scale(ca), 1e-6) / m.cam_size[0] * w
                    cv2.circle(img, tuple(int(v) for v in ca * k), max(2, int(rad)), (255, 60, 230), 1)
                    info["disc"] = {"center_camera": [round(float(v), 4) for v in ca], "radius_px": round(rad, 1)}
        if width and w > width:
            img = cv2.resize(img, (int(width), int(h * width / w)), interpolation=cv2.INTER_AREA)
        out = Path(path).expanduser() if path else Path.home() / ".cache" / "sfere" / f"camera-{time.strftime('%H%M%S')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        return {"path": str(out), "size": [img.shape[1], img.shape[0]], **info}

    def cmd_camera(self, exposure: int | None = None, gain: int | None = None, focus: int | None = None,
                   auto_focus: bool | None = None, zoom: float | None = None, zoom_center: list | None = None,
                   crop: list | None = None, hw_zoom: int | None = None, hw_pan: int | None = None,
                   hw_tilt: int | None = None, device: str | None = None, mode: list | None = None):
        """The webcam's exposure, gain and focus, digital zoom and crop, and the camera's own zoom/pan/tilt,
        as the Camera tab sets them (saved with the settings)."""
        eng, cam = self.app.engine, self.app.settings["camera"]
        if device is not None or mode is not None:
            cams = list_cameras()
            target = device or (eng.capture.source if eng.video is None else cam["device"])
            if device is not None and not any(same_device(c["path"], device) for c in cams):
                raise CommandError(f"no webcam {device}; connected: " + (", ".join(c["path"] for c in cams) or "none"))
            pick = None
            if mode is not None:
                if len(mode) != 3:
                    raise CommandError("mode is [width, height, fps]")
                modes = camera_modes(target)
                pick = next((m for m in modes if (m[0], m[1]) == (int(mode[0]), int(mode[1]))
                             and abs(m[2] - float(mode[2])) < 0.5), None)
                if pick is None:
                    raise CommandError("that camera's modes: " + ", ".join(f"{w}x{h}@{f:g}" for w, h, f in modes))
            eng.set_camera(target, pick)
        if zoom is not None:
            cam["zoom"] = min(max(float(zoom), 1.0), 4.0)
        if zoom_center is not None:
            cx, cy = (min(max(float(v), 0.0), 1.0) for v in zoom_center)
            cam["zoom_center"] = [cx, cy]
        if crop is not None:
            if crop and (len(crop) != 4 or not (crop[0] < crop[2] and crop[1] < crop[3])):
                raise CommandError("crop is [x0, y0, x1, y1] in 0..1 of the camera frame, or [] for none")
            cam["crop"] = [min(max(float(v), 0.0), 1.0) for v in crop]
        ctl = eng.controls
        if ctl is None or not ctl.available:
            if any(v is not None for v in (exposure, gain, focus, auto_focus, hw_zoom, hw_pan, hw_tilt)):
                raise CommandError("the camera has no adjustable controls (or a video is playing instead)")
            return {"settings": {k: cam.get(k) for k in ("zoom", "zoom_center", "crop")}, **self._webcams()}
        if ctl is None or not ctl.available:
            raise CommandError("the camera has no adjustable controls (or a video is playing instead)")
        values = {}
        for key, ctrl, v in (("exposure", "exposure_time_absolute", exposure), ("gain", "gain", gain),
                             ("focus", "focus_absolute", focus)):
            if v is not None:
                cam[key] = int(v)
                values[ctrl] = int(v)
        for key, ctrl, v in (("hw_zoom", "zoom_absolute", hw_zoom), ("hw_pan", "pan_absolute", hw_pan),
                             ("hw_tilt", "tilt_absolute", hw_tilt)):
            if v is not None:
                cam[key] = int(v)
                values[ctrl] = int(v)
        if auto_focus is not None:
            cam["lock_focus"] = not auto_focus
            if auto_focus:
                cam["focus"] = None
            values["focus_automatic_continuous"] = int(bool(auto_focus))
        elif "focus_absolute" in values:
            values["focus_automatic_continuous"] = 0
        ctl.set(values)
        now = ctl.get(["exposure_time_absolute", "gain", "focus_absolute", "focus_automatic_continuous",
                       "zoom_absolute", "pan_absolute", "tilt_absolute"])
        return {"settings": {k: cam.get(k) for k in ("exposure", "gain", "focus", "lock_focus", "zoom", "zoom_center",
                                                     "crop", "hw_zoom", "hw_pan", "hw_tilt")},
                "camera_reports": now, **self._webcams()}

    def _webcams(self) -> dict:
        eng, cam = self.app.engine, self.app.settings["camera"]
        current = eng.capture.source if eng.video is None else None
        out = {"webcams": [{**c, "current": bool(current and same_device(c["path"], current))} for c in list_cameras()],
               "mode": [cam.get("width"), cam.get("height"), cam.get("fps")], "fps_now": round(eng.capture.fps, 1)}
        if current:
            out["modes"] = sorted({f"{w}x{h}@{f:g}" for w, h, f in camera_modes(current) if f >= 25})
        if eng.camera_note:
            out["note"] = eng.camera_note
        return out

    def cmd_calibrate_ball(self, x: float | None = None, y: float | None = None):
        """Read the ball's color at (x, y) in the camera image (0..1, as the camera sees it, not
        mirrored); without a point, where the tracked ball is, or else at the most saturated bright
        spot (the lit ball, with the projector blacked out)."""
        import cv2
        eng = self.app.engine
        frame = eng.last_full_frame
        if frame is None:
            raise CommandError("no camera frame yet")
        if x is None or y is None:
            spot = eng.tracked_spot()                     # the ball sfere is following, where it was seen
            if spot is not None:
                frame, x, y = spot
        if x is None or y is None:
            small = eng.tracker.downscale(frame)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            score = cv2.GaussianBlur(hsv[..., 1].astype(np.float32) * (hsv[..., 2] > 60), (5, 5), 0)
            # a ball keeps its color: prefer spots near the hue it was calibrated at
            d = np.abs((hsv[..., 0].astype(np.float32) * 2 - eng.tracker.config.hue + 180) % 360 - 180)
            near = cv2.GaussianBlur(score * (d < 30), (5, 5), 0)
            if near.max() > 0.5 * score.max():
                score = near
            py, px = np.unravel_index(int(np.argmax(score)), score.shape)
            if score[py, px] <= 0:
                raise CommandError("nothing bright and colorful in view; give x and y")
            x, y = (px + 0.5) / small.shape[1], (py + 0.5) / small.shape[0]
        res = eng.tracker.sample_color(frame, float(x), float(y))
        if not res:
            raise CommandError("nothing bright there")
        cfg = eng.tracker.config
        return {"at": [round(float(x), 4), round(float(y), 4)], "hue": round(cfg.hue, 1),
                "hue_tolerance": cfg.hue_tolerance, "min_saturation": cfg.min_saturation, "min_value": cfg.min_value}

    # ------------------------------------------------------------------ projection
    def cmd_projection(self, action: str = "status", enabled: bool | None = None, ball_mask: bool | None = None,
                       mask_size: float | None = None, nudge_disc_px: list | None = None,
                       reset_disc_offset: bool | None = None, latency_adjust_ms: float | None = None,
                       lead_visuals: bool | None = None, avoid_colors: bool | None = None,
                       avoid_margin: float | None = None, dim_when_lost: bool | None = None,
                       lost_level: float | None = None, corners: list | None = None, reset_corners: bool | None = None,
                       add_mask: list | None = None, delete_mask: int | None = None, clear_masks: bool | None = None,
                       test: str | None = None, guides: bool | None = None, light=None,
                       camera_apart: bool | None = None, camera_distance_m: float | None = None,
                       camera_hfov_deg: float | None = None, ball_diameter_mm: float | None = None,
                       camera_distance_ft: float | None = None, camera_distance_in: float | None = None,
                       ball_diameter_in: float | None = None, units: str | None = None,
                       pov: str | None = None, pov_eye: list | None = None, pov_target: list | None = None,
                       pov_follow: str | None = None, lens: str | None = None, lens_corner_pct: float | None = None,
                       confirm: bool = False):
        """Front projection: run the automatic setup and change how the picture meets the wall."""
        app, proj = self.app, self.app.projection
        cfg = proj.cfg
        out = {}
        if action in ("setup", "setup_lens"):
            problem = app.start_projection_setup("lens" if action == "setup_lens" else "full")
            if problem:
                raise CommandError(problem)
            out["started"] = True
        elif action == "measure_ball":
            out["measured"] = proj.measure_ball_at_wall(app.last_ball)
        elif action == "forget_lens":
            proj.forget_lens()
        elif action == "cancel":
            proj.cancel()
        elif action == "forget":
            if not confirm:
                raise CommandError("this drops the measured mapping, delay and colors; repeat with confirm=true")
            proj.forget()
        elif action != "status":
            raise CommandError("action is one of status, setup, setup_lens, measure_ball, cancel, forget, forget_lens")
        if camera_apart is not None:
            cfg["camera_apart"] = bool(camera_apart)
        if lens is not None:
            if lens not in ("measured", "manual", "off"):
                raise CommandError("lens is 'measured', 'manual' or 'off'")
            cfg["lens"] = lens
        if lens_corner_pct is not None:
            cfg["lens_corner_pct"] = min(max(float(lens_corner_pct), -30.0), 30.0)
        if pov is not None:
            if pov not in ("projector", "camera", "custom"):
                raise CommandError("pov is 'projector', 'camera' or 'custom'")
            cfg["pov"] = pov
        if pov_follow is not None:
            if pov_follow not in ("off", "look", "move"):
                raise CommandError("pov_follow is 'off', 'look' or 'move'")
            cfg["pov_follow"] = pov_follow
        for key, v in (("pov_eye", pov_eye), ("pov_target", pov_target)):
            if v is not None:
                if len(v) not in (0, 3):
                    raise CommandError(f"{key} is [right, up, ahead] in meters from the projector, or [] for the default")
                cfg[key] = [round(float(x), 3) for x in v]
        if units is not None:
            if units not in ("metric", "imperial"):
                raise CommandError("units is 'metric' or 'imperial'")
            cfg["units"] = units
        if camera_distance_ft is not None or camera_distance_in is not None:     # feet and inches, added
            camera_distance_m = (float(camera_distance_ft or 0) * 12 + float(camera_distance_in or 0)) * 0.0254
        if ball_diameter_in is not None:
            ball_diameter_mm = float(ball_diameter_in) * 25.4
        for key, v in (("enabled", enabled), ("ball_mask", ball_mask), ("lead_visuals", lead_visuals),
                       ("avoid_colors", avoid_colors), ("dim_when_lost", dim_when_lost)):
            if v is not None:
                cfg[key] = bool(v)
        for key, v, lo, hi in (("mask_size", mask_size, 1.0, 4.0), ("latency_adjust_ms", latency_adjust_ms, -150, 150),
                               ("avoid_margin", avoid_margin, 0.0, 40.0), ("lost_level", lost_level, 0.0, 0.6),
                               ("camera_distance_m", camera_distance_m, 0.05, 20.0),
                               ("camera_hfov_deg", camera_hfov_deg, 0.0, 170.0),
                               ("ball_diameter_mm", ball_diameter_mm, 10.0, 500.0)):
            if v is not None:
                cfg[key] = min(max(float(v), lo), hi)
        fw, fh = app.glfw.get_framebuffer_size(app.out_win)
        if reset_disc_offset:
            cfg["mask_offset"] = [0.0, 0.0]
        if nudge_disc_px:
            dx, dy = (float(v) for v in nudge_disc_px)
            o = proj.offset
            cfg["mask_offset"] = [round(o[0] + dx / max(fw, 1), 5), round(o[1] + dy / max(fh, 1), 5)]
        if reset_corners:
            proj.reset_corners()
        if corners is not None:
            c = np.asarray(corners, np.float64)
            if c.shape != (4, 2):
                raise CommandError("corners are four [x, y] pairs (0..1 of the projector's frame): "
                                   "top-left, top-right, bottom-right, bottom-left")
            old = proj.cfg.get("corners")
            for i in range(4):
                if not proj.set_corner(i, c[i]):
                    cfg["corners"] = old
                    raise CommandError("those corners twist or fold the picture")
        if add_mask is not None and not proj.add_mask(add_mask):
            raise CommandError("a mask needs at least three [x, y] points (0..1 of the projector's frame)")
        if delete_mask is not None:
            n = len(cfg.get("masks") or [])
            if not 1 <= int(delete_mask) <= n:
                raise CommandError(f"there are {n} masks, numbered from 1")
            proj.remove_mask(int(delete_mask) - 1)
        if clear_masks:
            cfg["masks"] = []
        if light is not None:
            labels = (proj.surface or {}).get("labels")
            faces = int(labels.max()) if labels is not None else 0
            if light in ("all", "seen"):
                cfg["light"] = light
            elif isinstance(light, list) and light and all(isinstance(v, int) and 1 <= v <= faces for v in light):
                cfg["light"] = sorted(set(light))
            else:
                raise CommandError(f"light is 'all', 'seen' or a list of surfaces from 1 to {faces}")
        if test is not None:
            if test not in ("card", "white", "off"):
                raise CommandError("test is 'card', 'white' or 'off'")
            proj.test = None if test == "off" else test
        if guides is not None:
            app.panels.proj_guides = bool(guides)
            if guides:
                app.panels.show_tab("Projection")
        out.update(proj.status(app.engine.tracker.config))
        out["output_size"] = [fw, fh]
        out["fullscreen_on"] = app.fullscreen_monitor
        out["frame_lag_ms"] = round(app._swap_lag * 1000, 1)     # reading the ball -> frame handed to the display
        return out

    # ------------------------------------------------------------------ scenes
    def cmd_select_scene(self, scene, immediate: bool = False):
        i = self._scene_index(scene)
        if immediate:
            self.scenes.select(i, immediate=True)
            self.app.settings["scene"] = self.scenes.names[i]
        else:
            self.app.select_scene(i)
        return {"scene": self.scenes.current.name}

    def cmd_new_scene(self, copy_current: bool = False, name: str | None = None):
        self.scenes.new_scene(copy_current=bool(copy_current))
        if name and not self.scenes.rename(name):
            self._changed()
            return {"ok": False, "message": f"created {self.scenes.current.name}, but {name!r} is taken",
                    "scene": self.scenes.current.name}
        self._changed()
        return {"scene": self.scenes.current.name}

    def cmd_rename_scene(self, name: str):
        if not self.scenes.rename(name):
            raise CommandError(f"{name!r} is empty or another scene has it")
        self._changed()
        return {"scene": self.scenes.current.name}

    def cmd_delete_scene(self, confirm: bool = False):
        if not confirm:
            raise CommandError(f"deleting {self.scenes.current.name} can't be undone; repeat with confirm=true")
        name = self.scenes.current.name
        if not self.scenes.delete():
            raise CommandError("the last scene can't be deleted")
        self._changed()
        return {"deleted": name, "scene": self.scenes.current.name}

    def cmd_move_scene(self, delta: int):
        self.scenes.move(int(delta))
        self._changed()
        return {"scenes": self.scenes.names}

    def cmd_reset_scene(self, confirm: bool = False):
        if not self.scenes.preset_of_current():
            raise CommandError(f"{self.scenes.current.name} isn't a built-in scene")
        if not confirm:
            raise CommandError("this replaces the scene's layers and settings; repeat with confirm=true")
        self.scenes.reset_to_preset()
        self._changed()
        return self.cmd_get_scene()

    def cmd_set_look(self, post: dict | None = None, palette: list | None = None, crossfade_s: float | None = None):
        from .render.post import DEFAULT_POST
        from .scenes import hexrgb
        s = self.scenes.current
        for k, v in (post or {}).items():
            if k not in DEFAULT_POST:
                raise CommandError(f"no post setting {k!r}; they are {', '.join(DEFAULT_POST)}")
            s.post[k] = float(v)
        if palette is not None:
            s.palette = [hexrgb(c) for c in palette] or s.palette
        if crossfade_s is not None:
            self.scenes.fade_time = max(0.1, min(8.0, float(crossfade_s)))
        self.scenes.sync()
        return {"post": {k: s.post.get(k, d) for k, d in DEFAULT_POST.items()}, "palette": [_hex(c) for c in s.palette]}

    def cmd_cycle(self, on: bool | None = None, seconds: float | None = None, order: str | None = None,
                  on_beat: bool | None = None):
        cfg = self.app.settings["cycle"]
        if order not in (None, "in order", "shuffle"):
            raise CommandError("order is 'in order' or 'shuffle'")
        if seconds is not None:
            if float(seconds) < 1:
                raise CommandError("seconds must be at least 1")
            cfg["seconds"] = float(seconds)
        for k, v in (("enabled", on), ("order", order), ("on_beat", on_beat)):
            if v is not None:
                cfg[k] = v
        cyc = self.app.cycle
        return {"on": cyc.enabled, "seconds": cyc.seconds, "order": cfg.get("order", "in order"),
                "on_beat": bool(cfg.get("on_beat", True)),
                "next_scene_in_s": round(cyc.remaining(time.monotonic()), 1) if cyc.enabled else None}

    # ------------------------------------------------------------------ layers
    def cmd_set_layer(self, layer, values: dict | None = None, enabled: bool | None = None):
        i = self._layer(layer)
        eff = self.scenes.current.layers[i]
        changed = {}
        for k, v in (values or {}).items():
            p = eff.params.get(k)
            if p is None:
                raise CommandError(f"layer {i + 1} ({getattr(eff, 'key', eff.name)}) has no {k!r}; "
                                   f"it has {', '.join(eff.params)}")
            if p.kind == "bool":
                v = float(bool(v))
            elif p.kind == "color":
                from .scenes import hexrgb
                v = (*hexrgb(v), 1.0) if isinstance(v, str) else tuple(float(x) for x in v)
            elif p.kind == "point":
                raise CommandError(f"{k} follows the ball")
            else:
                v = min(max(float(v), p.lo), p.hi)
                v = int(round(v)) if p.kind == "int" else v
            eff.values[k] = v
            changed[k] = _plain(v) if isinstance(v, tuple) else v
        if enabled is not None:
            eff.enabled = bool(enabled)
        self.scenes.sync()
        return {"layer": i + 1, "effect": getattr(eff, "key", eff.name), "enabled": eff.enabled, "set": changed}

    def cmd_add_layer(self, effect: str):
        if not self.scenes.add_layer(effect):
            raise CommandError(f"couldn't add {effect!r}: {(self.scenes.messages or ['no such effect'])[-1]}")
        self.app.save_scenes()
        return {"layer": len(self.scenes.current.layers), "effect": effect}

    def cmd_layer_tool(self, layer, action: str):
        i = self._layer(layer)
        mgr = self.scenes
        n = len(mgr.current.layers)
        if action == "remove":
            mgr.remove_layer(i)
        elif action == "up":
            if i == n - 1:
                raise CommandError("it's already the top layer")
            mgr.move_layer(i, 1)
        elif action == "down":
            if i == 0:
                raise CommandError("it's already the bottom layer")
            mgr.move_layer(i, -1)
        elif action == "duplicate":
            mgr.duplicate_layer(i)
        elif action == "reset":
            mgr.reset_layer(i)
        else:
            raise CommandError("action is one of remove, up, down, duplicate, reset")
        self.app.save_scenes()
        return {"layers": [getattr(e, "key", e.name) for e in mgr.current.layers]}

    def cmd_bind(self, target: str, source: str | None = None, at_rest: float | None = None,
                 at_full: float | None = None, smoothing_s: float = 0.15):
        """target: 'post.<setting>' or '<layer>.<param>' (layer from 1)."""
        from .scenes import BIND_SOURCES
        s = self.scenes.current
        if target.startswith("post."):
            from .render.post import DEFAULT_POST
            key = target[5:]
            if key not in DEFAULT_POST:
                raise CommandError(f"no post setting {key!r}")
            internal, value = target, float(s.post.get(key, DEFAULT_POST[key]))
            lo, hi = at_rest if at_rest is not None else value, at_full if at_full is not None else value * 1.5 + 0.1
        else:
            layer, _, param = target.partition(".")
            i = self._layer(layer)
            eff = s.layers[i]
            p = eff.params.get(param)
            if p is None or p.kind != "float":
                raise CommandError(f"layer {i + 1} has no number setting {param!r}")
            internal, value = f"{i}:{param}", float(eff.values[param])
            lo = at_rest if at_rest is not None else value
            hi = at_full if at_full is not None else min(p.hi, value + (p.hi - p.lo) * 0.5)
        sources = [k for k, _ in BIND_SOURCES]
        if source and source not in sources:
            raise CommandError(f"source is one of {', '.join(sources)} (or null to stop)")
        s.set_binding(internal, source, float(lo), float(hi), float(smoothing_s))
        self.scenes.sync()
        return {"target": target, "source": source, "at_rest": lo, "at_full": hi} if source else {"target": target,
                                                                                                   "source": None}

    # ------------------------------------------------------------------ show controls
    def cmd_show(self, blackout: bool | None = None, freeze: bool | None = None, mirror: bool | None = None,
                 debug_marker: bool | None = None, fullscreen: str | None = None, window: bool | None = None,
                 tap_tempo: bool | None = None, pause: bool | None = None, bouncing_ball=None,
                 bounce_speed: float | None = None, bounce_with_music: bool | None = None):
        app = self.app
        if bouncing_ball is not None:
            if bouncing_ball not in (True, False, "new"):
                raise CommandError("bouncing_ball is true, false or 'new' (another shape)")
            app.toggle_bounce(True if bouncing_ball == "new" else bool(bouncing_ball))
        if bounce_speed is not None:
            app.settings["bounce"]["speed"] = min(max(float(bounce_speed), 0.1), 2.0)
        if bounce_with_music is not None:
            app.settings["bounce"]["follow_tempo"] = bool(bounce_with_music)
        if pause is not None:
            app.paused = bool(pause)
        if blackout is not None:
            app.scenes.blackout_target = 1.0 if blackout else 0.0
        if freeze is not None:
            app.freeze = bool(freeze)
        if mirror is not None:
            app.engine.mirror = bool(mirror)
        if debug_marker is not None:
            app.debug = bool(debug_marker)
        if fullscreen:
            names = [app.monitor_name(m) for m in app.monitors()]
            if fullscreen not in names:
                raise CommandError(f"no display {fullscreen!r}; displays: {', '.join(names)}")
            app.set_fullscreen(fullscreen)
        if window:
            app.set_fullscreen(None)
        if tap_tempo:
            app.tap_tempo()
        return {"blackout": app.scenes.blackout_target > 0.5, "freeze": app.freeze, "paused": app.paused,
                "mirror": app.engine.mirror, "fullscreen_on": app.fullscreen_monitor,
                "bouncing_ball": app.bounce.shape.name if app.bounce else None,
                "bounce": dict(app.settings["bounce"])}

    def cmd_record(self, action: str = "status", output: bool | None = None, camera: bool | None = None,
                   height: int | None = None, fps: int | None = None, folder: str | None = None,
                   layout: str | None = None):
        app, cfg = self.app, self.app.settings["recording"]
        if layout not in (None, "separate", "stacked"):
            raise CommandError("layout is 'separate' or 'stacked'")
        for k, v in (("output", output), ("camera", camera), ("height", height), ("fps", fps), ("folder", folder),
                     ("layout", layout)):
            if v is not None:
                if app.recording:
                    raise CommandError("stop the recording before changing its settings")
                cfg[k] = v
        if action == "start" and not app.recording and not app.start_recording():
            raise CommandError(app.record_log[-1] if app.record_log else "couldn't start recording")
        if action == "stop":
            app.stop_recording()
        rec = app.recording
        return {"recording": bool(rec), "elapsed_s": round(rec.elapsed, 1) if rec else None,
                "status": rec.status() if rec else None, "settings": dict(cfg), "log": app.record_log[-5:],
                "finishing": any(t.is_alive() for t in app.finishing)}

    def cmd_virtual_camera(self, on: bool | None = None, width: int | None = None, height: int | None = None):
        app, cfg = self.app, self.app.settings["virtual_camera"]
        if width and height:
            cfg["width"], cfg["height"] = int(width), int(height)
            if app.vcam:
                app.set_virtual_camera(True)
        if on is not None:
            app.set_virtual_camera(bool(on))
        from .outputs.vcam import setup_hint
        out = {"on": app.vcam is not None, "error": app.vcam_error or None}
        if app.vcam:
            out.update(where=app.vcam.where, backend=app.vcam.backend, running=app.vcam.alive,
                       size=list(app.vcam.size), fps=app.vcam.fps)
        if not app.vcam or app.vcam.backend == "pipewire":
            out["note"] = ("A PipeWire camera works in OBS 30+, Firefox and Chrome. " + setup_hint())
        return out

    def cmd_list_videos(self):
        from .recordings import list_videos
        eng = self.app.engine
        return {"playing": eng.video or "webcam", "music": eng.audio_file,
                "videos": [{"number": i + 1, "path": str(v.path), "music": str(v.audio) if v.audio else None,
                            "seconds": round(v.seconds, 1), "note": v.note or None}
                           for i, v in enumerate(list_videos())]}

    def cmd_play_video(self, video):
        """video: a number from list_videos, a path, or "webcam"."""
        from .recordings import list_videos
        eng = self.app.engine
        if str(video).lower() == "webcam":
            eng.set_source(None)
            return {"playing": "webcam"}
        vids = list_videos()
        if isinstance(video, int) or str(video).isdigit():
            i = int(video) - 1
            if not 0 <= i < len(vids):
                raise CommandError(f"there are {len(vids)} videos; numbers go from 1")
            v = vids[i]
            eng.set_source(str(v.path), str(v.audio) if v.audio else None)
        else:
            path = Path(str(video)).expanduser()
            if not path.is_file():
                raise CommandError(f"no such file: {path}")
            match = next((v for v in vids if v.path == path), None)
            eng.set_source(str(path), str(match.audio) if match and match.audio else None)
        return {"playing": eng.video, "music": eng.audio_file}

    def cmd_music_status(self):
        app, mt, dj = self.app, self.app.motion, self.app.dj
        return {"set": "playing" if dj else "off", "genre": app.settings["music"].get("genre"),
                "movement": {"bpm": round(mt.raw_bpm, 1), "cycle_s": round(mt.cycle_s, 3),
                             "confidence": round(mt.confidence, 2)},
                "target_bpm": round(mt.target_bpm, 1), "locked": mt.locked, "manual_bpm": mt.manual_bpm,
                "playing_tempo": round(dj.tempo, 2) if dj else None,
                "status": dj.status if dj else None, "error": (dj.error or None) if dj else None,
                "queue": [{**{k: t.get(k) for k in ("state", "artist", "title", "bpm", "key", "link")},
                           "favorite": app.favorites.has(t)} for t in dj.queue()]
                if dj else [], "played": len(dj.history) if dj else 0, "log": app.dj_log[-3:],
                "prior": ({**{k: app.track("prior").get(k) for k in ("artist", "title", "bpm", "link")},
                           "favorite": app.favorites.has(app.track("prior"))} if app.track("prior") else None),
                "favorites": len(app.favorites.tracks),
                "settings": dict(app.settings["music"])}

    def cmd_music_start(self, genre: str | None = None):
        if genre:
            self._genre_key(genre)
            self.app.set_genre(genre)
        self.app.start_set()
        return self.cmd_music_status()

    def _genre_key(self, key: str) -> str:
        from .music import genres
        keys = [g["key"] for g in genres.all_genres(self.app.settings)]
        if key not in keys:
            raise CommandError(f"no genre {key!r}; genres: {', '.join(keys)}")
        return key

    def cmd_music_genres(self):
        from .music import genres
        return {"current": self.app.settings["music"].get("genre"), "genres": genres.all_genres(self.app.settings),
                "audius_genres": genres.AUDIUS_GENRES}

    def cmd_music_genre_save(self, genre: dict):
        """Create or replace a genre (matched by key; a new key when it has none)."""
        from .music import genres
        gs = genres.all_genres(self.app.settings)
        g = dict(genre)
        if not g.get("key"):
            g["key"] = genres.new_key(g.get("name", "genre"), [x["key"] for x in gs])
        g = genres.clean(g)
        gs = [g if x["key"] == g["key"] else x for x in gs] + ([] if any(x["key"] == g["key"] for x in gs) else [g])
        genres.save(self.app.settings, gs)
        if self.app.settings["music"].get("genre") == g["key"]:
            self.app.set_genre(g["key"])
        return {"saved": g}

    def cmd_music_genre_delete(self, key: str):
        from .music import genres
        gs = genres.all_genres(self.app.settings)
        self._genre_key(key)
        if len(gs) < 2:
            raise CommandError("the last genre can't be deleted")
        genres.save(self.app.settings, [g for g in gs if g["key"] != key])
        if self.app.settings["music"].get("genre") == key:
            self.app.set_genre(genres.all_genres(self.app.settings)[0]["key"])
        return {"deleted": key, "genres": [g["key"] for g in genres.all_genres(self.app.settings)]}

    def cmd_music_stop(self):
        self.app.stop_set()
        return {"set": "off", "log": self.app.dj_log[-2:]}

    def cmd_music_favorite(self, track: str = "playing", favorite: bool | None = True, list: bool = False):
        """Favorite (or with favorite=false, unfavorite) the playing track or the one before it;
        list: the favorites."""
        out = {}
        if track not in ("playing", "prior", "none"):
            raise CommandError("track is 'playing', 'prior' or 'none'")
        if track != "none":
            out["result"] = self.app.favorite(track, favorite)
        if list:
            out["favorites"] = [{k: t.get(k) for k in ("artist", "title", "bpm", "key", "set_genre", "favorited", "link")}
                                for t in self.app.favorites.tracks]
        return out

    def cmd_music_skip(self):
        if not self.app.dj:
            raise CommandError("no set is playing")
        self.app.dj.skip()
        return {"skipping": True}

    def cmd_music_tempo(self, lock: bool | None = None, manual_bpm: float | None = None, follow: bool | None = None,
                        genre: str | None = None):
        mt, cfg = self.app.motion, self.app.settings["music"]
        if genre:
            self._genre_key(genre)
            self.app.set_genre(genre)
        if lock is not None:
            mt.locked = bool(lock)
        if manual_bpm is not None:
            mt.manual_bpm = float(manual_bpm) if manual_bpm else None
        if follow is not None:
            cfg["follow_movement"] = bool(follow)
        return self.cmd_music_status()

    def cmd_audio(self, enable: str | None = None, disable: str | None = None, gain: float | None = None,
                  source: str | None = None):
        from .audio.sources import list_sources
        eng = self.app.engine.audio
        if enable:
            info = next((s for s in list_sources() if s.id == enable), None)
            if info is None:
                raise CommandError(f"no audio source {enable!r}")
            eng.enable(info.id, 1.0, info.name, info.kind)
        if disable:
            eng.disable(disable)
        if gain is not None and source:
            if source not in eng.sources:
                raise CommandError(f"{source!r} isn't on")
            eng.sources[source].gain = max(0.0, min(4.0, float(gain)))
        return {"available": [{"id": s.id, "name": s.name, "kind": s.kind, "on": s.id in eng.sources}
                              for s in list_sources()],
                "on": {sid: {"gain": s.gain, "status": s.status, "peak_db": round(s.peak_db, 1)}
                       for sid, s in eng.sources.items()}}


def _hex(c) -> str:
    from .scenes import to_hex
    return to_hex(c)
