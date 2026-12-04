"""The sfere application: output window + control window, main loop, hotkeys (PLAN.md §2, §5.3, §5.4)."""
from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np

from . import library
from . import settings as settings_mod
from .compat import load_gui
from .engine import Engine
from .outputs.grab import FrameGrabber, even
from .render.gl import GL, attach_current_context
from .scenes import SceneManager
from .touch import touch_mode, touchscreen_present, wants_xwayland

OUTPUT_FS = """#version 330
uniform sampler2D src;
uniform vec2 scale;      // letterbox: fraction of the window the image covers
uniform int debug;
uniform vec3 ball;       // u, v, visible
uniform float beat;
in vec2 uv;
out vec4 color;
void main() {
    vec2 q = (uv - 0.5) / scale + 0.5;
    if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) { color = vec4(0, 0, 0, 1); return; }
    vec3 c = texture(src, q).rgb;
    if (debug == 1) {
        vec2 d = abs(q - ball.xy) * vec2(textureSize(src, 0));
        if (ball.z > 0.0 && ((d.x < 1.5 && d.y < 18.0) || (d.y < 1.5 && d.x < 18.0))) c = vec3(0, 1, 0);
        if (q.x < 0.03 && q.y > 0.95) c = mix(c, vec3(1, 1, 0), beat);
    }
    color = vec4(c, 1.0);
}
"""


class App:
    def __init__(self, args):
        self.args = args
        self.settings = settings_mod.load()
        if args.scene:
            self.settings["scene"] = args.scene
        touch = getattr(args, "touch", None) or self.settings["ui"].get("touch", "auto")
        self.touchscreen = touchscreen_present()
        self.touch = touch_mode(touch, self.touchscreen)
        self.x11 = args.x11 or wants_xwayland(touch, self.touchscreen)
        self.glfw, self.imgui = load_gui(force_x11=self.x11)
        glfw = self.glfw
        if not glfw.init():
            raise SystemExit("GLFW could not initialise a display")
        if self.x11:            # a projector unplugged mid-show mustn't end it (compat.survive_x_errors)
            from .compat import survive_x_errors
            survive_x_errors()
        for hint, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3),
                        (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True)):
            glfw.window_hint(hint, v)
        glfw.window_hint(glfw.SCALE_TO_MONITOR, True)
        # GLFW minimizes a fullscreen window when it loses focus, so clicking the control
        # window would hide the show
        glfw.window_hint(glfw.AUTO_ICONIFY, False)
        # matches sfere.desktop, so the shell groups both windows under the app's icon
        glfw.window_hint_string(glfw.WAYLAND_APP_ID, "sfere")
        glfw.window_hint_string(glfw.X11_CLASS_NAME, "sfere")
        glfw.window_hint_string(glfw.X11_INSTANCE_NAME, "sfere")
        if self.x11:    # the output opens on the external display (XWayland honours positions)
            self._position_hint(self._initial_output_monitor(), (1280, 720))
        self.out_win = glfw.create_window(1280, 720, "sfere — output", None, None)
        if not self.out_win:
            raise SystemExit("Could not open the output window")
        if self.x11 and self.internal_monitor():
            self._position_hint(self.internal_monitor(), (1180, 860))
        self.ctl_win = glfw.create_window(1180, 860, "sfere — control", None, self.out_win)
        glfw.make_context_current(self.out_win)
        self.ctx = attach_current_context()
        glfw.swap_interval(0)    # Wayland composites tear-free; pacing is ours
        self.gl = GL(self.ctx)
        self.fullscreen_monitor = None
        self.p_out = self.gl.program(OUTPUT_FS)
        self.render_size = self._native_render_size()
        self.scenes = SceneManager(self.gl, self.render_size, library.load(self.settings))
        self.scenes.gl_current = self.output_context
        out = self.settings["output"]
        self.scenes.aspect_mode = out.get("aspect", "fit")
        self.scenes.flip = (-1.0 if out.get("flip_x") else 1.0, -1.0 if out.get("flip_y") else 1.0)
        if self.settings.get("scene") in self.scenes.names:
            self.scenes.select(self.settings["scene"], immediate=True)
        from .projection import Projection
        from .projection.output import ProjectorOutput
        self.projection = Projection(self.settings, save=not args.no_save)
        self.projector = ProjectorOutput(self.gl)
        self._proj_preview = None       # the projector's picture for the Projection tab (output context)
        self._setup_at = None           # when to start the projection setup (after going fullscreen)
        self._swap_lag = 0.01           # from reading the ball to the frame's swap, smoothed
        glfw.make_context_current(self.ctl_win)
        self.ctx_ui = attach_current_context()
        glfw.swap_interval(0)
        from .ui_backend import ImguiGlfw
        self.ui = ImguiGlfw(glfw, self.imgui, self.ctl_win, self.ctx_ui)
        self.ui.key_callback_chain = self._on_key
        glfw.set_key_callback(self.out_win, self._on_key)
        glfw.set_framebuffer_size_callback(self.out_win, lambda w, a, b: setattr(self, "_resize_at", time.monotonic()))
        self._resize_at = None
        self.cam_tex = self.ctx_ui.texture((320, 180), 3)
        self.cam_tex_id = self.ui.register(self.cam_tex)
        self._preview = {}       # glo -> external texture in the UI context
        self._lens_tex = self._lens_maps = None     # the camera's picture straightened (Projection tab)
        self.debug = False
        self.freeze = False
        self.paused = False             # nothing drawn for the output at all (P)
        self.windowed_size = (1280, 720)
        self._frame = (0, 0, 0, 0)     # the output window's frame, measured before fullscreen
        self.last_tex = None
        self.taps: list[float] = []
        self._ui_shot = None
        self.frame_ms = 0.0
        self.fps = 0.0
        self._deadline = 0.0
        self.engine = Engine(self.settings, video=args.video, audio_file=args.audio_file,
                             audio_sources=args.audio, play_audio=not args.mute)
        self.engine.frame_hook = self.projection.feed
        self.scenes.cam_aspect = self.settings["camera"]["width"] / self.settings["camera"]["height"]
        from . import ui
        self.panels = ui.Panels(self)
        self._monitors_changed = False
        self._known_monitors = [self.monitor_name(m) for m in self.monitors()]
        glfw.set_monitor_callback(lambda m, event: setattr(self, "_monitors_changed", True))
        out["mode"] = "window"          # sfere always starts windowed; F goes fullscreen
        self._frame_count = 0
        from .motion_tempo import MotionTempo
        from .music import genres as genres_mod
        self.motion = MotionTempo(genres_mod.find(self.settings, self.settings["music"].get("genre", "techno")))
        self.engine.motion = self.motion
        self.dj = None                  # music.session.Session while a DJ set plays
        self.dj_log: list[str] = []
        from .music.favorites import Favorites
        self.favorites = Favorites()
        self.last_set: list[dict] = []  # the tracks of the set that played last, after it stopped
        self.bounce = None              # bounce.BouncingBall: sfere's own ball instead of the tracked one
        from .cycle import SceneCycle
        self.cycle = SceneCycle(self.settings["cycle"])
        self.recording = None           # outputs.recorder.Recording while recording
        self.finishing: list[threading.Thread] = []   # recordings being written out
        self.record_log: list[str] = []  # finished files and problems, newest last
        self.vcam = None                # outputs.vcam.VirtualCamera
        self.vcam_error = ""
        self._grabbers: dict[str, FrameGrabber] = {}
        self._grab_times: dict[str, list[float]] = {}   # when each frame waiting in a grabber was drawn
        if self.settings["virtual_camera"].get("enabled"):
            self.set_virtual_camera(True)
        from .control import ControlServer
        self.control = ControlServer(self)      # the MCP server (`sfere mcp`) talks to this
        if self.control.error:
            self.scenes.messages.append(f"Agent control off: {self.control.error}")

    @contextlib.contextmanager
    def output_context(self):
        """Make the output window's GL context current, then put back whichever was."""
        g = self.glfw
        prev = g.get_current_context()
        g.make_context_current(self.out_win)
        try:
            yield
        finally:
            if prev:
                g.make_context_current(prev)

    # ------------------------------------------------------------------ windows
    def monitors(self) -> list:
        return list(self.glfw.get_monitors() or [])

    def monitor_name(self, m) -> str:
        n = self.glfw.get_monitor_name(m)
        return n.decode() if isinstance(n, bytes) else str(n)

    def monitor_label(self, m) -> str:
        mode = self.glfw.get_video_mode(m)
        return f"{self.monitor_name(m)}  {mode.size.width}×{mode.size.height} @{mode.refresh_rate} Hz"

    def monitor_by_name(self, name: str | None):
        return next((m for m in self.monitors() if self.monitor_name(m) == name), None)

    def internal_monitor(self) -> str | None:
        """The laptop's built-in panel, if there is one."""
        return next((n for n in map(self.monitor_name, self.monitors()) if n.startswith(("eDP", "LVDS", "DSI"))), None)

    def _initial_output_monitor(self) -> str | None:
        out = self.settings["output"]
        if out.get("start_on_external", True) and self.external_monitors():
            return self.preferred_monitor()
        return None

    def _centered(self, name: str | None, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
        """(x, y, w, h) centering a window of `size` in a display's usable area, shrunk to fit."""
        mon = self.monitor_by_name(name)
        if mon is None:
            return None
        mx, my, mw, mh = self.glfw.get_monitor_workarea(mon)
        w, h = min(size[0], int(mw * 0.95)), min(size[1], int(mh * 0.95))
        return mx + (mw - w) // 2, my + (mh - h) // 2, w, h

    def _position_hint(self, name: str | None, logical_size: tuple[int, int]) -> None:
        """Where the next window created opens (X11 only; Wayland's compositor decides)."""
        mon = self.monitor_by_name(name)
        if mon is None:
            return
        sc = self.glfw.get_monitor_content_scale(mon)[0]     # SCALE_TO_MONITOR grows the window
        rect = self._centered(name, (int(logical_size[0] * sc), int(logical_size[1] * sc)))
        self.glfw.window_hint(self.glfw.POSITION_X, rect[0])
        self.glfw.window_hint(self.glfw.POSITION_Y, rect[1])

    def place_window(self, win, name: str | None) -> bool:
        """Move a window (not fullscreen) to the middle of a display. Works through XWayland;
        on Wayland the compositor places windows itself, so this does nothing there."""
        if not self.x11:
            return False
        rect = self._centered(name, tuple(self.glfw.get_window_size(win)))
        if rect is None:
            return False
        self.glfw.set_window_pos(win, rect[0], rect[1])
        return True

    def _place_at_start(self) -> None:
        """Control window on the laptop's panel, output (windowed) on the external display.
        Done once both are on screen: GNOME first opens the second window next to the first."""
        internal, external = self.internal_monitor(), self._initial_output_monitor()
        if external:
            self.place_window(self.out_win, external)
            if internal and internal != external:
                self.place_window(self.ctl_win, internal)

    def set_fullscreen(self, name: str | None) -> None:
        glfw = self.glfw
        if name is None:
            if self.fullscreen_monitor is not None:
                # back to a window on the same display (or the preferred one if it's gone)
                where = self.fullscreen_monitor if self.monitor_by_name(self.fullscreen_monitor) \
                    else self.preferred_monitor()
                # GNOME takes this size as including the window's frame (title bar), so each
                # round trip would shrink the window by it: ask for the frame on top
                l, t, r, b = self._frame
                w, h = self.windowed_size[0] + l + r, self.windowed_size[1] + t + b
                rect = self._centered(where, (w, h)) or (100, 100, w, h)
                glfw.set_window_monitor(self.out_win, None, *rect, 0)
            self.fullscreen_monitor = None
            self.settings["output"]["mode"] = "window"
            return
        mon = next((m for m in self.monitors() if self.monitor_name(m) == name), None)
        if mon is None:
            return
        if self.fullscreen_monitor is None:
            self.windowed_size = tuple(glfw.get_window_size(self.out_win))
            self._frame = tuple(glfw.get_window_frame_size(self.out_win)) if self.x11 else (0, 0, 0, 0)
        mode = glfw.get_video_mode(mon)
        glfw.set_window_monitor(self.out_win, mon, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate)
        self.fullscreen_monitor = name
        self.settings["output"].update(mode="fullscreen", monitor=name)

    def external_monitors(self) -> list[str]:
        """Connected displays other than a laptop's built-in panel. GLFW's monitor order is the
        compositor's, so it says nothing about which is external; the connector name does."""
        return [n for n in map(self.monitor_name, self.monitors()) if not n.startswith(("eDP", "LVDS", "DSI"))]

    def preferred_monitor(self) -> str | None:
        """Where the output goes fullscreen by default: an external display (projector) whenever
        one is connected, the saved one if there are several; the built-in panel only when it's
        the only screen."""
        names = [self.monitor_name(m) for m in self.monitors()]
        want = self.settings["output"].get("monitor")
        pool = self.external_monitors() or names
        return want if want in pool else (pool[0] if pool else None)

    def _handle_monitor_change(self) -> None:
        """Hot-plug: a newly connected external display takes the output window; if the display
        the output was fullscreen on goes away, fall back to a window."""
        self._monitors_changed = False
        names = [self.monitor_name(m) for m in self.monitors()]
        if self.fullscreen_monitor and self.fullscreen_monitor not in names:
            self.set_fullscreen(None)
        new = [n for n in self.external_monitors() if n not in self._known_monitors]
        self._known_monitors = names
        if new and not self.fullscreen_monitor and self.settings["output"].get("start_on_external", True):
            self.place_window(self.out_win, self.preferred_monitor())

    def next_monitor(self) -> None:
        mons = [self.monitor_name(m) for m in self.monitors()]
        if not mons:
            return
        i = (mons.index(self.fullscreen_monitor) + 1) % len(mons) if self.fullscreen_monitor in mons else 0
        self.set_fullscreen(mons[i])

    def display_fps(self) -> float:
        mon = self.glfw.get_window_monitor(self.out_win)
        if not mon:
            mons = self.monitors()
            mon = mons[0] if mons else None
        return float(self.glfw.get_video_mode(mon).refresh_rate) if mon else 60.0

    def target_fps(self) -> float:
        """The output frame rate: the display's refresh rate, or the Output tab's limit below it
        (frames faster than the display are never shown)."""
        limit = float(self.settings["output"].get("fps_limit") or 0)
        display = self.display_fps()
        return min(limit, display) if limit > 0 else display

    def _native_render_size(self) -> tuple[int, int]:
        out = self.settings["output"]
        if out.get("fixed_resolution"):
            return int(out["render_width"]), int(out["render_height"])
        fw, fh = self.glfw.get_framebuffer_size(self.out_win)
        s = float(out.get("render_scale", 1.0))
        if self.x11 and self.fullscreen_monitor:
            # XWayland fullscreen is in device pixels; render at the display's scaled resolution
            # like a Wayland fullscreen window, so a 2x display doesn't cost four times the GPU time
            s /= max(1.0, self.glfw.get_window_content_scale(self.out_win)[0])
        return max(64, int(fw * s)), max(64, int(fh * s))

    # ------------------------------------------------------------------ hotkeys
    def _on_key(self, window, key, scancode, action, mods):
        g = self.glfw
        if action != g.PRESS:
            return
        shift = bool(mods & g.MOD_SHIFT)
        if key == g.KEY_F and shift:
            self.next_monitor()
        elif key == g.KEY_F:
            self.toggle_fullscreen()
        elif key == g.KEY_ESCAPE and self.fullscreen_monitor:
            self.set_fullscreen(None)
        elif key == g.KEY_Q and mods & g.MOD_CONTROL:
            g.set_window_should_close(self.out_win, True)
        elif key == g.KEY_D:
            self.debug = not self.debug
        elif key == g.KEY_C:
            self.panels.show_tab("Camera")
        elif key == g.KEY_M:
            self.engine.mirror = not self.engine.mirror
        elif key == g.KEY_B:
            self.toggle_blackout()
        elif key == g.KEY_T:
            self.tap_tempo()
        elif key == g.KEY_R:
            self.toggle_recording()
        elif key == g.KEY_A:
            self.toggle_cycle()
        elif key == g.KEY_J:
            self.toggle_set()
        elif key == g.KEY_O:
            self.toggle_bounce()
        elif key == g.KEY_L:
            self.favorite("prior" if shift else "playing")
        elif key == g.KEY_SPACE:
            self.freeze = not self.freeze
        elif key == g.KEY_P:
            self.toggle_pause()
        elif g.KEY_1 <= key <= g.KEY_9:
            self.select_scene(key - g.KEY_1)

    # ------------------------------------------------------------------ actions (keys and toolbar)
    def toggle_fullscreen(self):
        self.set_fullscreen(None if self.fullscreen_monitor else self.preferred_monitor())

    def toggle_pause(self):
        """Stop (or restart) drawing the output: no scenes, no projection pass, no swaps. The camera,
        the tracker and the audio carry on, and the control window stays live."""
        self.paused = not self.paused

    def toggle_blackout(self):
        self.scenes.blackout_target = 0.0 if self.scenes.blackout_target > 0.5 else 1.0

    # ------------------------------------------------------------------ DJ set
    def toggle_set(self):
        self.stop_set() if self.dj else self.start_set()

    def start_set(self) -> bool:
        if self.dj:
            return True
        from .music.session import Session
        from .music import genres
        genre = genres.find(self.settings, self.settings["music"].get("genre", "techno"))
        self.motion.set_genre(genre)
        self.dj = Session(self.engine.audio, self.motion, self.settings["music"],
                          play_audio=self.engine.play_audio, genre=genre, favorites=self.favorites).start()
        return True

    def set_genre(self, key: str) -> dict:
        """Choose the set's genre (also mid-set: the next picks come from it)."""
        from .music import genres
        genre = genres.find(self.settings, key)
        self.settings["music"]["genre"] = genre["key"]
        self.motion.set_genre(genre)
        if self.dj and self.dj.genre != genre:
            self.dj.set_genre(genre)
        return genre

    def stop_set(self):
        dj, self.dj = self.dj, None
        if dj:
            self.last_set = list(dj.history)
            saved = dj.stop()
            if saved:
                self.dj_log.append(f"Set list saved: {saved}")

    def track(self, which: str = "playing") -> dict | None:
        """The DJ set's playing track, or the one before it ("prior": also, once the set has stopped,
        the last one it played)."""
        dj = self.dj
        if which == "playing":
            return dj.playing if dj else None
        if dj is None:
            return self.last_set[-1] if self.last_set else None
        played = list(dj.history)
        playing = dj.playing
        if playing and played and played[-1]["id"] == playing["id"]:
            played = played[:-1]
        return played[-1] if played else None

    def favorite(self, which: str = "playing", on: bool | None = None) -> str:
        """Favorite (on=True), unfavorite (False) or toggle (None) the playing or prior track.
        Returns what happened, also shown in the Music tab."""
        t = self.track(which)
        if t is None:
            msg = "No track is playing" if which == "playing" else "No track has played before this one"
        else:
            fav = self.favorites
            was = fav.has(t)
            now = (not was) if on is None else on
            if now and not was:
                fav.add(t, self.settings["music"].get("genre", ""))
            elif was and not now:
                fav.remove(t)
            name = f"{t.get('artist', '?')} – {t.get('title', '?')}"
            msg = (f"♥ {name}" if now else f"No longer a favorite: {name}") if now != was else \
                (f"Already a favorite: {name}" if now else f"Not a favorite: {name}")
            if fav.error:
                msg += f" ({fav.error})"
        self.dj_log.append(msg)
        return msg

    def toggle_bounce(self, on: bool | None = None) -> str:
        """Bouncing ball mode on or off; each time it comes on, a new shape at random. Returns the
        shape's name, or "" when off."""
        from .bounce import BouncingBall
        on = self.bounce is None if on is None else bool(on)
        self.bounce = BouncingBall() if on else None
        self.engine.bounce_active = on       # the camera's ball stops steering the DJ set's tempo
        return self.bounce.shape.name if on else ""

    def music_bpm(self) -> float:
        """The music's tempo if it's known: the DJ set's playing tempo, or the analyser's once locked."""
        if self.dj and self.dj.playing:
            return float(self.dj.tempo)
        a = self.engine.audio.analyser
        return float(a.bpm) if a.locked and a.bpm > 0 else 0.0

    def toggle_cycle(self):
        cfg = self.settings["cycle"]
        cfg["enabled"] = not cfg.get("enabled")

    def _cycle_scenes(self, now: float):
        a = self.last_audio
        i = self.cycle.tick(now, self.scenes.current.name, self.scenes.names,
                            beat="beat" in (a.events if a else ()), locked=bool(a and a.locked))
        if i is not None:
            self.select_scene(i)

    def select_scene(self, i: int):
        if 0 <= i < len(self.scenes.names):
            self.scenes.select(i)
            self.settings["scene"] = self.scenes.names[i]

    # ------------------------------------------------------------------ recording, virtual camera
    def record_output_size(self) -> tuple[int, int]:
        w, h = self.scenes.size
        want = int(self.settings["recording"].get("height") or 0)
        return (even(w), even(h)) if not want or want >= h else (even(want * w / h), even(want))

    def toggle_recording(self):
        self.stop_recording() if self.recording else self.start_recording()

    def start_recording(self) -> bool:
        from .outputs.recorder import Recording
        cfg = self.settings["recording"]
        frame = self.engine.last_full_frame
        cam = cfg.get("camera") and frame is not None
        if not cfg.get("output") and not cam:
            self.record_log.append("Nothing to record: turn on the output or the camera.")
            return False
        try:
            self.recording = Recording(
                Path(cfg.get("folder") or "~/Videos/sfere").expanduser(), self.engine.audio,
                self.record_output_size() if cfg.get("output") else None, float(cfg.get("fps", 30)),
                (frame.shape[1], frame.shape[0]) if cam else None, float(self.settings["camera"].get("fps", 30)),
                cfg.get("layout", "separate"))
        except (OSError, RuntimeError) as e:
            self.record_log.append(f"Couldn't start recording: {e}")
            return False
        self.engine.recording = self.recording if cam else None
        return True

    def stop_recording(self):
        """Stops at once; the files are finished on a background thread."""
        rec, self.recording = self.recording, None
        self.engine.recording = None
        if rec is None:
            return

        def finish():
            files = rec.stop()
            self.record_log += rec.messages + [f"Saved {f}" for f in files]
        # daemon: quitting doesn't wait for this; the finishing process carries on by itself
        t = threading.Thread(target=finish, name="record:finish", daemon=True)
        t.recording = rec
        t.start()
        self.finishing.append(t)

    def set_virtual_camera(self, on: bool):
        from .outputs.vcam import VirtualCamera
        cfg = self.settings["virtual_camera"]
        cfg["enabled"] = on
        if self.vcam:
            self.vcam.close()
            self.vcam = None
        self.vcam_error = ""
        if on:
            try:
                self.vcam = VirtualCamera((even(cfg["width"]), even(cfg["height"])), int(cfg.get("fps", 30)))
            except (OSError, RuntimeError) as e:
                self.vcam_error = str(e)

    def _feed_outputs(self, now: float):
        """Hand the frame just rendered to the recording and the virtual camera, each at its
        own rate and size (GPU readback, collected one frame later)."""
        rec, vcam = self.recording, self.vcam
        for key, wants, size, push in (
                ("record", rec is not None and rec.wants_output_frame(now), rec and rec.output and rec.output_size,
                 rec and rec.push_output),
                ("vcam", vcam is not None and vcam.alive and vcam.wants_frame(now), vcam and vcam.size,
                 vcam and vcam.push)):
            if not wants:
                continue
            g = self._grabbers.get(key)
            if g is None or g.size != tuple(size):
                if g:
                    g.release()
                g = self._grabbers[key] = FrameGrabber(self.gl, size)
                self._grab_times[key] = []
            # the readback comes a frame later: the data is the frame asked for last time
            times = self._grab_times.setdefault(key, [])
            times.append(now)
            data = g.grab(self.last_tex)
            if data is not None:
                t = times.pop(0) if len(times) > 1 else now
                push(data, t) if key == "record" else push(data)

    # ------------------------------------------------------------------ projection setup
    def start_projection_setup(self, mode: str = "full") -> str:
        """The automatic setup (sfere/projection): fullscreen on the projector first if needed. mode
        "lens": with the camera near the projector's lens, for a camera that stands apart. Returns a
        problem to show, or ""."""
        if self.engine.video is not None:
            return "The setup needs the live camera: go back to the webcam first (Camera tab)."
        if self.projection.calibrating:
            return ""
        self.paused = False                 # the setup draws its patterns
        self._setup_mode = mode
        if not self.fullscreen_monitor:
            target = self.preferred_monitor()
            if target is None:
                return "No display to put the output on."
            self.set_fullscreen(target)
            self._setup_at = time.monotonic() + 1.5     # let the display switch over first
        else:
            self._setup_at = time.monotonic()
        return ""

    def _begin_projection_setup(self):
        self._setup_at = None
        fw, fh = self.glfw.get_framebuffer_size(self.out_win)
        cam, eng = self.settings["camera"], self.engine
        ctl = eng.controls if eng.controls and eng.controls.available else None
        from .camera import camera_name
        info = {k: cam.get(k) for k in ("exposure", "gain", "width", "height", "fps")}
        info["name"] = camera_name(eng.capture.source)
        if ctl:
            info.update(ctl.get(["exposure_time_absolute", "gain", "white_balance_temperature", "zoom_absolute"]))

        def get_exposure():
            v = ctl.get(["exposure_time_absolute", "gain"])
            return v.get("exposure_time_absolute", cam.get("exposure") or 0), v.get("gain", cam.get("gain") or 0)

        def set_exposure(exposure: int, gain: int):     # saved like the Camera tab's sliders
            cam["exposure"], cam["gain"] = int(exposure), int(gain)
            ctl.set({"exposure_time_absolute": int(exposure), "gain": int(gain)})

        def recalibrate_ball() -> bool:
            """The ball's color at a new exposure, with the projector dark: only if it's being followed,
            and only a small change (a ball keeps its color; a big change means something else)."""
            spot, cfg = eng.tracked_spot(), eng.tracker.config
            if spot is None:
                return False
            frame, x, y = spot
            before = (cfg.hue, cfg.min_saturation, cfg.min_value)
            res = eng.tracker.sample_color(frame, x, y)
            if not res or abs((res["hue"] - before[0] + 180) % 360 - 180) > 20:
                cfg.hue, cfg.min_saturation, cfg.min_value = before
                return False
            return True

        self.projection.start((fw, fh), self.fullscreen_monitor, info, mode=getattr(self, "_setup_mode", "full"),
                              camera=(get_exposure, set_exposure) if ctl else None,
                              recalibrate_ball=recalibrate_ball, refresh=self.display_fps())

    def save_scenes(self):
        """Write the scene library, with the current scene's edits, to scenes.json."""
        self.scenes.sync()
        if not self.args.no_save:
            library.save(self.scenes.presets)

    def tap_tempo(self):
        now = time.monotonic()
        self.taps = [t for t in self.taps if now - t < 3.0] + [now]
        if len(self.taps) >= 3:
            bpm = 60.0 / float(np.median(np.diff(self.taps)))
            a = self.engine.audio.analyser
            a.bpm, a.period, a.locked = bpm, 60.0 / bpm, True
            a.last_beat = a.audio_time - (now - self.taps[-1])

    def lens_preview(self) -> int | None:
        """The camera's whole picture with its lens straightened as sfere models it (lens.py), for
        checking that the room's straight edges come out straight. A texture id, or None."""
        from .projection import lens
        frame = self.engine.last_full_frame
        if frame is None:
            return None
        size = (640, 360)
        fh, fw = frame.shape[:2]
        pct = self.projection.lens_pct("here")
        key = (round(pct, 4), fw, fh)
        if self._lens_maps is None or self._lens_maps[0] != key:
            self._lens_maps = (key, *lens.maps(lens.k_from_pct(pct, (fw, fh)), (fw, fh), size))
        img = cv2.remap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), self._lens_maps[1], self._lens_maps[2],
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.engine.mirror:
            img = img[:, ::-1]
        if self._lens_tex is None:
            self._lens_tex = self.ctx_ui.texture(size, 3)
            self._lens_tex_id = self.ui.register(self._lens_tex)
        self._lens_tex.write(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).tobytes())
        return self._lens_tex_id

    # ------------------------------------------------------------------ frame
    def preview_id(self, tex: moderngl.Texture) -> int:
        """A texture rendered in the output context (the output, the projector's picture) as seen
        from the UI context (shared GL objects)."""
        ext = self._preview.get(tex.glo)
        if ext is None or ext.size != tex.size:
            ext = self.ctx_ui.external_texture(tex.glo, tex.size, 4, 0, "f1")
            self._preview[tex.glo] = ext
            while len(self._preview) > 4:       # textures replaced after a resize
                self._preview.pop(next(iter(self._preview)))
            self.ui.register(ext)
        return ext.glo

    def render_output(self, t: float, dt: float):
        glfw = self.glfw
        if self.paused and not self.projection.calibrating:
            return
        glfw.make_context_current(self.out_win)
        if self._resize_at and time.monotonic() - self._resize_at > 0.15:
            self._resize_at = None
            size = self._native_render_size()
            if size != self.scenes.size:
                self.scenes.resize(size)
        proj = self.projection
        tracking = proj.tracking            # front projection: the ball placed through the calibration
        self.engine.tracker.projection = tracking
        # the setup measures the delay from the swap; the ball is read before the frame is drawn
        lead = proj.latency + self._swap_lag if tracking else 0.0
        bounce = self.bounce
        if bounce is not None:              # sfere's own ball, in the picture's coordinates
            cfg = self.settings["bounce"]
            ball = bounce.ball(t, self.scenes.size[0] / max(self.scenes.size[1], 1),
                               float(cfg.get("speed", 0.5)), self.music_bpm() if cfg.get("follow_tempo", True) else 0.0,
                               motion=self.motion)
        else:
            ball = self.engine.ball(t, raw=tracking, lead=lead)
        audio = self.engine.audio.state(t)
        self.last_ball, self.last_audio = ball, audio
        if bounce is not None:
            from .bounce import to_canvas
            self.scenes.ball_mapper = to_canvas
        else:
            if tracking:
                proj.follow_ball(ball, dt)      # a point of view that follows the ball (pov_follow)
            self.scenes.ball_mapper = proj.ball_to_canvas if tracking else None
        self.scenes.palette_filter = proj.palette_filter(self.engine.tracker.config)
        if not self.freeze or self.last_tex is None:
            self.last_tex = self.scenes.render(t - self.t0, dt, ball, audio)
        self._cycle_scenes(time.monotonic())
        self.motion.update(time.monotonic())
        if self.recording or self.vcam:
            self._feed_outputs(time.monotonic())
        fw, fh = glfw.get_framebuffer_size(self.out_win)
        pattern = None
        if proj.drives_output:
            pattern = proj.tick(time.monotonic())
            self._draw_projection(pattern, ball, t, dt, (max(fw, 1), max(fh, 1)))
        else:
            if self.panels.current_tab == "Projection":      # the tab's preview, of what mapping would do
                self._draw_projection(None, ball, t, dt, (max(fw, 1), max(fh, 1)), to_screen=False)
            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, fw, fh)
            self.ctx.disable(moderngl.BLEND)
            rw, rh = self.last_tex.size
            win_a, img_a = fw / max(fh, 1), rw / rh
            scale = (img_a / win_a, 1.0) if img_a < win_a else (1.0, win_a / img_a)
            self.gl.draw_quad(self.p_out, src=self.last_tex, scale=scale, debug=int(self.debug),
                              ball=(self._ball_uv[0], self._ball_uv[1], ball.visible), beat=float(audio.beat))
        if proj.drives_output:
            # Wait for the GPU: no frames queue up between here and the wall (each is a frame more
            # delay for the disc over the ball), the lag measured below includes drawing the frame,
            # and the setup measures the delay the show will have.
            self.ctx.finish()
        glfw.swap_buffers(self.out_win)
        swapped = time.monotonic()
        self._swap_lag += (min(swapped - t, 0.1) - self._swap_lag) * 0.1
        if pattern is not None:
            proj.shown(swapped)

    def _draw_projection(self, pattern, ball, now: float, dt: float, size: tuple[int, int], to_screen: bool = True):
        """The projector's picture (sfere/projection/output.py): a setup pattern, or the scene through
        the corner pin with the masks, the dark disc over the ball and the color guard. The
        Projection tab gets a copy, always with the guides."""
        proj, cfg = self.projection, self.engine.tracker.config
        if pattern is not None:
            kind, what = pattern
            u = {"source": 3, "solid": what} if kind == "solid" else {"source": 2, "card": what, "card_nearest": True}
        else:
            if self.bounce is not None:     # no ball in front of the wall to keep the light off
                proj._update_dim(ball, dt)
                proj.last_mask, seg, shape = None, (0.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)
            else:
                seg, shape = proj.ball_mask(self.engine, ball, now, dt, size, self._swap_lag)
            card = proj.card(size)
            u = {"source": 1 if card is not None else 0, "card": card,
                 "warp_inv": proj.warp_inv, "view": proj.view,
                 "masks": proj.cfg.get("masks") or None, "mask_aspect": size[0] / size[1],
                 "allow": proj.allowed(),
                 "seg": seg, "shape": shape, "guard": [b.as_uniform() for b in proj.bands(cfg)], "dim": proj.dim,
                 "mark_color": proj.mark_color(cfg)}
            if self.debug and proj.last_ball_proj is not None:
                u["marker"] = (float(proj.last_ball_proj[0]), float(proj.last_ball_proj[1]), 18.0, 1.0)
        guides = proj.guides_image(size[0] / size[1]) if pattern is None else None
        if to_screen:
            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, *size)
            self.projector.draw(size, self.last_tex, overlay=guides if proj.guides else None, **u)
        if self.panels.current_tab == "Projection":
            pw = min(960, size[0])
            ph = max(16, int(round(pw * size[1] / size[0])))
            if self._proj_preview is None or self._proj_preview.size != (pw, ph):
                if self._proj_preview is not None:
                    self._proj_preview.release()
                self._proj_preview = self.gl.target((pw, ph), dtype="f1")
            self._proj_preview.use()
            self.ctx.viewport = (0, 0, pw, ph)
            if "shape" in u:     # the disc's outline in the preview, sized for it
                r, f, a, o = u["shape"]
                k = pw / size[0]
                u = {**u, "shape": (r * k, f * k, a, 1.5 if o or proj.tracking else 0.0)}
            self.projector.draw((pw, ph), self.last_tex, overlay=guides, **u)
            self.ctx.screen.use()

    @property
    def _ball_uv(self):
        from .scenes import map_ball
        b = self.last_ball
        if self.bounce is not None:           # already in the picture's coordinates
            return b.x, 1.0 - b.y
        sb = map_ball(b, self.scenes.size[0] / self.scenes.size[1], self.scenes.cam_aspect, self.scenes.aspect_mode)
        u, v = sb.u, sb.v
        if self.scenes.flip[0] < 0:
            u = 1 - u
        if self.scenes.flip[1] < 0:
            v = 1 - v
        return u, v

    def render_control(self):
        glfw = self.glfw
        glfw.make_context_current(self.ctl_win)
        if self.engine.preview is not None:
            img = self.engine.preview
            if self.panels.show_mask and self.engine.preview_mask is not None:
                img = img.copy()
                img[self.engine.preview_mask > 0] = (0, 255, 0)
            if self.engine.mirror:
                img = img[:, ::-1]
            self.cam_tex.write(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).tobytes())
        self.ui.new_frame()
        self.panels.draw()
        fw, fh = glfw.get_framebuffer_size(self.ctl_win)
        self.ctx_ui.screen.use()
        self.ctx_ui.viewport = (0, 0, fw, fh)
        self.ctx_ui.clear(0.08, 0.08, 0.1)
        self.ui.render()
        if self._ui_shot is not None:   # read before the swap: the back buffer is undefined after it
            self._ui_shot = np.frombuffer(self.ctx_ui.screen.read(viewport=(0, 0, fw, fh), components=3),
                                          np.uint8).reshape(fh, fw, 3)[::-1].copy()
        glfw.swap_buffers(self.ctl_win)

    def start_clock(self):
        self.t0 = self._last = self._fps_t = time.monotonic()
        self._frames = 0

    def frame(self) -> bool:
        """One iteration: events, output, control, pacing. False when a window was closed."""
        glfw = self.glfw
        if glfw.window_should_close(self.out_win) or glfw.window_should_close(self.ctl_win):
            return False
        glfw.poll_events()
        self.control.poll()
        if self._monitors_changed:
            self._handle_monitor_change()
        self._frame_count += 1
        if self._frame_count == 3:
            self._place_at_start()
        if self._setup_at is not None and time.monotonic() >= self._setup_at:
            try:
                self._begin_projection_setup()
            except Exception as e:       # the setup failing to start mustn't end the show
                self._setup_at = None
                self.projection.calibrator = None
                self.projection.last_result, self.projection.last_failed = f"The setup didn't start: {e}", True
        now = time.monotonic()
        dt = min(0.1, max(1e-4, now - self._last))
        self._last = now
        t_start = time.perf_counter()
        self.render_output(now, dt)
        self.render_control()
        self.frame_ms = (time.perf_counter() - t_start) * 1000
        self._frames += 1
        if now - self._fps_t >= 1.0:
            self.fps = self._frames / (now - self._fps_t)
            self._frames, self._fps_t = 0, now
        # Pace by deadlines so the average rate is exact; after a slow frame, start over from now
        # rather than rushing to catch up.
        self._deadline = max(self._deadline + 1.0 / self.target_fps(), now)
        wait = self._deadline - time.monotonic()
        if wait > 0.001:
            time.sleep(wait - 0.0005)
        return True

    def run(self):
        self.start_clock()
        capture_dir = Path(self.args.capture) if self.args.capture else None
        self._ui_shot = False if capture_dir else None
        if capture_dir:
            capture_dir.mkdir(parents=True, exist_ok=True)
        shots, next_shot = 0, self.t0 + 1.0
        try:
            while self.frame():
                now = time.monotonic()
                if capture_dir and now >= next_shot:
                    self._capture(capture_dir, shots)
                    shots += 1
                    next_shot = now + self.args.capture_every
                if self.args.duration and now - self.t0 > self.args.duration:
                    break
        finally:
            self.close()

    def _capture(self, d: Path, i: int):
        tex = self.last_tex
        img = np.frombuffer(tex.read(), np.uint8).reshape(tex.height, tex.width, 4)[::-1, :, :3]
        cv2.imwrite(str(d / f"output_{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if isinstance(self._ui_shot, np.ndarray):
            cv2.imwrite(str(d / f"control_{i:03d}.png"), cv2.cvtColor(self._ui_shot, cv2.COLOR_RGB2BGR))
        self._ui_shot = False   # ask render_control for a fresh one
        a, b = self.last_audio, self.last_ball
        with open(d / "log.txt", "a") as f:
            f.write(f"{i} t={time.monotonic() - self.t0:.1f} fps={self.fps:.1f} frame_ms={self.frame_ms:.2f} "
                    f"scene_ms={self.scenes.last_frame_ms:.2f} track_ms={self.engine.tracker.last_ms:.2f} "
                    f"cam_fps={self.engine.capture.fps:.1f} ball={b.state}({b.x:.2f},{b.y:.2f}) "
                    f"bpm={a.bpm:.1f} locked={a.locked} beats={a.beat_count} render={self.scenes.size} "
                    f"scene={self.scenes.current.name} fullscreen={self.fullscreen_monitor}\n")

    def close(self):
        # Gone from the screen at once: what follows (encoders flushing, the camera restored)
        # can take a few seconds, and a window that stops answering looks like a crash.
        for win in (self.out_win, self.ctl_win):
            self.glfw.hide_window(win)
        self.glfw.poll_events()
        try:
            s = self.settings
            cfg = self.engine.tracker.config
            s["tracking"].update(hue=cfg.hue, hue_tolerance=cfg.hue_tolerance, min_saturation=cfg.min_saturation,
                                 min_value=cfg.min_value, exclusion=[list(r) for r in cfg.exclusion],
                                 profile=cfg.profile)
            if not self.args.audio_file and self.args.audio is None:
                s["audio"]["sources"] = [k for k, v in self.engine.audio.sources.items() if v.kind != "file"]
                s["audio"]["gains"] = {k: v.gain for k, v in self.engine.audio.sources.items() if v.kind != "file"}
            if self.args.video is None:
                s["camera"]["mirror"] = self.engine.mirror
            s.pop("scene_layers", None)     # now in scenes.json
            s["scene"] = self.scenes.current.name
            s["output"]["aspect"] = self.scenes.aspect_mode
            s["output"]["flip_x"], s["output"]["flip_y"] = self.scenes.flip[0] < 0, self.scenes.flip[1] < 0
            if not self.args.no_save:
                settings_mod.save(s)
                self.save_scenes()
        finally:
            self.control.close()
            self.stop_set()
            self.stop_recording()
            # wait only until each recording's finishing process runs; it completes on its own
            for t in self.finishing:
                t.recording.launched.wait(60)
            if self.vcam:
                self.vcam.close()
            self.engine.frame_hook = None
            self.engine.close()
            self.glfw.terminate()
