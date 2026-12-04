"""Control-window panels (Dear ImGui): camera & calibration, audio sources, scenes, output, debug, help.

Touch mode (sfere/touch.py) scales every control up, scrolls when a finger is dragged up or
down, and has buttons for everything the keyboard shortcuts do.
"""
from __future__ import annotations

import colorsys
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from .audio.sources import DEFAULT_MONITOR, FileSource, list_sources
from .camera import camera_controls_from_settings, camera_modes, list_cameras, same_device
from .projection import M_PER_IN, length
from .fx.builtin import BUILTIN
from .fx.shaders import ShaderEffect
from .render.post import DEFAULT_POST
from .scenes import BIND_SOURCES, Missing
from .touch import touch_mode, wants_xwayland

TABS = ["Camera", "Projection", "Audio", "Music", "Scenes", "Output", "Debug", "Help"]
GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guide.md"
ACCENT = (0.35, 0.25, 0.7, 1)
RECORDING = (0.75, 0.15, 0.15, 1)
# style sizes scaled with the display and touch mode, from ImGui's defaults
SIZES = ("window_padding", "frame_padding", "item_spacing", "item_inner_spacing", "cell_padding", "indent_spacing",
         "scrollbar_size", "grab_min_size", "separator_text_padding", "frame_rounding", "grab_rounding",
         "tab_rounding", "scrollbar_rounding")
TOUCH_SIZES = 1.9   # padding and spacing: a button about 9 mm tall on a 13" panel
TOUCH_FONT = 1.35


class Panels:
    def __init__(self, app):
        self.app = app
        self.imgui = app.imgui
        self.current_tab = None
        self._force = ("Scenes", 2)     # (tab, frames left): ImGui needs the request on consecutive frames
        self.show_mask = True
        self.drag_start = None
        self.sources_cache = []
        self.sources_at = 0.0
        self.calib_msg = ""
        self.file_path = ""
        self.layer_search = ""
        self._ranges, self._ranges_at, self._ranges_dev = {}, 0.0, None
        self._cams, self._cams_at, self._modes = [], -10.0, {}
        self.touch = app.touch
        style = self.imgui.get_style()
        self._base = {k: getattr(style, k) for k in SIZES}
        self._base = {k: (self.imgui.ImVec2(v.x, v.y) if hasattr(v, "x") else v) for k, v in self._base.items()}
        self._base_drag = self.imgui.get_io().mouse_drag_threshold
        self._style_key = None
        self.dpi = self.scale = 1.0
        self._gesture = None          # touch: None, "control", or the key of the window being scrolled
        self._pressed_value = None    # touch: (slider label, value before the press)
        self._guide = None
        self.genre_probe = ""         # result of the genre editor's "Try the search"
        self.videos = None            # recordings.Video list, loaded when the picker opens
        self.video_sel = -1
        self.renaming = None          # the new name being typed, while renaming a scene
        self.rename_msg = ""
        self.drag_button = 0
        self.drag_makes = "zone"      # what a drag on the camera view draws: "zone" or "crop"
        self.proj_msg = ""            # Projection tab: a problem starting the setup
        self.proj_drag = None         # (view, corner) being dragged
        self.proj_press = None        # (view, x, y) where a press in a view started
        self.mask_drawing = False
        self.proj_guides = True       # show the guides on the projection while this tab is open
        self.lens_preview = False     # the camera's picture straightened, in the Projection tab
        self.big_steps = False
        self.scroll_request = None    # scroll the tab to this (agent screenshots of a long tab)

    # ---------------------------------------------------------------- style and touch
    def _apply_style(self):
        """Scale the UI for the display and for fingers. Under XWayland the window is in device
        pixels, so the monitor's scale is applied here; on Wayland the compositor does it."""
        im, glfw, win = self.imgui, self.app.glfw, self.app.ctl_win
        ww, _ = glfw.get_window_size(win)
        fw, _ = glfw.get_framebuffer_size(win)
        cs = glfw.get_window_content_scale(win)[0]
        dpi = max(1.0, round(cs * ww / fw, 2)) if ww > 0 and fw > 0 else self.dpi
        if (dpi, self.touch) == self._style_key:
            return
        self._style_key = (dpi, self.touch)
        k = dpi * (TOUCH_SIZES if self.touch else 1.0)
        style = im.get_style()
        for name, v in self._base.items():
            setattr(style, name, im.ImVec2(v.x * k, v.y * k) if hasattr(v, "x") else v * k)
        style.touch_extra_padding = im.ImVec2(4 * dpi, 4 * dpi) if self.touch else im.ImVec2(0, 0)
        style.font_scale_dpi = dpi
        style.font_scale_main = TOUCH_FONT if self.touch else 1.0
        im.get_io().mouse_drag_threshold = self._base_drag * k
        self.dpi, self.scale = dpi, k

    @property
    def ranges(self) -> dict:
        """The webcam's controls and their ranges, read once it's there (it may be plugged in after
        sfere starts); tried again every few seconds until then."""
        ctl = self.app.engine.controls
        if ctl is not None and ctl.device != self._ranges_dev:       # another webcam
            self._ranges, self._ranges_at, self._ranges_dev = {}, 0.0, ctl.device
        if not self._ranges and ctl and ctl.available and time.monotonic() - self._ranges_at > 3.0:
            self._ranges_at = time.monotonic()
            self._ranges = ctl.ranges()
        return self._ranges

    def px(self, v: float) -> float:
        """A fixed widget size, scaled like the rest of the UI."""
        return v * self.scale

    def _touch_scroll(self, key: str):
        """Touch mode: a finger dragged mostly up or down scrolls this window, even when it
        started on a button or slider (which is then cancelled); a sideways drag goes to the
        control under it. The scroll bar moves with the finger, as if dragging it. Call before
        ending the window."""
        im = self.imgui
        if not self.touch:
            return
        if not im.is_mouse_down(0):
            self._gesture = self._pressed_value = None
            return
        if self._gesture is None and im.is_mouse_dragging(0) \
                and im.is_window_hovered(im.HoveredFlags_.allow_when_blocked_by_active_item):
            d = im.get_mouse_drag_delta(0)
            self._gesture = key if abs(d.y) > 1.5 * abs(d.x) else "control"
            if self._gesture == key and im.is_any_item_active():
                im.internal.clear_active_id()
        if self._gesture == key:
            im.set_scroll_y(im.get_scroll_y() + im.get_io().mouse_delta.y)

    def _slider(self, label, v, lo, hi, fmt=None):
        """slider_float / slider_int. In touch mode a slider jumps to the finger, so if that
        press turns into a scroll, the value it had before comes back."""
        im = self.imgui
        if isinstance(v, int) and isinstance(lo, int):
            ch, nv = im.slider_int(label, v, lo, hi, fmt or "%d")
        else:
            ch, nv = im.slider_float(label, float(v), float(lo), float(hi), fmt or "%.3f")
        if self.touch:
            if im.is_item_activated():
                self._pressed_value = (label, v)
            elif self._pressed_value and self._pressed_value[0] == label and self._gesture not in (None, "control"):
                ch, nv = True, self._pressed_value[1]
                self._pressed_value = None
        return ch, nv

    def _flow_begin(self):
        im = self.imgui
        self._flow_right = im.get_cursor_screen_pos().x + im.get_content_region_avail().x
        self._flow_first = True

    def _button(self, label: str, on: bool = False) -> bool:
        """A button in a row that wraps (after _flow_begin); highlighted when `on`."""
        im = self.imgui
        st = im.get_style()
        w = im.calc_text_size(label, True).x + 2 * st.frame_padding.x
        if not self._flow_first and im.get_item_rect_max().x + st.item_spacing.x + w <= self._flow_right:
            im.same_line()
        self._flow_first = False
        if on:
            im.push_style_color(im.Col_.button, ACCENT)
        pressed = im.button(label)
        if on:
            im.pop_style_color()
        return pressed

    # ---------------------------------------------------------------- layout
    def draw(self):
        im, app = self.imgui, self.app
        self._apply_style()
        io = im.get_io()
        im.set_next_window_pos((0, 0))
        im.set_next_window_size((io.display_size.x, io.display_size.y))
        flags = im.WindowFlags_.no_title_bar | im.WindowFlags_.no_resize | im.WindowFlags_.no_move | im.WindowFlags_.no_collapse
        im.begin("sfere", None, flags)
        a, b = app.last_audio, app.last_ball
        im.text(f"{app.fps:5.1f} fps   frame {app.frame_ms:4.1f} ms   scene: {app.scenes.current.name}   "
                f"ball: {b.state}   tempo: {a.bpm:.1f} BPM{' (locked)' if a.locked else ''}")
        im.same_line()
        im.progress_bar(float(a.beat), (self.px(60), 0), "beat")
        # preview of the output, then the show controls: everything the keys do, as buttons
        avail = im.get_content_region_avail()
        pw = min(420.0 * self.dpi, avail.x * 0.42)
        ph = pw * app.last_tex.height / app.last_tex.width
        im.image(im.ImTextureRef(app.preview_id(app.last_tex)), (pw, ph), (0, 1), (1, 0))
        im.same_line()
        im.begin_group()
        self._flow_begin()
        fs = app.fullscreen_monitor
        if self._button("Leave fullscreen (Esc)" if fs else "Fullscreen (F)", bool(fs)):
            app.toggle_fullscreen()
        if len(app.monitors()) > 1 and self._button("Next display (Shift+F)"):
            app.next_monitor()
        if self._button("Black out (B)", app.scenes.blackout_target > 0.5):
            app.toggle_blackout()
        if self._button("Freeze (Space)", app.freeze):
            app.freeze = not app.freeze
        if self._button("Resume rendering (P)###pause" if app.paused else "Pause rendering (P)###pause", app.paused):
            app.toggle_pause()
        if im.is_item_hovered():
            im.set_tooltip("Stops drawing the output altogether (the GPU rests; the projector keeps the last frame).\n"
                           "Black out (B) first for a dark wall.")
        if self._button("Tap tempo (T)"):
            app.tap_tempo()
        if self._button("Mirror (M)", app.engine.mirror):
            app.engine.mirror = not app.engine.mirror
        if self._button("Bouncing ball (O)", app.bounce is not None):
            app.toggle_bounce()
        if im.is_item_hovered():
            im.set_tooltip("sfere's own ball, moving through harmonic shapes instead of the tracked one:\n"
                           "a new shape at random each time it comes on")
        dj = app.dj
        playing = dj.playing if dj else None
        label = (f"DJ set: {dj.tempo:.0f} BPM (J)###dj" if playing else "DJ set: starting (J)###dj") if dj \
            else "DJ set (J)###dj"
        if self._button(label, dj is not None):
            app.toggle_set()
        cyc = app.cycle
        label = f"Cycle: next in {cyc.remaining(time.monotonic()):.0f} s (A)###cycle" if cyc.enabled \
            else "Cycle scenes (A)###cycle"
        if self._button(label, cyc.enabled):
            app.toggle_cycle()
        rec = app.recording
        label = f"Stop recording {_clock(rec.elapsed)} (R)###record" if rec else "Record (R)###record"
        if rec:
            im.push_style_color(im.Col_.button, RECORDING)
        if self._button(label):
            app.toggle_recording()
        if rec:
            im.pop_style_color()
        if app.bounce is not None:
            self._bounce_controls()
        im.spacing()
        self._scene_combo()
        for msg in app.scenes.messages[-4:]:
            im.text_colored((1, 0.7, 0.3, 1), msg[:110])
        im.end_group()
        app.projection.guides = False       # the Projection tab turns them on while it's open
        if im.begin_tab_bar("tabs"):
            force, left = self._force or (None, 0)
            for name in TABS:
                flags = im.TabItemFlags_.set_selected if force == name else 0
                opened, _ = im.begin_tab_item(name, None, flags)
                if opened:
                    self.current_tab = name
                    im.begin_child("##body")    # only the tab's contents scroll
                    getattr(self, f"tab_{name.lower()}")()
                    if self.scroll_request is not None:
                        im.set_scroll_y(min(float(self.scroll_request), im.get_scroll_max_y()))
                        self.scroll_request = None
                    self._touch_scroll("body")
                    im.end_child()
                    im.end_tab_item()
            self._force = (force, left - 1) if left > 1 else None
            im.end_tab_bar()
        im.end()

    def show_tab(self, name: str):
        self._force = (name, 2)

    # ---------------------------------------------------------------- camera
    def tab_camera(self):
        im, app, eng = self.imgui, self.app, self.app.engine
        cfg = eng.tracker.config
        cam = app.settings["camera"]
        src = Path(eng.video).name if eng.video else (self._camera_label() or f"webcam {eng.capture.source}")
        im.text(f"Source: {src}{'  + its music' if eng.audio_file else ''}   {eng.capture.status}   "
                f"{eng.capture.fps:.1f} fps   tracking {eng.tracker.last_ms:.2f} ms   profile: {eng.tracker.active_profile}")
        self._camera_controls(cam)
        self._video_picker()
        w = min(640.0 * self.dpi, im.get_content_region_avail().x)
        h = w * 9 / 16
        p0 = im.get_cursor_screen_pos()
        # a button the size of the view, so a drag on it draws a zone instead of scrolling
        im.invisible_button("##camview", (w, h), im.ButtonFlags_.mouse_button_left | im.ButtonFlags_.mouse_button_right)
        activated = im.is_item_activated()
        mp = im.get_mouse_pos()
        nx, ny = (mp.x - p0.x) / w, (mp.y - p0.y) / h
        dl = im.get_window_draw_list()
        dl.add_image(im.ImTextureRef(app.cam_tex_id), p0, im.ImVec2(p0.x + w, p0.y + h))
        # zones and the crop are kept in frame coordinates; the view is zoomed and maybe mirrored
        def rect_on_view(r, color, thickness):
            (ax, bx), (ay, by) = eng.frame_to_view(np.array([r[0], r[2]]), np.array([r[1], r[3]]))
            dl.add_rect((p0.x + min(ax, bx) * w, p0.y + min(ay, by) * h), (p0.x + max(ax, bx) * w, p0.y + max(ay, by) * h),
                        im.get_color_u32(color), 0.0, thickness)
        for r in cfg.exclusion:
            rect_on_view(r, (1, 0.3, 0.3, 1), 2.0)
        if cam.get("crop"):
            rect_on_view(cam["crop"], (0.3, 0.8, 1, 1), 2.0)
        # tap or click: calibrate on the ball; drag (either button): an exclusion zone, or the crop
        if activated:
            self.drag_start = (nx, ny)
            self.drag_button = 0 if im.is_mouse_down(0) else 1
            self._gesture = "control"
        if self.drag_start is not None:
            sx, sy = self.drag_start
            io, btn = im.get_io(), self.drag_button
            moved = io.mouse_drag_max_distance_sqr[btn] > io.mouse_drag_threshold ** 2
            if moved:
                dl.add_rect((p0.x + sx * w, p0.y + sy * h), (mp.x, mp.y), im.get_color_u32((1, 1, 0, 1)), 0.0, 1.0)
            if im.is_mouse_released(btn):
                if moved:
                    ax, ay = eng.view_to_frame(min(max(sx, 0), 1), min(max(sy, 0), 1))
                    bx, by = eng.view_to_frame(min(max(nx, 0), 1), min(max(ny, 0), 1))
                    x0, x1 = sorted((ax, bx))
                    y0, y1 = sorted((ay, by))
                    if x1 - x0 > 0.005 and y1 - y0 > 0.005:
                        r = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
                        if self.drag_makes == "crop":
                            cam["crop"] = r
                            self.drag_makes = "zone"
                        else:
                            cfg.exclusion = cfg.exclusion + [r]
                elif btn == 0:
                    res = eng.calibrate_at(sx, sy)
                    self.calib_msg = (f"Calibrated: hue {res['hue']:.0f}°, saturation ≥ {res['min_saturation']:.2f}, "
                                      f"brightness ≥ {res['min_value']:.2f}") if res else "Nothing bright there"
                self.drag_start = None
        im.text_disabled("Tap or click the ball to calibrate its color.  Drag a box over a reflection to exclude it."
                         if self.drag_makes == "zone" else "Drag a box around the area the ball can be in.")
        if self.calib_msg:
            im.text(self.calib_msg)
        im.separator_text("The ball's color")
        _, self.show_mask = im.checkbox("Show detection mask (green)", self.show_mask)
        profiles = ["auto", "dark", "lit"]
        ch, i = im.combo("Tracking profile", profiles.index(cfg.profile), profiles)
        if ch:
            cfg.profile = profiles[i]
            if cfg.profile != "auto":
                eng.tracker.active_profile = cfg.profile
        _, cfg.hue = self._slider("Ball hue (°)", cfg.hue, 0.0, 360.0, "%.0f")
        _, cfg.hue_tolerance = self._slider("Hue tolerance", cfg.hue_tolerance, 3.0, 60.0, "%.0f")
        _, cfg.min_saturation = self._slider("Min saturation", cfg.min_saturation, 0.0, 1.0)
        _, cfg.min_value = self._slider("Min brightness (dark stage)", cfg.min_value, 0.0, 1.0)
        if cfg.exclusion:
            im.text(f"Exclusion zones: {len(cfg.exclusion)}")
            im.same_line()
            if im.button("Clear zones"):
                cfg.exclusion = []

    def _camera_controls(self, cam: dict):
        """Everything that changes the camera's picture, together: exposure, gain, focus, the camera's
        own zoom/pan/tilt, mirror, digital zoom and crop."""
        im, eng = self.imgui, self.app.engine
        im.separator_text("Camera")
        self._camera_picker(cam)
        if eng.controls and eng.controls.available:
            for key, label in (("exposure", "exposure_time_absolute"), ("gain", "gain")):
                lo, hi = self.ranges.get(label, (0, 255))
                cur = cam.get(key)
                if cur is None:
                    cur = eng.controls.get([label]).get(label, lo)
                ch, v = self._slider(f"{key.capitalize()}", int(cur), int(lo), int(min(hi, 600 if key == "exposure" else hi)))
                if ch:
                    cam[key] = v
                    eng.controls.set({label: v})
            lo, hi = self.ranges.get("focus_absolute", (0, 250))
            cur = cam.get("focus")
            ch, on = im.checkbox("Fixed focus", cur is not None)
            if im.is_item_hovered():
                im.set_tooltip("Off: wherever autofocus was when sfere started. 0 is far (a wall several meters away).")
            if ch:
                cam["focus"] = (eng.controls.get(["focus_absolute"]).get("focus_absolute", 0) if on else None)
                if on:
                    eng.controls.set({"focus_automatic_continuous": 0, "focus_absolute": cam["focus"]})
            if cam.get("focus") is not None:
                ch, v = self._slider("Focus (0 far, 250 near)", int(cam["focus"]), int(lo), int(hi))
                if ch:
                    cam["focus"] = v
                    eng.controls.set({"focus_automatic_continuous": 0, "focus_absolute": v})
            if im.button("Apply dark-stage preset"):
                eng.controls.set(camera_controls_from_settings(cam))
            self._camera_hw_zoom(cam)
            im.text_disabled("The camera's own settings are put back when sfere exits.")
        _, eng.mirror = im.checkbox("Mirror", eng.mirror)
        self._zoom_and_crop(cam)

    def _camera_label(self) -> str | None:
        eng = self.app.engine
        if eng.video is not None:
            return None
        return next((c["name"] for c in self._webcams() if same_device(c["path"], eng.capture.source)), None)

    def _webcams(self) -> list[dict]:
        """The webcams connected, looked for again every few seconds (plugged in or out)."""
        now = time.monotonic()
        if now - self._cams_at > 3.0:
            self._cams, self._cams_at = list_cameras(), now
        return self._cams

    def _camera_picker(self, cam: dict):
        """Which webcam, and which of its modes (size and frame rate)."""
        im, eng = self.imgui, self.app.engine
        cams = self._webcams()
        current = eng.capture.source if eng.video is None else cam["device"]
        idx = next((i for i, c in enumerate(cams) if same_device(c["path"], current)), -1)
        label = f"{cams[idx]['name']} ({cams[idx]['device']})" if idx >= 0 else (
            "no webcam connected" if not cams else f"{current} (not connected)")
        im.set_next_item_width(min(self.px(420), im.get_content_region_avail().x * 0.7))
        if im.begin_combo("Webcam", label):
            for i, c in enumerate(cams):
                if im.selectable(f"{c['name']} ({c['device']})##cam{i}", i == idx)[0] and i != idx:
                    eng.set_camera(c["path"])
                    self._modes.pop(c["device"], None)
            im.end_combo()
        if eng.camera_note:
            im.push_style_color(im.Col_.text, (1, 0.6, 0.3, 1))
            im.text_wrapped(eng.camera_note + ". Pick it above to keep it.")
            im.pop_style_color()
        if idx < 0:
            return
        dev = cams[idx]["device"]
        if dev not in self._modes:
            self._modes[dev] = camera_modes(dev)
        modes = self._modes[dev]
        if not modes:
            return
        size = (int(cam.get("width", 1280)), int(cam.get("height", 720)))
        fps = float(cam.get("fps", 30))

        def name(m):
            return f"{m[0]}×{m[1]}, {m[2]:g} fps"
        cur = next((m for m in modes if (m[0], m[1]) == size and abs(m[2] - fps) < 0.5), None)
        im.set_next_item_width(min(self.px(420), im.get_content_region_avail().x * 0.7))
        if im.begin_combo("Picture", name(cur) if cur else f"{size[0]}×{size[1]}, {fps:g} fps (not offered)"):
            for i, m in enumerate(modes):
                if m[2] < 25:                   # too slow to follow a ball
                    continue
                if im.selectable(f"{name(m)}##mode{i}", m == cur)[0] and m != cur:
                    eng.set_camera(cams[idx]["path"], m)
            im.end_combo()
        if im.is_item_hovered():
            im.set_tooltip("A higher frame rate follows the ball more closely and with less delay. Larger pictures\n"
                           "cost more to decode; the tracker works on a small copy either way.")
        exp = cam.get("exposure")
        if exp and eng.video is None and exp / 10000 > 1.0 / max(fps, 1):
            im.push_style_color(im.Col_.text, (1, 0.6, 0.3, 1))
            im.text_wrapped(f"The exposure ({exp / 10:.1f} ms) is longer than a frame at {fps:g} fps "
                            f"({1000 / fps:.1f} ms): the camera will send fewer frames. Lower it to "
                            f"{int(10000 / fps)} or less.")
            im.pop_style_color()

    def _zoom_and_crop(self, cam: dict):
        """Digital zoom (more of the tracker's pixels on the ball) and the crop (where the ball can be)."""
        im, eng = self.imgui, self.app.engine
        ch, z = self._slider("Digital zoom", float(cam.get("zoom") or 1.0), 1.0, 4.0, "%.2fx")
        if ch:
            cam["zoom"] = round(z, 2)
        if im.is_item_hovered():
            im.set_tooltip("The tracker looks at part of the picture, scaled up: a small or far ball gets more pixels.\n"
                           "Calibration, zones and the projection setup are unaffected.")
        if float(cam.get("zoom") or 1.0) > 1.0:
            cx, cy = cam.get("zoom_center") or (0.5, 0.5)
            ch1, cx = self._slider("Zoom center, across", float(cx), 0.0, 1.0, "%.2f")
            ch2, cy = self._slider("Zoom center, down", float(cy), 0.0, 1.0, "%.2f")
            if ch1 or ch2:
                cam["zoom_center"] = [round(cx, 3), round(cy, 3)]
            b = eng.filter
            if b.state != "lost" and im.button("Center on the ball"):
                cam["zoom_center"] = [round(float(b.x[0]), 3), round(float(b.x[1]), 3)]
            im.same_line()
            if im.button("No zoom"):
                cam["zoom"], cam["zoom_center"] = 1.0, [0.5, 0.5]
        if im.button("Drag a crop on the view" if self.drag_makes == "zone" else "Cancel the crop drag"):
            self.drag_makes = "crop" if self.drag_makes == "zone" else "zone"
        if cam.get("crop"):
            im.same_line()
            if im.button("Clear the crop"):
                cam["crop"] = []
            im.same_line()
            im.text_disabled("the ball counts only inside the blue box")

    def _camera_hw_zoom(self, cam: dict):
        im, eng = self.imgui, self.app.engine
        ctl = eng.controls
        if ctl and ctl.available:
            hw = [(key, label, ctrl) for key, label, ctrl in (("hw_zoom", "Camera zoom", "zoom_absolute"),
                                                               ("hw_pan", "Camera pan", "pan_absolute"),
                                                               ("hw_tilt", "Camera tilt", "tilt_absolute"))
                  if ctrl in self.ranges]
            for key, label, ctrl in hw:
                lo, hi = self.ranges[ctrl]
                cur = cam.get(key)
                if cur is None:
                    cur = ctl.get([ctrl]).get(ctrl, lo)
                ch, v = self._slider(f"{label}##hw", int(cur), int(lo), int(hi))
                if ch:
                    cam[key] = v
                    ctl.set({ctrl: v})
            if hw:
                self._hint("The camera's own zoom and pan change what it sees: run the projection setup again after "
                           "changing them. Digital zoom below doesn't need that.")

    def _video_picker(self):
        """Play a recording or clip instead of the webcam (a sfere recording brings its music)."""
        im, eng = self.imgui, self.app.engine
        if not im.collapsing_header("Play a video instead of the webcam"):
            return
        if self.videos is None or im.button("Refresh"):
            from .recordings import list_videos
            self.videos = list_videos()
            self.video_sel = 0 if self.videos else -1
        im.same_line()
        im.begin_disabled(eng.video is None)
        if im.button("Back to the webcam"):
            eng.set_source(None)
        im.end_disabled()
        if not self.videos:
            im.text_disabled("No videos in ~/Videos/sfere or ~/Videos/Camera. Record one with Record (R).")
            return
        if im.begin_list_box("##videos", (-1, self.px(150))):
            for i, v in enumerate(self.videos):
                playing = eng.video == str(v.path)
                if im.selectable(("▶ " if playing else "   ") + v.label + f"##v{i}", i == self.video_sel)[0]:
                    self.video_sel = i
                if im.is_item_hovered() and im.is_mouse_double_clicked(0):
                    self._play_video(v)
            self._touch_scroll("videos")
            im.end_list_box()
        im.begin_disabled(not 0 <= self.video_sel < len(self.videos))
        if im.button("Play"):
            self._play_video(self.videos[self.video_sel])
        im.end_disabled()
        im.same_line()
        im.text_disabled("A sfere recording plays with the music recorded alongside it.")

    def _play_video(self, v):
        self.app.engine.set_source(str(v.path), str(v.audio) if v.audio else None)

    # ---------------------------------------------------------------- projection
    def tab_projection(self):
        """Front projection: the automatic setup, the picture on the wall (corner pin, masks), the
        dark disc over the ball, and keeping the ball's color out of the projection."""
        im, app = self.imgui, self.app
        proj, cfg = app.projection, app.projection.cfg
        proj.guides = self.proj_guides
        im.separator_text("Automatic setup")
        self._hint("The webcam on the projector must see the whole projection. The setup shows black, white, "
                   "markers and colors on the projector for ten to fifteen seconds: it finds where each projector "
                   "pixel lands, the delay from projector to camera, and which projected colors the camera "
                   "could take for the ball.")
        c = proj.calibrator
        if c is not None and c.state == "running":
            im.progress_bar(float(c.progress), (min(self.px(420), im.get_content_region_avail().x), 0), c.message)
            im.same_line()
            if im.button("Cancel##setup"):
                proj.cancel()
        elif app._setup_at is not None:
            im.text_disabled(f"Going fullscreen on {app.fullscreen_monitor or 'the projector'}…")
        else:
            if im.button("Run the automatic setup"):
                self.proj_msg = app.start_projection_setup()
            if proj.calibrated:
                im.same_line()
                if im.button("Forget the setup"):
                    im.open_popup("Forget the setup?")
            _, proj.cfg["steady_exposure"] = im.checkbox("Steady the projector's colors for the camera",
                                                         bool(proj.cfg.get("steady_exposure", True)))
            if im.is_item_hovered():
                im.set_tooltip("A DLP projector shows red, green and blue one after another. With a short exposure the\n"
                               "camera sees projected light as colored stripes, some of which look like the ball. The\n"
                               "setup then lengthens the exposure to whole turns of the color wheel (lowering the gain\n"
                               "to match) and reads the ball's color again.")
        set_with = ((proj.calib or {}).get("camera") or {}).get("name")
        now_name = self._camera_label()
        if proj.calibrated and set_with and now_name and set_with != now_name:
            im.push_style_color(im.Col_.text, (1, 0.6, 0.3, 1))
            im.text_wrapped(f"The setup was done with {set_with}; the webcam now is {now_name}. Run the setup again.")
            im.pop_style_color()
        for line, warn in ((proj.summary(), not proj.calibrated and bool(proj.load_error)),
                           (proj.last_result, proj.last_failed), (self.proj_msg, True)):
            if not line:
                continue
            if warn:
                im.push_style_color(im.Col_.text, (1, 0.6, 0.3, 1))
            im.text_wrapped(line)
            if warn:
                im.pop_style_color()
        if im.begin_popup_modal("Forget the setup?", None, im.WindowFlags_.always_auto_resize)[0]:
            im.text("Forget the measured mapping, delay and colors? The corners and masks stay.")
            if im.button("Forget"):
                proj.forget()
                im.close_current_popup()
            im.same_line()
            if im.button("Keep it"):
                im.close_current_popup()
            im.end_popup()
        self._proj_apart()
        ch, on = im.checkbox("Projection mapping", proj.on)
        if ch:
            cfg["enabled"] = on
        im.same_line()
        im.text_disabled("the picture through the corners and masks" + (
            "; the camera places the ball" if proj.calibrated else "; run the setup so the visuals land on the ball"))
        ch, on = im.checkbox("Test card", proj.test == "card")
        if ch:
            proj.test = "card" if on else None
        im.same_line()
        ch, on = im.checkbox("White", proj.test == "white")
        if ch:
            proj.test = "white" if on else None
        if im.is_item_hovered():
            im.set_tooltip("Light the wall white instead of the scene: the ball's disc and the masks show dark,\n"
                           "so you can see whether any light falls on the ball")
        im.same_line()
        _, self.proj_guides = im.checkbox("Show the guides on the projection", self.proj_guides)
        if im.is_item_hovered():
            im.set_tooltip("The picture's outline, its numbered corners, the masks and the ball's disc,\n"
                           "on the wall while this tab is open")
        self._proj_views()
        self._proj_surfaces()
        self._proj_lens()
        self._proj_pov()
        self._proj_picture()
        self._proj_ball()
        self._proj_colors()

    def _proj_apart(self):
        """The camera standing away from the projector: a setup near the lens, then one from the
        camera's place; the ball is then placed in 3D (sfere/projection/rig.py)."""
        im, app = self.imgui, self.app
        proj, cfg = app.projection, app.projection.cfg
        ch, on = im.checkbox("The camera stands away from the projector", bool(cfg.get("camera_apart")))
        if ch:
            cfg["camera_apart"] = on
        if im.is_item_hovered():
            im.set_tooltip("Seen from a camera a meter from the projector, the ball sits in front of a different\n"
                           "part of the wall than where the projector's light meets it. Two setups (one near the\n"
                           "lens, one from the camera's place) put camera, projector and wall in 3D, and the ball's\n"
                           "distance comes from its size.")
        if not cfg.get("camera_apart"):
            return
        im.indent()
        busy = proj.calibrating or app._setup_at is not None
        self._hint("1. Put the camera right beside the projector's lens, looking where the projector looks, and run "
                   "the setup near the lens (only the stripes, a few seconds). Again only if the projector moves.")
        im.begin_disabled(busy)
        if im.button("Set up near the lens"):
            self.proj_msg = app.start_projection_setup("lens")
        im.end_disabled()
        im.same_line()
        if proj.lens:
            im.text_disabled(f"done {proj.lens.get('time', '')}, the camera saw {proj.lens.get('seen', 0):.0%} "
                             "of the projection")
            im.same_line()
            if im.small_button("Forget##lens"):
                proj.forget_lens()
        else:
            im.text_disabled("not yet")
        self._hint("2. Put the camera at its place (it must still see the projection) and run the automatic "
                   "setup above. Again whenever the camera moves. Both need a surface that isn't flat, like the "
                   "corner of a room, or a box in front of the wall.")
        imperial = cfg.get("units", "metric") == "imperial"
        im.text("Units:")
        im.same_line()
        if im.radio_button("meters", not imperial):
            cfg["units"] = "metric"
        im.same_line()
        if im.radio_button("feet and inches", imperial):
            cfg["units"] = "imperial"
        imperial = cfg.get("units") == "imperial"
        dist = float(cfg.get("camera_distance_m", 0.9))
        if imperial:
            inches = dist / M_PER_IN
            ft, rest = int(inches // 12), inches - 12 * int(inches // 12)
            im.set_next_item_width(self.px(110))
            ch1, ft = im.input_int("ft##camdist", ft, 1, 1)
            im.same_line()
            im.set_next_item_width(self.px(130))
            ch2, rest = im.input_float("in: camera to the projector's lens", rest, 1.0, 3.0, "%.1f")
            if ch1 or ch2:
                cfg["camera_distance_m"] = round(min(max((max(ft, 0) * 12 + rest) * M_PER_IN, 0.05), 20.0), 4)
        else:
            im.set_next_item_width(self.px(160))
            ch, v = im.input_float("Camera to the projector's lens (m)", dist, 0.05, 0.25, "%.2f")
            if ch:
                cfg["camera_distance_m"] = min(max(v, 0.05), 20.0)
        mm = float(cfg.get("ball_diameter_mm", 80.0))
        im.set_next_item_width(self.px(160))
        ch, v = im.input_float("mm" if imperial else "The ball's diameter (mm)", mm, 1.0, 5.0, "%.0f")
        if imperial:        # balls are sold by the millimeter: both, kept together
            im.same_line()
            im.set_next_item_width(self.px(160))
            ch_in, v_in = im.input_float("in: the ball's diameter", mm / 25.4, 0.05, 0.25, "%.2f")
            if ch_in:
                ch, v = True, v_in * 25.4
        if ch:
            cfg["ball_diameter_mm"] = round(min(max(v, 10.0), 500.0), 1)
        im.same_line()
        im.begin_disabled(proj.rig is None)
        if im.button("Measure it at the wall"):
            self.proj_msg = proj.measure_ball_at_wall(app.last_ball)
        im.end_disabled()
        if im.is_item_hovered(im.HoveredFlags_.allow_when_disabled):
            im.set_tooltip("Hold the ball against the wall, inside the projection, and press: its distance is then\n"
                           "the wall's, so its size in the camera gives its diameter as the tracker reads it. This\n"
                           "also makes up for an error in the measured distance above.")
        im.set_next_item_width(self.px(160))
        hfov = float(cfg.get("camera_hfov_deg", 0.0))
        ch, v = im.input_float("The camera's field of view (°, 0 = measure)", hfov, 1.0, 5.0, "%.1f")
        if ch:
            cfg["camera_hfov_deg"] = min(max(v, 0.0), 170.0)
        text = proj.rig_text()
        if proj.rig is not None:
            im.text_wrapped(text)
            if proj._depth:
                im.text_disabled(f"The ball is {length(proj._depth, cfg.get('units', 'metric'))} from the camera")
        elif text and proj.calibrated:
            im.push_style_color(im.Col_.text, (1, 0.6, 0.3, 1))
            im.text_wrapped(f"Not in 3D yet: {text}. The ball is placed through the wall until then.")
            im.pop_style_color()
        im.unindent()

    def _proj_views(self):
        """The projector's picture and the camera's view side by side: drag a numbered corner in
        either; while drawing a mask, click to add its points."""
        im, app = self.imgui, self.app
        proj = app.projection
        avail = im.get_content_region_avail().x
        both = proj.calibrated and app.engine.preview is not None
        side_by_side = both and avail > 700 * self.dpi
        w = min(520 * self.dpi, (avail - im.get_style().item_spacing.x) / 2 if side_by_side else avail)
        tex = app._proj_preview
        if tex is not None:
            im.begin_group()
            im.text_disabled("The projector's picture")
            self._proj_view("proj", app.preview_id(tex.tex), tex.size[0] / tex.size[1], w, lambda x, y: (x, y),
                            lambda pts: pts, uv=((0, 1), (1, 0)))
            im.end_group()
        if both:
            if tex is not None and side_by_side:
                im.same_line()
            m, eng = proj.mapping, app.engine

            def to_proj(x, y):
                return tuple(m.cam_to_proj([eng.view_to_frame(x, y)])[0])

            def from_proj(pts):
                c = m.proj_to_cam(np.asarray(pts, np.float64).reshape(-1, 2))
                vx, vy = eng.frame_to_view(c[:, 0], c[:, 1])
                return np.c_[vx, vy]
            im.begin_group()
            im.text_disabled("What the camera sees")
            self._proj_view("cam", app.cam_tex_id, 16 / 9, w, to_proj, from_proj, camera=True)
            im.end_group()

    def _proj_view(self, name, tex_id, aspect, w, to_proj, from_proj, uv=((0, 0), (1, 1)), camera=False):
        im, app = self.imgui, self.app
        proj = app.projection
        h = w / aspect
        p0 = im.get_cursor_screen_pos()
        im.invisible_button(f"##view{name}", (w, h))
        activated, active, released = im.is_item_activated(), im.is_item_active(), im.is_item_deactivated()
        dl = im.get_window_draw_list()
        dl.add_image(im.ImTextureRef(tex_id), p0, im.ImVec2(p0.x + w, p0.y + h), im.ImVec2(*uv[0]), im.ImVec2(*uv[1]))
        mp = im.get_mouse_pos()
        nx, ny = min(max((mp.x - p0.x) / w, 0.0), 1.0), min(max((mp.y - p0.y) / h, 0.0), 1.0)

        def scr(pts):
            v = from_proj(pts)
            return [im.ImVec2(p0.x + float(x) * w, p0.y + float(y) * h) for x, y in v]

        def edges(poly, n=10):
            poly = np.asarray(poly, np.float64)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            return np.concatenate([a + (b - a) * t for a, b in zip(poly, np.roll(poly, -1, 0))])
        corners = proj.corners          # in the chosen eye's picture plane (the projector's own by default)
        handle_pts = proj.view_to_proj(corners)
        handles = [im.ImVec2(-1e5, -1e5) if not np.isfinite(q).all() else h
                   for q, h in zip(handle_pts, scr(np.nan_to_num(handle_pts, nan=0.0)))]
        if camera:      # the camera view draws its own guides (the projector's preview has them baked in)
            white, orange, yellow = (im.get_color_u32((1, 1, 1, 0.9)), im.get_color_u32((1, 0.55, 0.15, 1)),
                                     im.get_color_u32((1, 0.85, 0.2, 1)))
            closed = im.ImDrawFlags_.closed
            frame = proj.mapping.frame_in_camera()
            frame = np.c_[app.engine.frame_to_view(frame[:, 0], frame[:, 1])]
            dl.add_polyline([im.ImVec2(p0.x + x * w, p0.y + y * h) for x, y in frame],
                            im.get_color_u32((0.6, 0.6, 1, 0.8)), 1.0, closed)
            edge = edges(corners, 24)
            edge = proj.view_to_proj(np.vstack([edge, edge[:1]]))
            for run in np.split(edge, np.flatnonzero(~np.isfinite(edge).all(1))):
                run = run[np.isfinite(run).all(1)]
                if len(run) > 1:
                    dl.add_polyline(scr(run), white, 1.5, 0)
            for poly in proj.cfg.get("masks") or []:
                dl.add_polyline(scr(edges(poly)), orange, 1.5, closed)
            blue = im.get_color_u32((0.47, 0.67, 1, 0.9))
            for face, outline in proj.face_outlines():
                pts = scr(outline)
                dl.add_polyline(pts, blue, 1.5, closed)
                c = scr([outline.mean(0)])[0]
                dl.add_text(c, blue, f"S{face}")
            for i, q in enumerate(handles):
                dl.add_circle(q, self.px(7), yellow if i == proj.selected else white, 0, 2.0)
                dl.add_text(im.ImVec2(q.x + self.px(6), q.y + self.px(2)), white, str(i + 1))
            if proj.last_mask is not None:
                a, b, r = proj.last_mask
                ca = scr([a])[0]
                cam_px = proj.mapping.px_scale(proj.mapping.proj_to_cam([a])[0])
                rad = r * proj.mapping.proj_size[0] / max(cam_px, 1e-6) / proj.mapping.cam_size[0] * w
                dl.add_circle(ca, max(2.0, rad), im.get_color_u32((1, 0.3, 0.9, 1)), 0, 1.5)
            if proj.draft:
                pts = scr(proj.draft)
                dl.add_polyline(pts, orange, 1.5, 0)
                for q in pts:
                    dl.add_circle_filled(q, self.px(3), orange)
        # a press on a corner drags it; with "Draw a mask" on, a click adds a point
        if activated:
            self.proj_press = (name, nx, ny)
            self._gesture = "control"
            if not self.mask_drawing:
                d = [np.hypot(q.x - mp.x, q.y - mp.y) for q in handles]
                i = int(np.argmin(d))
                if d[i] < self.px(16):
                    self.proj_drag = (name, i)
                    proj.selected = i
        if active and self.proj_drag and self.proj_drag[0] == name:
            proj.set_corner(self.proj_drag[1], proj.proj_to_view(to_proj(nx, ny))[0])
        if released:
            press = self.proj_press
            if self.mask_drawing and press and press[0] == name and np.hypot((nx - press[1]) * w, (ny - press[2]) * h) < 6:
                proj.draft = proj.draft + [list(to_proj(nx, ny))]
            self.proj_drag = self.proj_press = None

    def _proj_lens(self):
        """The camera's lens: measured by the setup, set by hand, or taken as straight; and the
        camera's picture straightened to check it (sfere/projection/lens.py)."""
        im, app = self.imgui, self.app
        proj, cfg = app.projection, app.projection.cfg
        im.separator_text("The camera's lens")
        self._hint("A webcam's lens bows straight lines a little, most toward the picture's edges. Working in 3D "
                   "(camera apart) and making the picture for the camera's eye straighten it. The setup measures "
                   "it on the wall's flat faces.")
        mode = cfg.get("lens", "measured")
        for i, (key, label) in enumerate((("measured", "Measured"), ("manual", "By hand"), ("off", "Straight"))):
            if i:
                im.same_line()
            if im.radio_button(f"{label}##lens", mode == key):
                cfg["lens"] = key
        mode = cfg.get("lens", "measured")
        if mode == "measured":
            for which, name in (("here", "From the camera's place" if cfg.get("camera_apart") else "Measured"),
                                ("lens", "Near the projector's lens")):
                if which == "lens" and not (cfg.get("camera_apart") and proj.lens):
                    continue
                m = proj.lens_measured(which)
                if m is None:
                    if proj.calibrated:
                        im.text_disabled(f"{name}: not measured (it needs the setup from this version of sfere, and "
                                         "a flat face reaching toward the picture's edges)")
                elif m["bends"]:
                    kind = "outward (barrel)" if m["corner_pct"] > 0 else "inward (pincushion)"
                    im.text_wrapped(f"{name}: lines bow {kind}, {abs(m['corner_pct']):.1f}% at the picture's corners; "
                                    f"straightened, the walls fit {m['rms_px_before']:.2f} → {m['rms_px_after']:.2f} "
                                    "camera pixels")
                else:
                    im.text_wrapped(f"{name}: straight, as far as the setup can tell (the best fit, "
                                    f"{m['fitted_pct']:+.1f}% at the corners, is within the measurements' noise)")
        elif mode == "manual":
            im.set_next_item_width(min(self.px(300), im.get_content_region_avail().x * 0.6))
            ch, v = self._slider("% at the picture's corners##lens", float(cfg.get("lens_corner_pct", 0.0)), -20.0,
                                 20.0, "%+.1f %%")
            if ch:
                cfg["lens_corner_pct"] = round(v, 2)
            if im.is_item_hovered():
                im.set_tooltip("How far the picture's corners move when straightened: positive for a lens that\n"
                               "bows lines outward (most webcams). Set it so the room's edges look straight\n"
                               "in the picture below.")
        _, self.lens_preview = im.checkbox("Show the camera's picture straightened", self.lens_preview)
        if self.lens_preview:
            tex = app.lens_preview()
            if tex is None:
                im.text_disabled("No camera picture yet.")
                return
            w = min(self.px(560), im.get_content_region_avail().x)
            h = w * 9 / 16
            p0 = im.get_cursor_screen_pos()
            im.image(im.ImTextureRef(tex), (w, h))
            dl = im.get_window_draw_list()
            line = im.get_color_u32((1, 1, 1, 0.35))
            for i in range(1, 8):
                dl.add_line(im.ImVec2(p0.x + w * i / 8, p0.y), im.ImVec2(p0.x + w * i / 8, p0.y + h), line)
            for i in range(1, 5):
                dl.add_line(im.ImVec2(p0.x, p0.y + h * i / 5), im.ImVec2(p0.x + w, p0.y + h * i / 5), line)
            self._hint("The room's straight edges (the corner, door frames, the ceiling's edge) should run straight "
                       "here, like the grid's lines.")

    def _proj_pov(self):
        """Whose eyes the picture is made for: the projector's, the camera's, or anyone's in the room
        (sfere/projection/pov.py), with a plan and a side view of the room to place that eye."""
        im, app = self.imgui, self.app
        proj, cfg = app.projection, app.projection.cfg
        im.separator_text("Point of view")
        self._hint("On a corner or a curve the picture looks undistorted from one place only. Make it for the "
                   "projector, for the camera, or for any spot in the room, such as where the audience sits. The "
                   "corners below then work as seen from there.")
        mode = cfg.get("pov", "projector")
        for i, (key, label) in enumerate((("projector", "Projector"), ("camera", "Camera"), ("custom", "A spot in the room"))):
            if i:
                im.same_line()
            if im.radio_button(f"{label}##pov", mode == key):
                cfg["pov"] = key
        mode = cfg.get("pov", "projector")
        if mode != "projector":
            proj.view                       # works out the view, and any problem with it
            if proj.view_error:
                im.push_style_color(im.Col_.text, (1, 0.6, 0.3, 1))
                im.text_wrapped(f"Not available: {proj.view_error}. The projector's own view is used meanwhile.")
                im.pop_style_color()
            elif not proj.calibrated:
                im.text_disabled("Run the automatic setup first.")
        if mode != "custom":
            return
        et = proj.eye_and_target(follow=False)      # as set; the maps also show them following the ball
        if et is None:
            return
        rig = proj.rig
        eye, target = et
        moved = proj.eye_and_target() if proj.followed_ball() is not None else None
        units = cfg.get("units", "metric")
        if im.button("Eye at the camera"):
            cfg["pov_eye"] = []
        im.same_line()
        if im.button("Eye at the projector"):
            cfg["pov_eye"] = [0.0, 0.0, 0.0]
        im.same_line()
        if im.button("Look at the wall's middle"):
            cfg["pov_target"] = []
        k = 1.0 if units != "imperial" else 1 / 0.3048
        unit = "m" if units != "imperial" else "ft"
        # follow the ball in two axes: the eye turns to it (pan and tilt), or moves with it
        follow = cfg.get("pov_follow", "off")
        im.text("The eye follows the ball:")
        for key, label in (("off", "No"), ("look", "It looks at the ball (pan and tilt)"),
                           ("move", "It moves with the ball (left-right and up-down)")):
            if im.radio_button(f"{label}##povfollow", follow == key):
                cfg["pov_follow"] = key
        follow = cfg.get("pov_follow", "off")
        if follow != "off":
            im.set_next_item_width(min(self.px(200), im.get_content_region_avail().x * 0.4))
            ch, v = self._slider("Smoothing##povfollow", float(cfg.get("pov_follow_smoothing_s", 0.3)), 0.0, 2.0,
                                 "%.2f s")
            if ch:
                cfg["pov_follow_smoothing_s"] = round(float(v), 2)
            self._hint("The eye turns to the ball as it moves, or moves with it at the distance set below; while "
                       "the ball isn't found, it stays where it was. "
                       + ("The point it looks at below is used until the ball is found."
                          if follow == "look" else "Its right and up below are used until the ball is found."))
        im.set_next_item_width(min(self.px(360), im.get_content_region_avail().x * 0.6))
        ch, v = im.input_float3(f"Eye: right, up, ahead ({unit})", [float(x * k) for x in eye], "%.2f")
        if ch:
            cfg["pov_eye"] = [round(float(x) / k, 3) for x in v]
        im.set_next_item_width(min(self.px(360), im.get_content_region_avail().x * 0.6))
        ch, v = im.input_float3(f"Looking at ({unit})", [float(x * k) for x in target], "%.2f")
        if ch:
            cfg["pov_target"] = [round(float(x) / k, 3) for x in v]
        # the room, from above and from the side
        wall = rig.to_room(rig.surface[::3, ::3].reshape(-1, 3))
        wall = wall[np.isfinite(wall).all(1)]
        cam = rig.camera_in_room
        known = np.vstack([wall, [[0, 0, 0]], cam[None]])
        lo, hi = known.min(0) - 1.0, known.max(0) + 0.5
        lo[2] = min(lo[2], -2.0)                    # room behind the projector for an audience
        avail = im.get_content_region_avail().x
        gap = im.get_style().item_spacing.x
        w = min(self.px(420), (avail - gap) / 2 if avail > self.px(560) else avail)
        im.begin_group()
        im.text_disabled("From above (the wall at the top)")
        self._room_view("plan", w, wall, cam, eye, target, lo, hi, (0, 2), units, moved)
        im.end_group()
        if avail > self.px(560):
            im.same_line()
        im.begin_group()
        im.text_disabled("From the side (the wall at the right)")
        self._room_view("side", w, wall, cam, eye, target, lo, hi, (2, 1), units, moved)
        im.end_group()
        self._hint("Drag the yellow eye, and the orange point it looks at. The picture fills what that eye sees of "
                   "the projection." + (" In pink: the eye and its sight line as the ball moves them."
                                        if moved is not None else ""))

    def _room_view(self, name, w, wall, cam, eye, target, lo, hi, axes, units, moved=None):
        """One view of the room: axes (horizontal, vertical) as room axes (0 x right, 1 up, 2 ahead).
        From above: x across, ahead up the screen. From the side: ahead across, up up the screen.
        moved: (eye, target) as the ball moves them, when the point of view follows it."""
        im, cfg = self.imgui, self.app.projection.cfg
        a, b = axes
        span = np.array([hi[a] - lo[a], hi[b] - lo[b]])
        h = w * min(1.2, max(0.5, span[1] / span[0]))
        s = min(w / span[0], h / span[1])
        p0 = im.get_cursor_screen_pos()
        ox = p0.x + (w - span[0] * s) / 2
        oy = p0.y + (h + span[1] * s) / 2

        def scr(P):
            P = np.asarray(P, np.float64).reshape(-1, 3)
            return [im.ImVec2(ox + (q[a] - lo[a]) * s, oy - (q[b] - lo[b]) * s) for q in P]

        def room(x, y, keep):
            q = np.array(keep, np.float64)
            q[a] = lo[a] + (x - ox) / s
            q[b] = lo[b] + (oy - y) / s
            return q
        im.invisible_button(f"##room{name}", (w, h))
        activated, active = im.is_item_activated(), im.is_item_active()
        dl = im.get_window_draw_list()
        dl.add_rect_filled(p0, im.ImVec2(p0.x + w, p0.y + h), im.get_color_u32((0.1, 0.1, 0.13, 1)), 4.0)
        # a 1 m (or 1 ft) grid
        step = 1.0 if units != "imperial" else 0.3048 * 3
        grid = im.get_color_u32((1, 1, 1, 0.06))
        for gx in np.arange(np.ceil(lo[a] / step) * step, hi[a], step):
            q = scr([[gx if a == 0 else 0, gx if a == 1 else 0, gx if a == 2 else 0]])[0]
            dl.add_line(im.ImVec2(q.x, p0.y), im.ImVec2(q.x, p0.y + h), grid)
        for gy in np.arange(np.ceil(lo[b] / step) * step, hi[b], step):
            q = scr([[gy if b == 0 else 0, gy if b == 1 else 0, gy if b == 2 else 0]])[0]
            dl.add_line(im.ImVec2(p0.x, q.y), im.ImVec2(p0.x + w, q.y), grid)
        blue = im.get_color_u32((0.47, 0.67, 1, 0.8))
        for q in scr(wall):
            dl.add_circle_filled(q, 1.5, blue)
        # the projector and its beam, the camera
        pj = scr([[0, 0, 0]])[0]
        if len(wall):
            far = wall[np.argsort(wall[:, a])[[0, -1]]]
            beam = im.get_color_u32((1, 1, 1, 0.15))
            for q in scr(far):
                dl.add_line(pj, q, beam)
        white = im.get_color_u32((1, 1, 1, 0.9))
        dl.add_rect_filled(im.ImVec2(pj.x - 6, pj.y - 4), im.ImVec2(pj.x + 6, pj.y + 4), white, 1.0)
        dl.add_text(im.ImVec2(pj.x + 8, pj.y), white, "projector")
        green = im.get_color_u32((0.4, 0.9, 0.5, 1))
        cq = scr(cam)[0]
        dl.add_circle_filled(cq, 4.0, green)
        dl.add_text(im.ImVec2(cq.x + 6, cq.y), green, "camera")
        # the eye, its sight line, and what it looks at
        yellow, orange = im.get_color_u32((1, 0.85, 0.2, 1)), im.get_color_u32((1, 0.55, 0.15, 1))
        eq, tq = scr(eye)[0], scr(target)[0]
        dl.add_line(eq, tq, im.get_color_u32((1, 0.85, 0.2, 0.5)), 1.5)
        dl.add_circle_filled(eq, self.px(6), yellow)
        dl.add_text(im.ImVec2(eq.x + 8, eq.y - 6), yellow, "eye")
        dl.add_line(im.ImVec2(tq.x - 6, tq.y), im.ImVec2(tq.x + 6, tq.y), orange, 2.0)
        dl.add_line(im.ImVec2(tq.x, tq.y - 6), im.ImVec2(tq.x, tq.y + 6), orange, 2.0)
        if moved is not None:       # the eye and its sight line as the ball moves them, and the ball
            pink = im.get_color_u32((1, 0.4, 0.75, 1))
            meq, mtq = scr(moved[0])[0], scr(moved[1])[0]
            dl.add_line(meq, mtq, im.get_color_u32((1, 0.4, 0.75, 0.5)), 1.5)
            dl.add_circle(meq, self.px(6), pink, 0, 2.0)
            ball = self.app.projection.followed_ball()
            if ball is not None:
                bq = scr(ball)[0]
                dl.add_circle_filled(bq, self.px(4), pink)
                dl.add_text(im.ImVec2(bq.x + 6, bq.y), pink, "ball")
        mp = im.get_mouse_pos()
        if activated:
            de, dt = np.hypot(eq.x - mp.x, eq.y - mp.y), np.hypot(tq.x - mp.x, tq.y - mp.y)
            self._gesture = "control"
            self.room_drag = (name, "eye" if de <= dt else "target") if min(de, dt) < self.px(18) else None
        if active and getattr(self, "room_drag", None) and self.room_drag[0] == name:
            which = self.room_drag[1]
            q = room(mp.x, mp.y, eye if which == "eye" else target)
            cfg["pov_eye" if which == "eye" else "pov_target"] = [round(float(x), 3) for x in q]
        if im.is_item_deactivated():
            self.room_drag = None

    def _proj_surfaces(self):
        """The surfaces the setup found (a corner's walls, a curved object) and where light may go."""
        im, proj = self.imgui, self.app.projection
        text = proj.surface_text()
        if not text:
            return
        im.separator_text("Surfaces")
        im.text_wrapped(text)
        labels = proj.surface["labels"]
        faces = int(labels.max()) if labels is not None else 0
        light = proj.cfg.get("light", "all")
        if im.radio_button("Light everywhere", light == "all"):
            proj.cfg["light"] = "all"
        im.same_line()
        if im.radio_button("Only where the camera saw the projection land", light == "seen"):
            proj.cfg["light"] = "seen"
        if im.is_item_hovered():
            im.set_tooltip("Keeps light off whatever the camera couldn't see the projection on: beyond the walls,\n"
                           "shadows, open doorways")
        if faces:
            im.same_line()
            if im.radio_button("Only on these surfaces:", isinstance(light, list)):
                proj.cfg["light"] = list(range(1, faces + 1))
            chosen = proj.cfg["light"] if isinstance(proj.cfg.get("light"), list) else []
            for f in range(1, faces + 1):
                im.same_line()
                ch, on = im.checkbox(f"S{f}##face", f in chosen)
                if ch:
                    new = sorted(set(chosen) | {f}) if on else [x for x in chosen if x != f]
                    proj.cfg["light"] = new or "all"
        self._hint("S1, S2… are the flat faces found, outlined in blue in both views; the rest is curved, or too "
                   "small to be a face.")

    def _arrows(self, tag: str):
        """Four arrow buttons in a row: returns (dx, dy) of the one pressed, in steps."""
        im = self.imgui
        out = (0, 0)
        for k, (d, v) in enumerate(((im.Dir_.left, (-1, 0)), (im.Dir_.up, (0, -1)), (im.Dir_.down, (0, 1)),
                                    (im.Dir_.right, (1, 0)))):
            if k:
                im.same_line()
            if im.arrow_button(f"##{tag}{k}", d):
                out = v
        return out

    def _proj_picture(self):
        im, app = self.imgui, self.app
        proj = app.projection
        fw, fh = app.glfw.get_framebuffer_size(app.out_win)
        step = (10 if self.big_steps else 1) / max(fw, 1), (10 if self.big_steps else 1) / max(fh, 1)
        im.separator_text("Picture on the wall")
        self._hint("Drag the numbered corners in either view to fit the picture to the wall. To nudge a "
                   "corner, pick it and use the arrows.")
        for i in range(4):
            if i:
                im.same_line()
            if im.radio_button(f"Corner {i + 1}", proj.selected == i):
                proj.selected = i
        im.same_line()
        dx, dy = self._arrows("corner")
        if (dx or dy) and proj.selected is not None:
            c = proj.corners[proj.selected]
            proj.set_corner(proj.selected, (c[0] + dx * step[0], c[1] + dy * step[1]))
        im.same_line()
        _, self.big_steps = im.checkbox("10 px steps", self.big_steps)
        im.same_line()
        if im.button("Reset the corners"):
            proj.reset_corners()
        im.separator_text("Masks")
        masks = proj.cfg.get("masks") or []
        if self.mask_drawing:
            im.text(f"Click in either view to add points ({len(proj.draft)} so far).")
            im.begin_disabled(len(proj.draft) < 3)
            if im.button("Finish the mask"):
                proj.add_mask(proj.draft)
                proj.draft, self.mask_drawing = [], False
            im.end_disabled()
            im.same_line()
            im.begin_disabled(not proj.draft)
            if im.button("Undo point"):
                proj.draft = proj.draft[:-1]
            im.end_disabled()
            im.same_line()
            if im.button("Cancel##mask"):
                proj.draft, self.mask_drawing = [], False
        elif im.button("Draw a mask"):
            self.mask_drawing, proj.draft = True, []
        if im.is_item_hovered() and not self.mask_drawing:
            im.set_tooltip("No light inside a mask: a doorway, furniture, a screen, the audience")
        for i, m in enumerate(masks):
            im.text(f"Mask {i + 1}: {len(m)} points")
            im.same_line()
            if im.small_button(f"Delete##mask{i}"):
                proj.remove_mask(i)
        if len(masks) > 1 and im.button("Delete all masks"):
            proj.cfg["masks"] = []

    def _proj_ball(self):
        im, app = self.imgui, self.app
        proj, cfg = app.projection, app.projection.cfg
        im.separator_text("The ball")
        if not proj.calibrated:
            im.text_disabled("Run the automatic setup: the disc and the visuals follow the ball through it.")
        _, cfg["ball_mask"] = im.checkbox("Keep the projector's light off the ball", bool(cfg.get("ball_mask", True)))
        if im.is_item_hovered():
            im.set_tooltip("A dark disc follows the ball. Lit by the projector, the ball's own color washes out\n"
                           "and the camera loses it.")
        _, cfg["mask_size"] = self._slider("Disc size (ball radii)", float(cfg.get("mask_size", 2.0)), 1.0, 4.0, "%.2f")
        ch, v = self._slider("Extra margin (% of the width)", float(cfg.get("mask_margin", 0.006)) * 100, 0.0, 3.0, "%.2f")
        if ch:
            cfg["mask_margin"] = v / 100
        ch, v = self._slider("Soft edge (% of the width)", float(cfg.get("mask_feather", 0.006)) * 100, 0.0, 3.0, "%.2f")
        if ch:
            cfg["mask_feather"] = v / 100
        measured = proj.calib.get("latency_s") if proj.calib else None
        im.text(f"Delay from camera to wall: {proj.latency * 1000:.0f} ms"
                + (f" (measured {measured * 1000:.0f})" if measured is not None else " (not measured yet)"))
        ch, v = self._slider("Adjust the delay (ms)", float(cfg.get("latency_adjust_ms", 0.0)), -150.0, 150.0, "%.0f")
        if ch:
            cfg["latency_adjust_ms"] = round(v)
        if im.is_item_hovered():
            im.set_tooltip("If the disc trails behind a moving ball, add delay; if it runs ahead, take some off.")
        _, cfg["mask_spread_ms"] = self._slider("Stretch along the motion (ms)", float(cfg.get("mask_spread_ms", 40.0)),
                                                0.0, 120.0, "%.0f")
        fw, fh = app.glfw.get_framebuffer_size(app.out_win)
        off = proj.offset
        im.text(f"Disc offset: {off[0] * fw:+.0f}, {off[1] * fh:+.0f} px")
        im.same_line()
        dx, dy = self._arrows("offset")
        if dx or dy:
            k = 10 if self.big_steps else 2
            cfg["mask_offset"] = [round(float(off[0] + dx * k / max(fw, 1)), 5), round(float(off[1] + dy * k / max(fh, 1)), 5)]
        im.same_line()
        if im.button("Reset##offset"):
            cfg["mask_offset"] = [0.0, 0.0]
        self._hint("The camera sits a little above the projector's lens, so it sees the ball from a slightly "
                   "different angle. Hold the ball still where you perform and nudge the disc until no light "
                   "falls on it; the guides show its outline.")
        _, cfg["lead_visuals"] = im.checkbox("Draw the visuals where the ball will be", bool(cfg.get("lead_visuals", True)))
        if im.is_item_hovered():
            im.set_tooltip("The picture reaches the wall a delay after the camera saw the ball:\n"
                           "the visuals are drawn ahead by that delay, so they don't trail behind it.")
        _, cfg["dim_when_lost"] = im.checkbox("Dim the projection while the ball is lost",
                                              bool(cfg.get("dim_when_lost", True)))
        if im.is_item_hovered():
            im.set_tooltip("Lit by the projector, the ball is hard to see. Dimming lets the camera find it again.")
        if cfg.get("dim_when_lost", True):
            ch, v = self._slider("Dim to (%)", float(cfg.get("lost_level", 0.15)) * 100, 0.0, 60.0, "%.0f")
            if ch:
                cfg["lost_level"] = v / 100

    def _proj_colors(self):
        im, app = self.imgui, self.app
        proj, cfg = app.projection, app.projection.cfg
        tcfg = app.engine.tracker.config
        im.separator_text("The ball's color")
        _, cfg["avoid_colors"] = im.checkbox("Keep colors the camera could take for the ball out of the projection",
                                             bool(cfg.get("avoid_colors", True)))
        _, cfg["avoid_margin"] = self._slider("Margin (degrees of hue)", float(cfg.get("avoid_margin", 10.0)), 0.0, 40.0, "%.0f")
        bands = proj.bands(tcfg)
        # the hue circle, with the hues the projection won't use crossed out
        w, h = min(self.px(520), im.get_content_region_avail().x), self.px(18)
        p0 = im.get_cursor_screen_pos()
        dl = im.get_window_draw_list()
        n = 72
        for i in range(n):
            r, g, b = colorsys.hsv_to_rgb(i / n, 1, 1)
            dl.add_rect_filled(im.ImVec2(p0.x + w * i / n, p0.y), im.ImVec2(p0.x + w * (i + 1) / n + 1, p0.y + h),
                               im.get_color_u32((r, g, b, 1)))
        dark = im.get_color_u32((0, 0, 0, 0.8))
        for band in bands:
            for k in (-1, 0, 1):
                lo, hi = band.center - band.half + k, band.center + band.half + k
                lo, hi = max(lo, 0.0), min(hi, 1.0)
                if hi > lo:
                    dl.add_rect_filled(im.ImVec2(p0.x + w * lo, p0.y), im.ImVec2(p0.x + w * hi, p0.y + h), dark)
                    dl.add_line(im.ImVec2(p0.x + w * lo, p0.y), im.ImVec2(p0.x + w * hi, p0.y + h),
                                im.get_color_u32((1, 1, 1, 0.9)), 1.5)
        im.dummy((w, h))
        if not proj.on:
            im.text_disabled("Turn on projection mapping to use this.")
        elif not bands:
            im.text_disabled("No projected color looks like the ball to the camera." if proj.colors else "")
        else:
            spans = ", ".join(f"{b.degrees()[0]:.0f}–{b.degrees()[1]:.0f}°" for b in bands)
            im.text_wrapped(f"Crossed out: hues the projection won't use ({spans}). Palettes move to the nearest "
                            "allowed hue, and anything else in those hues is shifted on its way to the projector.")
            if not proj.colors:
                im.text_disabled("Guessed from the ball's hue: the setup measures how the camera sees projected colors.")
        if proj.colors is not None:
            wd = proj.colors.white_danger(tcfg, float(cfg.get("avoid_margin", 10.0)))
            if wd > 0.02:
                im.text_colored((1, 0.6, 0.3, 1), f"{wd:.0%} of projected white looks like the ball to the camera: "
                                "lower the camera's exposure, or calibrate the ball again with the projector on.")

    # ---------------------------------------------------------------- music
    def _bounce_controls(self):
        im, app = self.imgui, self.app
        cfg = app.settings["bounce"]
        im.text(f"Bouncing ball: {app.bounce.shape.name}")
        im.same_line()
        if im.small_button("Another shape"):
            app.toggle_bounce(True)
        im.set_next_item_width(min(self.px(220), im.get_content_region_avail().x * 0.5))
        ch, v = self._slider("Speed##bounce", float(cfg.get("speed", 0.5)), 0.1, 2.0, "%.2f")
        if ch:
            cfg["speed"] = round(v, 2)
        im.same_line()
        _, cfg["follow_tempo"] = im.checkbox("With the music##bounce", bool(cfg.get("follow_tempo", True)))
        if im.is_item_hovered():
            im.set_tooltip("Once the music's tempo is known, the shape comes round in a whole number of bars")

    def _heart(self, t: dict, key: str):
        """A button that favorites or unfavorites a track."""
        im, app = self.imgui, self.app
        on = app.favorites.has(t)
        if on:
            im.push_style_color(im.Col_.text, (1.0, 0.35, 0.45, 1.0))
        if im.small_button(f"{'♥' if on else '♡'}##fav{key}"):
            if on:
                app.favorites.remove(t)
            else:
                app.favorites.add(t, app.settings["music"].get("genre", ""))
        if on:
            im.pop_style_color()
        if im.is_item_hovered():
            im.set_tooltip("A favorite: kept in ~/Music/sfere/favorites, and picked more often in this genre's sets"
                           if on else "Make it a favorite")

    def _favorites(self):
        im, app = self.imgui, self.app
        fav, cfg = app.favorites, app.settings["music"]
        tracks = fav.tracks
        if not im.collapsing_header(f"Favorites ({len(tracks)})###favorites"):
            return
        _, cfg["favorites_more_often"] = im.checkbox("Pick favorites more often",
                                                     bool(cfg.get("favorites_more_often", True)))
        if im.is_item_hovered():
            im.set_tooltip("A set adds the favorites made in its genre to the tracks it picks from, when they're\n"
                           "near the tempo, and prefers them a little.")
        if fav.error:
            im.text_colored((1, 0.6, 0.3, 1), fav.error)
        if not tracks:
            im.text_disabled("None yet: press ♡ beside a track, or L while it plays.")
            return
        from .music import genres
        names = {g["key"]: g["name"] for g in genres.all_genres(app.settings)}
        for n, t in enumerate(tracks):
            self._heart(t, f"f{n}")
            im.same_line()
            im.text(f"{t.get('artist', '?')} – {t.get('title', '?')}")
            im.same_line()
            im.text_disabled(f"{float(t.get('bpm') or 0):.0f} BPM  {t.get('key') or ''}  "
                             f"{names.get(t.get('set_genre'), t.get('genre') or '')}  {t.get('favorited', '')}")
            im.same_line()
            if im.small_button(f"Audius##f{n}"):
                subprocess.Popen(["xdg-open", t["link"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im.text_disabled(f"Saved in {fav.path} (and .m3u)")

    def tab_music(self):
        """The DJ set: Audius tracks near the tempo of the ball's movement, mixed by sfere."""
        from .music import genres
        im, app = self.imgui, self.app
        cfg, mt, dj = app.settings["music"], app.motion, app.dj
        if dj:
            dj.engine.volume = float(cfg.get("volume", 1.0))
        im.separator_text("DJ set")
        gs = genres.all_genres(app.settings)
        keys = [g["key"] for g in gs]
        cur = cfg.get("genre", "techno")
        im.set_next_item_width(min(self.px(420), im.get_content_region_avail().x * 0.7))
        ch, i = im.combo("Genre", keys.index(cur) if cur in keys else 0,
                         [f"{g['name']}  ({g['bpm'][0]}–{g['bpm'][1]} BPM)" for g in gs])
        if ch:
            app.set_genre(keys[i])
        self._flow_begin()
        if dj is None:
            if self._button("Start set (J)"):
                app.start_set()
        else:
            if self._button("Stop set (J)", True):
                app.stop_set()
            elif self._button("Skip to the next track"):
                dj.skip()
        if dj:
            line = dj.status + (f": preparing {dj.preparing}" if dj.preparing else "")
            im.text_disabled(line)
            if dj.error:
                im.text_colored((1, 0.6, 0.3, 1), dj.error[:200])
        for msg in app.dj_log[-2:]:
            im.text_disabled(msg)
        gs = genres.all_genres(app.settings)
        keys = [g["key"] for g in gs]
        cur = cfg.get("genre", "techno")
        self._genre_editor(gs, keys.index(cur) if cur in keys else 0)

        im.separator_text("Tempo from your movement")
        if mt.confidence > 0:
            im.text(f"Movement: {mt.raw_bpm:.0f} BPM (a cycle every {mt.cycle_s:.2f} s)")
        else:
            im.text_disabled("Movement: move the ball in loops or arcs and sfere counts their tempo.")
        im.same_line()
        im.progress_bar(float(mt.confidence), (self.px(140), 0), f"steady {mt.confidence:.0%}")
        im.text(f"Target: {mt.target_bpm:.1f} BPM" + ("  (locked)" if mt.locked else "")
                + (f"   playing at {dj.tempo:.1f}" if dj and dj.playing else ""))
        _, mt.locked = im.checkbox("Lock the tempo", mt.locked)
        im.same_line()
        manual = mt.manual_bpm is not None
        ch, manual = im.checkbox("Set it by hand", manual)
        if ch:
            mt.manual_bpm = round(mt.target_bpm) if manual else None
        if mt.manual_bpm is not None:
            lo, hi = mt.range
            _, v = self._slider("BPM##manual", float(mt.manual_bpm), lo - 6.0, hi + 6.0, "%.0f")
            mt.manual_bpm = round(v)
        _, cfg["follow_movement"] = im.checkbox("Speed up or slow down the playing track to follow",
                                                bool(cfg.get("follow_movement", True)))
        if im.is_item_hovered():
            im.set_tooltip("Up to 2 % every 8 bars. Bigger changes come with the next track.")

        im.separator_text("The set")
        queue = dj.queue() if dj else []
        prior = app.track("prior")
        rows = ([{**prior, "state": "prior"}] if prior else []) + queue
        if not queue:
            im.text_disabled("Start a set: sfere picks Audius tracks near the target tempo, in matching keys.")
        for n, t in enumerate(rows):
            self._heart(t, f"q{n}")
            im.same_line()
            mark = {"prior": "◀", "playing": "▶", "next": "→", "planned": "·"}[t["state"]]
            line = f"{mark} {t['artist']} – {t['title']}"
            im.text_disabled(line) if t["state"] == "prior" else im.text(line)
            im.same_line()
            im.text_disabled(f"{t['bpm']:.0f} BPM  {t.get('key') or ''}"
                             + ("  (played before)" if t["state"] == "prior" and dj else
                                "  (played last)" if t["state"] == "prior" else ""))
            im.same_line()
            if im.small_button(f"Audius##q{n}"):
                subprocess.Popen(["xdg-open", t["link"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if rows:
            im.text_disabled("L favorites the playing track, Shift+L the one before it.")
        if dj and dj.history:
            n = len(dj.history)
            im.text_disabled(f"{n} track{'s' if n != 1 else ''} played. The set list is saved to ~/Music/sfere "
                             "when the set stops.")

        self._favorites()

        im.separator_text("Mixing")
        bars = [4, 8, 16, 32]
        cur = int(cfg.get("mix_bars", 16))
        ch, i = im.combo("Mix length", bars.index(cur) if cur in bars else 2, [f"{b} bars" for b in bars])
        if ch:
            cfg["mix_bars"] = bars[i]
        ch, v = self._slider("Most a track may be sped up or slowed down", float(cfg.get("max_stretch", 0.08)) * 100,
                             2.0, 12.0, "%.0f %%")
        if ch:
            cfg["max_stretch"] = round(v) / 100
        _, cfg["volume"] = self._slider("Volume##dj", float(cfg.get("volume", 1.0)), 0.0, 1.5, "%.2f")
        im.text_disabled("Music from Audius (audius.co), by the artists shown; streamed for this set only and "
                         "deleted when it stops. Playing it in public may need a licence from the venue.")

    def _genre_editor(self, gs: list, idx: int):
        """Edit the genre chosen above: how its tracks are found on Audius, and its tempo."""
        from .music import genres
        im, app = self.imgui, self.app
        if not im.collapsing_header("Edit genres"):
            return
        g = dict(gs[idx])
        changed = False
        self._hint("Audius has no genre for much of the world's dance music (SWANA, South Asian, ...): "
                   "those are found by keywords. Edits apply to the next tracks picked.")
        ch, name = im.input_text("Name##genre", g["name"])
        if ch and name.strip():                      # a new name only: nothing to search again
            genres.save(app.settings, [{**x, "name": name} if x["key"] == g["key"] else x for x in gs])
            gs = genres.all_genres(app.settings)
            g["name"] = name
        lo, hi = g["bpm"]
        ch1, lo = self._slider("Slowest BPM##genre", int(lo), 60, 200)
        ch2, hi = self._slider("Fastest BPM##genre", int(hi), 60, 200)
        if ch1 or ch2:
            g["bpm"], changed = [min(lo, hi - 2), max(hi, lo + 2)], True
        ch, octv = im.checkbox("Also use tracks tagged at half or double tempo##genre", bool(g.get("octaves")))
        if ch:
            g["octaves"], changed = octv, True
        if im.is_item_hovered():
            im.set_tooltip("Bhangra or dabke tagged at 50-65 BPM count as 100-130.")
        ch, words = im.input_text("Keywords (comma-separated)##genre", ", ".join(g.get("keywords", [])))
        if ch:
            g["keywords"], changed = [w.strip() for w in words.split(",") if w.strip()], True
        self._hint("Keywords are searched in titles, tags and descriptions. With keywords, the Audius genres "
                   "below only filter the results; without, sfere searches those genres.")
        ch, words = im.input_text("Leave out titles with (comma-separated)##genre", ", ".join(g.get("avoid", [])))
        if ch:
            g["avoid"], changed = [w.strip() for w in words.split(",") if w.strip()], True
        for field, title in (("audius", "Only these Audius genres (none ticked: any)"),
                             ("exclude", "Never these Audius genres")):
            if im.tree_node(f"{title}  ({len(g.get(field, []))} ticked)##{field}"):
                cols = max(1, int(im.get_content_region_avail().x // self.px(190)))
                if im.begin_table(f"##{field}", cols):
                    for ag in genres.AUDIUS_GENRES:
                        im.table_next_column()
                        on = ag in g.get(field, [])
                        ch, on = im.checkbox(f"{ag}##{field}", on)
                        if ch:
                            g[field] = [x for x in g.get(field, []) if x != ag] + ([ag] if on else [])
                            changed = True
                    im.end_table()
                im.tree_pop()
        if changed:
            gs = [genres.clean(g) if x["key"] == g["key"] else x for x in gs]
            genres.save(app.settings, gs)
            app.set_genre(g["key"])
        self._flow_begin()
        if self._button("New genre"):
            new = genres.clean({"name": "New genre", "bpm": g["bpm"], "keywords": [], "audius": [],
                                "exclude": list(genres.NOT_DANCE), "octaves": False,
                                "key": genres.new_key("new genre", [x["key"] for x in gs])})
            genres.save(app.settings, gs + [new])
            app.set_genre(new["key"])
        if self._button("Duplicate"):
            dup = {**g, "name": f"{g['name']} copy", "key": genres.new_key(g["key"], [x["key"] for x in gs])}
            genres.save(app.settings, gs + [genres.clean(dup)])
            app.set_genre(dup["key"])
        im.begin_disabled(len(gs) < 2)
        if self._button("Delete"):
            im.open_popup("Delete genre?")
        im.end_disabled()
        if self._button("Reset to sfere's genres"):
            im.open_popup("Reset genres?")
        if self._button("Try the search"):
            self._genre_probe(genres.clean(g))
        if self.genre_probe:
            self._hint(self.genre_probe)
        flags = im.WindowFlags_.always_auto_resize
        if im.begin_popup_modal("Delete genre?", None, flags)[0]:
            im.text(f"Delete {g['name']}?")
            if im.button("Delete genre"):
                genres.save(app.settings, [x for x in gs if x["key"] != g["key"]])
                app.set_genre(genres.all_genres(app.settings)[0]["key"])
                im.close_current_popup()
            im.same_line()
            if im.button("Keep it"):
                im.close_current_popup()
            im.end_popup()
        if im.begin_popup_modal("Reset genres?", None, flags)[0]:
            im.text("Put back sfere's genres? Your own genres and edits are lost.")
            if im.button("Reset"):
                app.settings["music"].pop("genres", None)
                app.set_genre(app.settings["music"].get("genre", "techno"))
                im.close_current_popup()
            im.same_line()
            if im.button("Cancel##genres"):
                im.close_current_popup()
            im.end_popup()

    def _hint(self, text: str):
        """Muted text that wraps to the window."""
        im = self.imgui
        im.push_style_color(im.Col_.text, im.get_style().color_(im.Col_.text_disabled))
        im.text_wrapped(text)
        im.pop_style_color()

    def _genre_probe(self, g: dict):
        """How many usable tracks this genre finds near the target tempo now (in the background)."""
        import threading
        from .music import genres
        from .music.audius import Audius, AudiusError
        target = self.app.motion.target_bpm
        self.genre_probe = f"Searching Audius for {g['name']} near {target:.0f} BPM…"

        def run():
            a, found, kept = Audius(), {}, 0
            try:
                for audius_genre, query in genres.search_plan(g):
                    for lo, hi in genres.bpm_ranges({**g, "bpm": [target, target]}, 0.08):
                        for t in a.search(audius_genre or "", lo, hi, limit=50, query=query):
                            found[t["id"]] = t
                kept = sum(genres.keep(g, t) for t in found.values())
                self.genre_probe = (f"{kept} usable tracks near {target:.0f} BPM ({len(found) - kept} left out by "
                                    f"genre). " + ("Enough for a set." if kept >= 15 else
                                                   "Few: widen the BPM range, add keywords, or allow half/double tempo."))
            except AudiusError as e:
                self.genre_probe = f"Search failed: {e}"
        threading.Thread(target=run, daemon=True).start()

    # ---------------------------------------------------------------- audio
    def tab_audio(self):
        im, eng = self.imgui, self.app.engine.audio
        if time.monotonic() - self.sources_at > 3.0:
            self.sources_cache = list_sources()
            self.sources_at = time.monotonic()
        a = self.app.last_audio
        im.text(f"Tempo {a.bpm:.1f} BPM {'(locked)' if a.locked else '(listening…)'}   beats {a.beat_count}")
        for label, v in (("sub", a.sub), ("bass", a.bass), ("mid", a.mid), ("high", a.high)):
            im.progress_bar(float(v), (self.px(140), 0), label)
            im.same_line()
        im.new_line()
        im.plot_histogram("##spectrum", a.spectrum, graph_size=(min(self.px(560), im.get_content_region_avail().x), self.px(60)),
                          scale_min=0, scale_max=1)
        for group, kind in (("Audio from other apps (system output monitors)", "system"), ("Inputs (mics, line-in)", "input")):
            im.separator_text(group)
            for s in [x for x in self.sources_cache if x.kind == kind]:
                on = s.id in eng.sources
                ch, want = im.checkbox(f"{s.name}##{s.id}", on)
                if ch:
                    if want:
                        eng.enable(s.id, 1.0, s.name, kind)
                    else:
                        eng.disable(s.id)
                if on and s.id in eng.sources:
                    src = eng.sources[s.id]
                    im.same_line()
                    im.progress_bar(max(0.0, (src.peak_db + 60) / 60), (self.px(90), 0), f"{src.peak_db:.0f} dB")
                    im.same_line()
                    im.set_next_item_width(self.px(120))
                    _, src.gain = self._slider(f"gain##{s.id}", src.gain, 0.0, 4.0, "%.2f")
                    if not src.status.startswith("running"):
                        im.same_line()
                        im.text_colored((1, 0.6, 0.3, 1), src.status)
        im.separator_text("File player (development)")
        _, self.file_path = im.input_text("Audio file", self.file_path)
        im.same_line()
        if im.button("Play"):
            eng.play_file(self.file_path)
        files = [s for s in eng.sources.values() if isinstance(s, FileSource)]
        for fsrc in files:
            im.text(f"{fsrc.name}: {fsrc.status}")
            im.same_line()
            if im.button("Stop##file"):
                eng.disable(fsrc.id)
        im.separator_text("Timing")
        an = self.app.engine.audio.analyser
        ch, ms = self._slider("Latency offset (ms)", an.latency_s * 1000, -200.0, 200.0, "%.0f")
        if ch:
            an.latency_s = ms / 1000
            self.app.settings["audio"]["latency_ms"] = ms
        if im.button("Tap tempo (T)"):
            self.app.tap_tempo()

    # ---------------------------------------------------------------- scenes
    def _scene_combo(self):
        """The scene dropdown: numbers are the keys that select a scene."""
        im, mgr = self.imgui, self.app.scenes
        labels = [f"{i + 1}  {n}" if i < 9 else f"    {n}" for i, n in enumerate(mgr.names)]
        im.set_next_item_width(min(self.px(300), im.get_content_region_avail().x * 0.7))
        if im.begin_combo("Scene", labels[mgr.index], im.ComboFlags_.height_large):
            for i, label in enumerate(labels):
                if im.selectable(label, i == mgr.index)[0]:
                    self.app.select_scene(i)
            self._touch_scroll("scenes")
            im.end_combo()

    def _bind_button(self, scene, target: str, name: str, lo: float, hi: float, value: float):
        """♪ before a setting: drive it from the music or the ball's motion. Highlighted when
        bound. Returns the binding, if any."""
        im = self.imgui
        b = scene.binding(target)
        popup = f"bind##{target}"
        if b:
            im.push_style_color(im.Col_.button, ACCENT)
        if im.button(f"♪##{target}"):
            im.open_popup(popup)
        if b:
            im.pop_style_color()
        if im.is_item_hovered():
            im.set_tooltip("Drive this setting from the music or the ball")
        im.same_line()
        if im.begin_popup(popup):
            im.text(f"Drive {name} from")
            sources = [src for src, _ in BIND_SOURCES]
            labels = ["Nothing: set by hand"] + [label for _, label in BIND_SOURCES]
            cur = sources.index(b.source) + 1 if b and b.source in sources else 0
            ch, i = im.combo(f"##source{target}", cur, labels)
            if ch:
                if i == 0:
                    scene.set_binding(target, None)
                else:      # a new binding starts at the current value and reaches halfway to the top
                    start = b.lo if b else value
                    end = b.hi if b else min(hi, value + (hi - lo) * 0.5)
                    scene.set_binding(target, sources[i - 1], start, end, b.smooth if b else 0.15)
                b = scene.binding(target)
            if b:
                _, b.lo = self._slider(f"When quiet / still##{target}", b.lo, float(lo), float(hi))
                _, b.hi = self._slider(f"When loud / fast##{target}", b.hi, float(lo), float(hi))
                _, b.smooth = self._slider(f"Smoothing (s)##{target}", b.smooth, 0.0, 1.0, "%.2f")
                im.text_disabled(f"Now {b.value or 0:.2f}")
            if im.button("Done"):
                im.close_current_popup()
            im.end_popup()
        return b

    def _bind_spacer(self):
        """Keeps settings that can't be bound lined up with those that can."""
        im = self.imgui
        st = im.get_style()
        im.dummy((im.calc_text_size("♪").x + 2 * st.frame_padding.x, im.get_frame_height()))
        im.same_line()

    def tab_scenes(self):
        im, app, mgr = self.imgui, self.app, self.app.scenes
        self._scene_library()
        scene = mgr.current
        im.separator_text("Look")
        _, mgr.fade_time = self._slider("Crossfade (s)", mgr.fade_time, 0.1, 8.0)
        self._cycle_settings()
        im.text("Palette")
        for ci, c in enumerate(scene.palette):
            im.same_line()
            ch, nc = im.color_edit3(f"##palette{ci}", list(c[:3]), im.ColorEditFlags_.no_inputs)
            if ch:
                scene.palette[ci] = tuple(nc)
        im.text_disabled("Effects take their colors from the palette.")
        ranges = {"decay": (0, 0.995), "zoom": (0.97, 1.03), "rotate": (-1, 1), "hue_shift": (-1, 1),
                  "kaleido": (0, 12), "kaleido_spin": (-1, 1), "exposure": (0.2, 3), "bloom": (0, 3)}
        for k in ("decay", "bloom", "bloom_threshold", "exposure", "vignette", "zoom", "rotate", "hue_shift",
                  "kaleido", "kaleido_spin"):
            lo, hi = ranges.get(k, (0, 1))
            v = float(scene.post.get(k, DEFAULT_POST[k]))
            b = self._bind_button(scene, f"post.{k}", k, lo, hi, v)
            if b:
                im.text(f"{k}: {v:.2f}  ← {dict(BIND_SOURCES).get(b.source, b.source)}")
            else:
                _, scene.post[k] = self._slider(f"{k}##post", v, float(lo), float(hi))
        self._layers(mgr, scene)
        self._add_layer(mgr)

    def _cycle_settings(self):
        im, app = self.imgui, self.app
        cfg, cyc = app.settings["cycle"], app.cycle
        im.separator_text("Cycle")
        ch, on = im.checkbox("Cycle through the scenes (A)", cyc.enabled)
        if ch:
            cfg["enabled"] = on
        if cyc.enabled:
            im.same_line()
            im.text_disabled(f"next scene in {cyc.remaining(time.monotonic()):.0f} s")
        steps = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600]
        cur = int(cfg.get("seconds", 30))
        i = min(range(len(steps)), key=lambda k: abs(steps[k] - cur))
        ch, i = self._slider("Every##cycle", i, 0, len(steps) - 1,
                             f"{steps[i] // 60} min {steps[i] % 60:02d} s" if steps[i] >= 60 else f"{steps[i]} s")
        if ch:
            cfg["seconds"] = steps[i]
        orders = ["in order", "shuffle"]
        ch, k = im.combo("Order##cycle", orders.index(cfg.get("order", "in order")) if cfg.get("order") in orders else 0,
                         ["In list order", "Shuffle (never the same scene twice in a row)"])
        if ch:
            cfg["order"] = orders[k]
        _, cfg["on_beat"] = im.checkbox("Change on the beat (when the tempo is locked)", bool(cfg.get("on_beat", True)))
        im.text_disabled("Changing scene by hand starts the countdown again.")

    def _scene_library(self):
        im, app, mgr = self.imgui, self.app, self.app.scenes
        im.separator_text("Scene")
        if self.renaming is not None:
            im.set_next_item_width(self.px(260))
            enter, self.renaming = im.input_text("New name", self.renaming, im.InputTextFlags_.enter_returns_true)
            im.same_line()
            if im.button("Save name") or enter:
                if mgr.rename(self.renaming):
                    self.renaming = None
                    app.settings["scene"] = mgr.current.name
                    app.save_scenes()
                else:
                    self.rename_msg = "That name is taken or empty."
            im.same_line()
            if im.button("Cancel"):
                self.renaming = None
            if self.renaming is not None and self.rename_msg:
                im.text_colored((1, 0.6, 0.3, 1), self.rename_msg)
            return
        i, n = mgr.index, len(mgr.names)
        self._flow_begin()
        if self._button("New"):
            mgr.new_scene()
            self._library_changed()
        if self._button("Duplicate"):
            mgr.new_scene(copy_current=True)
            self._library_changed()
        if self._button("Rename"):
            self.renaming, self.rename_msg = mgr.current.name, ""
        im.begin_disabled(i == 0)
        if self._button("Move earlier"):
            mgr.move(-1)
            self._library_changed()
        im.end_disabled()
        im.begin_disabled(i == n - 1)
        if self._button("Move later"):
            mgr.move(1)
            self._library_changed()
        im.end_disabled()
        if mgr.preset_of_current() and self._button("Reset to preset"):
            im.open_popup("Reset scene?")
        im.begin_disabled(n < 2)
        if self._button("Delete"):
            im.open_popup("Delete scene?")
        im.end_disabled()
        im.text_disabled(f"Scene {i + 1} of {n}.  The first nine are on the number keys.")
        flags = im.WindowFlags_.always_auto_resize
        if im.begin_popup_modal("Delete scene?", None, flags)[0]:
            im.text(f"Delete {mgr.current.name}? This can't be undone.")
            if im.button("Delete scene"):
                mgr.delete()
                self._library_changed()
                im.close_current_popup()
            im.same_line()
            if im.button("Keep it"):
                im.close_current_popup()
            im.end_popup()
        if im.begin_popup_modal("Reset scene?", None, flags)[0]:
            im.text(f"Put {mgr.current.name} back to the built-in {mgr.preset_of_current()}?\n"
                    "Its layers, settings and bindings are replaced.")
            if im.button("Reset"):
                mgr.reset_to_preset()
                self._library_changed()
                im.close_current_popup()
            im.same_line()
            if im.button("Cancel##reset"):
                im.close_current_popup()
            im.end_popup()

    def _library_changed(self):
        self.app.settings["scene"] = self.app.scenes.current.name
        self.app.save_scenes()

    def _layers(self, mgr, scene):
        im = self.imgui
        im.separator_text("Layers")
        im.text_disabled("Top layer first. Filters process the layers below them.")
        action, n = None, len(scene.layers)
        for li in reversed(range(n)):
            eff = scene.layers[li]
            key = getattr(eff, "key", eff.name)
            label = f"{li + 1}. {key}{'   (off)' if not eff.enabled else ''}"
            if not im.collapsing_header(f"{label}###layer{li}"):
                continue
            im.push_id(f"layer{li}")
            if not isinstance(eff, Missing):
                _, eff.enabled = im.checkbox("On", eff.enabled)
                im.same_line()
            im.begin_disabled(li == n - 1)
            if im.button("Up"):
                action = (mgr.move_layer, li, 1)
            im.end_disabled()
            im.same_line()
            im.begin_disabled(li == 0)
            if im.button("Down"):
                action = (mgr.move_layer, li, -1)
            im.end_disabled()
            im.same_line()
            if im.button("Duplicate"):
                action = (mgr.duplicate_layer, li)
            im.same_line()
            if im.button("Reset"):
                action = (mgr.reset_layer, li)
            if im.is_item_hovered():
                im.set_tooltip("Default settings, no bindings")
            im.same_line()
            if im.button("Remove"):
                action = (mgr.remove_layer, li)
            im.pop_id()
            if isinstance(eff, Missing):
                im.text_colored((1, 0.6, 0.3, 1), f"{key} isn't available. The layer keeps its settings "
                                "and works again once the effect is back.")
                continue
            if isinstance(eff, ShaderEffect):
                im.text_disabled(eff.license_line())
                if eff.error:
                    im.text_colored((1, 0.4, 0.4, 1), eff.error[:400])
                if eff.unsupported:
                    im.text_colored((1, 0.7, 0.3, 1), "Unsupported: " + ", ".join(eff.unsupported))
            self._params(scene, li, eff)
        if action:
            fn, *args = action
            fn(*args)

    def _params(self, scene, li, eff):
        im = self.imgui
        for k, p in eff.params.items():
            v = eff.values[k]
            tag = f"{k}##{li}"
            if p.kind == "float":
                b = self._bind_button(scene, f"{li}:{k}", k, p.lo, p.hi, float(v))
                if b:
                    im.text(f"{k}: {float(v):.2f}  ← {dict(BIND_SOURCES).get(b.source, b.source)}")
                else:
                    _, eff.values[k] = self._slider(tag, float(v), float(p.lo), float(p.hi))
            else:
                self._bind_spacer()
                if p.kind == "bool":
                    _, nv = im.checkbox(tag, bool(v))
                    eff.values[k] = float(nv)
                elif p.kind == "int":
                    _, eff.values[k] = self._slider(tag, int(v), int(p.lo), int(p.hi))
                elif p.kind == "point":
                    im.text(f"{k}: follows the ball")
                elif p.kind == "color":
                    _, c = im.color_edit3(tag, list(v[:3]))
                    eff.values[k] = (*c, 1.0)
                else:
                    _, eff.values[k] = self._slider(tag, float(v), float(p.lo), float(p.hi))
            if p.help and im.is_item_hovered():
                im.set_tooltip(p.help)

    def _add_layer(self, mgr):
        im = self.imgui
        im.separator_text("Add a layer")
        _, self.layer_search = im.input_text("Search##addlayer", self.layer_search)
        q = self.layer_search.lower()
        keys = [k for k in sorted(BUILTIN) + sorted(mgr.shader_index) if q in k.lower()]
        im.text_disabled(f"{len(keys)} effects. Tap or click one to add it on top.")
        if im.begin_list_box("##addlist", (-1, self.px(200))):
            for k in keys:
                if im.selectable(k, False)[0]:
                    mgr.add_layer(k)
            self._touch_scroll("addlist")
            im.end_list_box()

    # ---------------------------------------------------------------- output
    def tab_output(self):
        im, app = self.imgui, self.app
        mons = app.monitors()
        im.text(f"Output window: {'fullscreen on ' + app.fullscreen_monitor if app.fullscreen_monitor else 'window'}"
                f"   render {app.scenes.size[0]}×{app.scenes.size[1]}")
        for m in mons:
            name = app.monitor_name(m)
            if im.button(f"Fullscreen on {app.monitor_label(m)}"):
                app.set_fullscreen(name)
        if app.fullscreen_monitor and im.button("Back to a window (Esc)"):
            app.set_fullscreen(None)
        out = app.settings["output"]
        display = app.display_fps()
        rates = [0] + [r for r in (24, 25, 30, 48, 50, 60, 72, 90, 120, 144, 165, 240) if r < display]
        labels = [f"Match display ({display:g} Hz)"] + [f"{r} fps" for r in rates[1:]]
        cur = int(out.get("fps_limit") or 0)
        ch, i = im.combo("Frame rate", rates.index(cur) if cur in rates else 0, labels)
        if ch:
            out["fps_limit"] = rates[i]
        im.same_line()
        im.text_disabled(f"now {app.fps:.1f} fps")
        if im.is_item_hovered():
            im.set_tooltip("Lower rates save GPU and power. Trails and motion look the same at any rate;\n"
                           "some downloaded shaders with feedback move slower at lower rates.")
        _, out["start_on_external"] = im.checkbox("Open the output on an external display (at start and when one is plugged in)",
                                                  bool(out.get("start_on_external", True)))
        ch, out["render_scale"] = self._slider("Render scale", float(out.get("render_scale", 1.0)), 0.5, 1.0)
        if ch:
            app._resize_at = time.monotonic()
        modes = ["fit", "fill", "stretch"]
        ch, i = im.combo("Aspect (camera → output)", modes.index(app.scenes.aspect_mode), modes)
        if ch:
            app.scenes.aspect_mode = modes[i]
        fx, fy = app.scenes.flip
        _, a = im.checkbox("Flip horizontally (rear projection)", fx < 0)
        _, b = im.checkbox("Flip vertically", fy < 0)
        app.scenes.flip = (-1.0 if a else 1.0, -1.0 if b else 1.0)
        bo = app.scenes.blackout_target > 0.5
        ch, bo = im.checkbox("Black out (B)", bo)
        if ch:
            app.scenes.blackout_target = 1.0 if bo else 0.0
        _, app.debug = im.checkbox("Debug marker on output (D)", app.debug)
        self._recording_settings()
        self._virtual_camera_settings()
        self._touch_settings()

    def _recording_settings(self):
        im, app = self.imgui, self.app
        cfg = app.settings["recording"]
        rec = app.recording
        im.separator_text("Recording")
        im.begin_disabled(rec is not None)
        _, cfg["output"] = im.checkbox("The output, with the music", bool(cfg.get("output", True)))
        _, cfg["camera"] = im.checkbox("The camera, with the music, and the music as a WAV file", bool(cfg.get("camera", True)))
        if im.is_item_hovered():
            im.set_tooltip("The music is added to the camera video when the recording stops.\n"
                           "Replay a recorded session with --video <camera file> --audio-file <WAV file>")
        layouts = ["separate", "stacked"]
        both = bool(cfg.get("output", True)) and bool(cfg.get("camera", True))
        im.begin_disabled(not both)
        cur = cfg.get("layout", "separate")
        ch, i = im.combo("Files", layouts.index(cur) if cur in layouts else 0,
                         ["Separate videos (the camera and the WAV replay a session)",
                          "One video: the output on top, the camera below"])
        if ch:
            cfg["layout"] = layouts[i]
        im.end_disabled()
        if im.is_item_hovered(im.HoveredFlags_.allow_when_disabled):
            im.set_tooltip("Stacking needs both the output and the camera. It is made when the recording stops.")
        heights = [720, 1080, 1440, 0]
        w, h = app.scenes.size
        labels = [f"{x}p" for x in heights[:-1]] + [f"Full render ({w}×{h})"]
        cur = int(cfg.get("height", 1080))
        ch, i = im.combo("Output size", heights.index(cur) if cur in heights else 1, labels)
        if ch:
            cfg["height"] = heights[i]
        rates = [24, 25, 30, 50, 60]
        cur = int(cfg.get("fps", 30))
        ch, i = im.combo("Output frame rate", rates.index(cur) if cur in rates else 2, [f"{r} fps" for r in rates])
        if ch:
            cfg["fps"] = rates[i]
        _, cfg["folder"] = im.input_text("Folder", cfg.get("folder", "~/Videos/sfere"))
        im.end_disabled()
        im.same_line()
        if im.button("Open folder"):
            folder = Path(cfg.get("folder") or "~/Videos/sfere").expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["xdg-open", str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if rec:
            im.push_style_color(im.Col_.button, RECORDING)
            if im.button(f"Stop recording ({_clock(rec.elapsed)})"):
                app.stop_recording()
            im.pop_style_color()
            im.same_line()
            im.text_disabled(rec.status())
        elif im.button("Start recording (R)"):
            app.start_recording()
        if any(t.is_alive() for t in app.finishing):
            im.text_disabled("Finishing the last recording…")
        for line in app.record_log[-4:]:
            (im.text_disabled if line.startswith("Saved") else lambda t: im.text_colored((1, 0.6, 0.3, 1), t))(line)

    def _virtual_camera_settings(self):
        im, app = self.imgui, self.app
        from .outputs.vcam import NAME, setup_hint
        cfg = app.settings["virtual_camera"]
        im.separator_text("Virtual camera")
        ch, on = im.checkbox(f"Send the output to other apps as a camera named “{NAME}”", bool(cfg.get("enabled")))
        if ch:
            app.set_virtual_camera(on)
        sizes = [(640, 360), (1280, 720), (1920, 1080)]
        cur = (int(cfg.get("width", 1280)), int(cfg.get("height", 720)))
        ch, i = im.combo("Camera size", sizes.index(cur) if cur in sizes else 1, [f"{w}×{h}" for w, h in sizes])
        if ch:
            cfg["width"], cfg["height"] = sizes[i]
            if app.vcam:
                app.set_virtual_camera(True)
        if app.vcam_error:
            im.text_colored((1, 0.6, 0.3, 1), app.vcam_error)
        elif app.vcam:
            state = "running" if app.vcam.alive else f"stopped: {app.vcam.pipe.error or app.vcam.pipe.last_log()}"
            im.text_disabled(f"{app.vcam.where}, {app.vcam.size[0]}×{app.vcam.size[1]} at {app.vcam.fps} fps: {state}")
        if (app.vcam is None or app.vcam.backend == "pipewire") and (cfg.get("enabled") or app.vcam_error):
            im.text_disabled("OBS 30+ (Video Capture Device, PipeWire), Firefox and Chrome see PipeWire cameras.\n"
                             + setup_hint())

    def _touch_settings(self):
        im, app = self.imgui, self.app
        im.separator_text("Control window")
        modes = ["auto", "on", "off"]
        labels = ["Automatic (on when a touch screen is connected)", "On", "Off"]
        cur = app.settings["ui"].get("touch", "auto")
        ch, i = im.combo("Touch-friendly controls", modes.index(cur) if cur in modes else 0, labels)
        if ch:
            app.settings["ui"]["touch"] = modes[i]
            self.touch = app.touch = touch_mode(modes[i], app.touchscreen)
        im.text_disabled(f"Touch screen: {'connected' if app.touchscreen else 'none found'}.   "
                         f"Display: {'XWayland' if app.x11 else 'Wayland'}.")
        if not app.args.x11 and wants_xwayland(app.settings["ui"]["touch"], app.touchscreen) != app.x11:
            im.text_colored((1, 0.7, 0.3, 1), "Restart sfere to apply: touches reach sfere's windows only through XWayland.")

    # ---------------------------------------------------------------- debug
    def tab_debug(self):
        im, app = self.imgui, self.app
        b, a, eng = app.last_ball, app.last_audio, app.engine
        im.text(f"Ball: {b.state}  x {b.x:.3f} y {b.y:.3f} r {b.r:.3f}  speed {b.speed:.2f} accel {b.accel:.2f} "
                f"curvature {b.curvature:.2f}")
        im.text(f"Camera {eng.capture.fps:.1f} fps   tracker {eng.tracker.last_ms:.2f} ms   "
                f"render {app.scenes.last_frame_ms:.2f} ms   frame {app.frame_ms:.2f} ms   {app.fps:.1f} fps")
        im.text(f"Audio: bpm {a.bpm:.2f} locked {a.locked} phase {a.beat_phase:.2f} bar {a.bar} beats {a.beat_count}")
        an = eng.audio.analyser
        im.text(f"Onsets {len(an.onset_times)}  kicks {len(an.kick_times)}  tempo confidence {an.tempo_conf:.2f}")
        for m in app.scenes.messages[-10:]:
            im.text_wrapped(m)

    # ---------------------------------------------------------------- help
    def tab_help(self):
        """docs/guide.md, rendered: headings, paragraphs, lists, tables and code blocks."""
        im = self.imgui
        if self._guide is None:
            try:
                self._guide = parse_markdown(GUIDE.read_text())
            except OSError as e:
                self._guide = [("p", f"The guide is missing ({e}). It lives in docs/guide.md.")]
        base = im.get_style().font_size_base
        for kind, *rest in self._guide:
            if kind == "h":
                level, text = rest
                if level > 1:
                    im.spacing()
                im.push_font(None, base * {1: 1.7, 2: 1.35}.get(level, 1.12))
                (im.text if level < 3 else lambda t: im.text_colored((0.75, 0.65, 1, 1), t))(text)
                im.pop_font()
                if level == 2:
                    im.separator()
            elif kind == "p":
                im.text_wrapped(rest[0])
            elif kind == "li":
                depth, text = rest
                w = im.get_style().indent_spacing * depth
                if w:       # indent(0) would indent by the default amount
                    im.indent(w)
                if not re.match(r"\d+\. ", text):
                    im.bullet()
                im.text_wrapped(text)
                if w:
                    im.unindent(w)
            elif kind == "code":
                for line in rest[0]:
                    im.text_colored((0.6, 0.85, 0.6, 1), "  " + line)
            elif kind == "table":
                rows = rest[0]
                flags = im.TableFlags_.row_bg | im.TableFlags_.borders_inner_h | im.TableFlags_.sizing_stretch_prop
                if rows and im.begin_table(f"##t{id(rows)}", len(rows[0]), flags):
                    for r, row in enumerate(rows):
                        im.table_next_row()
                        for c in range(len(rows[0])):
                            im.table_next_column()
                            cell = row[c] if c < len(row) else ""
                            (im.text_disabled if r == 0 else im.text_wrapped)(cell)
                    im.end_table()
            elif kind == "gap":
                im.spacing()


def _inline(s: str) -> str:
    """Markdown inline markup to plain text: links keep their text, ** and ` go."""
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    return s.replace("**", "").replace("`", "")


def parse_markdown(text: str) -> list[tuple]:
    """The subset of Markdown docs/guide.md uses, as blocks for the Help tab:
    ("h", level, text), ("p", text), ("li", depth, text), ("code", lines), ("table", rows), ("gap",).
    A numbered item keeps its number in the text and is drawn without a bullet."""
    blocks, para, lines = [], [], text.splitlines()

    def flush():
        if para:
            blocks.append(("p", _inline(" ".join(para))))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append(("code", code))
        elif stripped.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [_inline(c.strip()) for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue
        elif m := re.match(r"(#{1,6})\s+(.*)", stripped):
            flush()
            blocks.append(("h", len(m.group(1)), _inline(m.group(2))))
        elif m := re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", line):
            flush()
            number = m.group(2) + " " if m.group(2)[0].isdigit() else ""
            blocks.append(("li", len(m.group(1)) // 2, number + _inline(m.group(3))))
        elif not stripped:
            flush()
            if blocks and blocks[-1][0] == "li":
                blocks.append(("gap",))
        elif blocks and blocks[-1][0] == "li" and not para and line.startswith("  "):
            depth, prev = blocks[-1][1], blocks[-1][2]       # a list item continued on the next line
            blocks[-1] = ("li", depth, prev + " " + _inline(stripped))
        else:
            para.append(stripped)
        i += 1
    flush()
    return blocks


def _clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m:02d}:{s:02d}"
