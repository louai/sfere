"""Persistent settings in ~/.config/sfere/settings.toml (read with tomllib, written by hand)."""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path

PATH = Path(os.environ.get("SFERE_CONFIG", Path.home() / ".config" / "sfere" / "settings.toml"))

DEFAULTS: dict = {
    "camera": {
        "device": "/dev/video0",
        "width": 1280,
        "height": 720,
        "fps": 30,
        "mirror": True,
        # Applied through V4L2 at start, restored on exit. None = leave as found.
        "exposure": 38,
        "gain": None,
        "lock_white_balance": True,
        "lock_focus": True,
        "focus": None,        # 0 (far) .. 250 (near) with lock_focus; None = where autofocus left it
        "zoom": 1.0,          # digital zoom: the tracker looks at 1/zoom of the frame, scaled up
        "zoom_center": [0.5, 0.5],
        "crop": [],           # [x0, y0, x1, y1]: the ball counts only inside (frame coords); [] = all
        "hw_zoom": None,      # the camera's own zoom/pan/tilt (V4L2), None = leave; changes the view
        "hw_pan": None,
        "hw_tilt": None,
        "steady_framerate": True,
    },
    "tracking": {
        "profile": "auto",  # auto | dark | lit
        "hue": 0.0,          # ball hue in degrees (red)
        "hue_tolerance": 15.0,
        "min_saturation": 0.55,
        "min_value": 0.24,    # dark stage: the sample ball is ~150/255 red
        "exclusion": [],      # list of [x0, y0, x1, y1] in normalized camera coords
    },
    "audio": {
        "sources": ["@DEFAULT_MONITOR@"],
        "gains": {},
        "latency_ms": 0.0,
    },
    "output": {
        "mode": "window",     # window | fullscreen | borderless
        "monitor": "",
        "start_on_external": True,   # output window on an external display at start and on hot-plug
        "render_width": 1920,
        "render_height": 1080,
        "render_scale": 1.0,
        "fps_limit": 0,       # 0 = the display's refresh rate
        "aspect": "fit",      # fit | fill | stretch
        "flip_x": False,
        "flip_y": False,
    },
    "recording": {
        "folder": "~/Videos/sfere",
        "output": True,       # the output, with the music
        "camera": True,       # the camera with the music, plus the music as a WAV, to replay a session
        "layout": "separate",  # separate files, or "stacked": output above camera in one video
        "height": 1080,       # output recording height; 0 = the render size
        "fps": 30,
    },
    "virtual_camera": {
        "enabled": False,
        "width": 1280,
        "height": 720,
        "fps": 30,
    },
    "cycle": {
        "enabled": False,     # move to another scene every `seconds`
        "seconds": 30,
        "order": "in order",  # "in order" | "shuffle"
        "on_beat": True,      # with a locked tempo, change on the next beat
    },
    "music": {
        "genre": "techno",    # a key of the genres (music/genres.py; edited in the Music tab)
        "mix_bars": 16,       # length of a transition
        "max_stretch": 0.08,  # how far a track may be sped up or slowed down
        "follow_movement": True,   # nudge the playing track's tempo toward the movement
        "volume": 1.0,
        "favorites_more_often": True,   # a set picks its genre's favorites (L in a set) more often
    },
    "projection": {
        # Front projection with the camera on the projector (sfere/projection). Corners and masks
        # are in the projector's frame: x right, y down, 0..1.
        "enabled": False,      # warp to the corners, masks; with the setup measured, the ball by the camera
        "steady_exposure": True,   # the setup may lengthen the camera's exposure to whole turns of a DLP color wheel
        "corners": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],   # top-left, top-right, bottom-right, bottom-left
        "masks": [],           # polygons where no light goes
        "light": "all",        # from the surfaces the setup found: "all", "seen" (where the camera saw the
                               # projection land), or a list of flat faces, e.g. [1, 2]
        "ball_mask": True,     # a dark disc keeps the projector's light off the ball
        "mask_size": 2.0,      # its radius in ball radii
        "mask_margin": 0.006,  # plus this, as a fraction of the output width
        "mask_feather": 0.006,
        "mask_offset": [0.0, 0.0],   # nudges the disc onto the ball: the camera sees it from a little off the lens
        "mask_spread_ms": 40.0,      # the disc covers the predicted path this long either side
        "latency_adjust_ms": 0.0,    # added to the measured projector -> camera delay
        "lead_visuals": True,  # visuals follow where the ball will be when the frame reaches the wall
        "avoid_colors": True,  # keep colors the camera could take for the ball out of the projection
        "avoid_margin": 10.0,  # degrees beyond the ball's hue tolerance
        "dim_when_lost": True,  # dim the projection while the ball is lost, so the camera can find it again
        "lost_level": 0.15,
        # The camera away from the projector (sfere/projection/rig.py): a setup near the lens, then
        # one from the camera's place, put both in 3D, and the ball's distance comes from its size
        "camera_apart": False,
        "camera_distance_m": 0.9,    # from the camera to the projector's lens, measured
        "units": "metric",           # lengths shown and entered in "metric" or "imperial" (feet and inches)
        "camera_hfov_deg": 0.0,      # the camera's horizontal field of view; 0 = worked out by the setup
        "ball_diameter_mm": 80.0,    # set by "measure the ball at the wall" (it also absorbs the tracker's
                                     # reading of the ball's size and an error in the distance above)
        "depth_smoothing_s": 0.15,   # the ball's distance changes this smoothly
        # Whose eyes the picture is made for (sfere/projection/pov.py): "projector", "camera", or
        # "custom" (needs the camera apart): an eye at pov_eye looking at pov_target, in the room
        # as seen from the projector (m: x right, y up, z ahead); empty = the camera, the wall's middle.
        # pov_follow (custom only) tracks the ball in two axes: "look" = the eye turns to the ball (pan
        # and tilt), "move" = the eye moves with the ball (left-right and up-down, keeping its distance
        # ahead); "off" = still. Smoothed over pov_follow_smoothing_s.
        "lens": "measured",          # the camera's lens bending lines (sfere/projection/lens.py): "measured"
                                     # by the setup, "manual", or "off"
        "lens_corner_pct": 0.0,      # manual: how far the picture's corner moves when straightened (+ = barrel)
        "pov": "projector",
        "pov_eye": [],
        "pov_target": [],
        "pov_follow": "off",
        "pov_follow_smoothing_s": 0.3,
    },
    "bounce": {
        # Bouncing ball mode (O): sfere's own ball moving through harmonic shapes (sfere/bounce.py)
        "speed": 0.5,          # picture heights a second, about
        "follow_tempo": True,  # with the music's tempo known, a whole number of bars per turn of the shape
    },
    "ui": {
        # auto = on when a touch screen is connected: larger controls, finger scrolling, and
        # XWayland so touches reach the window (sfere/touch.py)
        "touch": "auto",      # auto | on | off
    },
    "scene": "Rave",
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load() -> dict:
    try:
        with open(PATH, "rb") as f:
            return _merge(DEFAULTS, tomllib.load(f))
    except FileNotFoundError:
        return copy.deepcopy(DEFAULTS)
    except tomllib.TOMLDecodeError:
        PATH.rename(PATH.with_suffix(".toml.broken"))
        return copy.deepcopy(DEFAULTS)


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(type(v))


def _key(k: str) -> str:
    return k if k.replace("_", "").replace("-", "").isalnum() else _value(k)


def dumps(data: dict) -> str:
    lines, tables = [], []
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            lines.append(f"{_key(k)} = {_value(v)}")
    for name, table in tables:
        lines.append(f"\n[{_key(name)}]")
        for k, v in table.items():
            if v is not None:
                lines.append(f"{_key(k)} = {_value(v)}")
    return "\n".join(lines) + "\n"


def save(data: dict) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(dumps(data))
    tmp.replace(PATH)
