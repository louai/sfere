"""Smaller unit checks: motion events, settings round trip, shader hot reload, ball mapping."""
from __future__ import annotations

import math
import time

import moderngl
import pytest

from sfere import settings
from sfere.ballfilter import BallFilter, BallState
from sfere.scenes import map_ball
from sfere.tracker import Observation


def feed(filt, path, t0=0.0, dt=1 / 30):
    events = []
    t = t0
    for p in path:
        t += dt
        filt.update(None if p is None else Observation(x=p[0], y=p[1], r=0.03, conf=1.0, t=t), t)
        events += filt.state_at(t).events
    return events, t


def test_lost_found_stall_loop():
    f = BallFilter()
    # fast sweep then a sudden stop -> stall
    fast = [(0.1 + 0.03 * i, 0.5) for i in range(20)]
    stop = [(0.1 + 0.03 * 19, 0.5)] * 15
    ev, t = feed(f, fast + stop)
    assert "found" in ev and "stall" in ev
    # disappear for 0.5 s -> lost; come back -> found
    ev, t = feed(f, [None] * 15 + [(0.5, 0.5)] * 5, t)
    assert ev.index("lost") < ev.index("found")
    # two full circles in ~1.2 s -> loop
    circle = [(0.5 + 0.2 * math.cos(a), 0.5 + 0.2 * math.sin(a)) for a in [i * 2 * math.pi / 18 for i in range(40)]]
    ev, t = feed(f, circle, t)
    assert "loop" in ev


def test_settings_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PATH", tmp_path / "s.toml")
    s = settings.load()
    s["tracking"]["exclusion"] = [[0.9, 0.0, 1.0, 1.0]]
    s["audio"]["gains"] = {"alsa_output.x.monitor": 0.5, "@DEFAULT_MONITOR@": 1.0}
    s["scene"] = "Museum"
    settings.save(s)
    back = settings.load()
    assert back["tracking"]["exclusion"] == [[0.9, 0.0, 1.0, 1.0]]
    assert back["audio"]["gains"]["@DEFAULT_MONITOR@"] == 1.0
    assert back["scene"] == "Museum"


def test_map_ball_fit_and_fill():
    b = BallState(x=1.0, y=0.0, r=0.1, visible=1)
    # 16:9 camera on a 21:9 screen, fit: the camera rect is narrower than the screen
    sb = map_ball(b, 21 / 9, 16 / 9, "fit")
    assert 0.5 < sb.u < 1.0 and abs(sb.v - 1.0) < 1e-6
    sb = map_ball(b, 21 / 9, 16 / 9, "fill")
    assert abs(sb.u - 1.0) < 1e-6 and sb.v > 1.0  # cropped top/bottom
    sb = map_ball(b, 21 / 9, 16 / 9, "stretch")
    assert (sb.u, sb.v) == (1.0, 1.0)


def test_shader_hot_reload(tmp_path):
    from sfere.fx.shaders import ShadertoyEffect
    from sfere.render.gl import GL
    from sfere.scenes import Scene
    ctx = moderngl.create_standalone_context(require=330, backend="egl")
    gl = GL(ctx)
    p = tmp_path / "x.glsl"
    p.write_text("void mainImage(out vec4 c, in vec2 q) { c = vec4(1.0, 0.0, 0.0, 1.0); }\n")
    idx = {"shadertoy:x": (ShadertoyEffect, p)}
    s = Scene(gl, {"name": "t", "layers": [{"effect": "shadertoy:x", "values": {"gain": 0.5}}]}, (64, 36), idx)
    time.sleep(0.01)
    p.write_text("void mainImage(out vec4 c, in vec2 q) { c = vec4(0.0, 1.0, 0.0, 1.0); }\n")
    msgs = s.reload_changed(idx)
    assert msgs == ["shadertoy:x: reloaded"] and s.layers[0].values["gain"] == 0.5
    p.write_text("void mainImage(out vec4 c, in vec2 q) { c = oops; }\n")
    msgs = s.reload_changed(idx)
    assert "error" in msgs[0]  # broken save: reported, scene keeps running
    s.release()
    ctx.release()


def test_touchscreen_detection_and_backend(tmp_path):
    from sfere.touch import touch_mode, touchscreen_present, wants_xwayland
    (tmp_path / "c13:65").write_text("E:ID_INPUT=1\nE:ID_INPUT_TOUCHPAD=1\n")
    assert not touchscreen_present(tmp_path)
    (tmp_path / "c13:72").write_text("E:ID_INPUT=1\nE:ID_INPUT_TOUCHSCREEN=1\n")
    assert touchscreen_present(tmp_path)
    assert not touchscreen_present(tmp_path / "missing")
    assert touch_mode("auto", True) and not touch_mode("auto", False)
    assert touch_mode("on", False) and not touch_mode("off", True)
    wayland = {"WAYLAND_DISPLAY": "wayland-0"}
    assert wants_xwayland("auto", True, wayland)
    assert not wants_xwayland("off", True, wayland)
    assert not wants_xwayland("on", False, wayland)     # large controls only: nothing to route
    assert not wants_xwayland("auto", True, {})          # already on X11


def test_guide_renders_in_help_tab():
    from sfere.ui import GUIDE, TABS, parse_markdown
    blocks = parse_markdown(GUIDE.read_text())
    headings = [b[2] for b in blocks if b[0] == "h"]
    assert headings[0] == "sfere guide" and "Using a touch screen" in headings
    items = [b for b in blocks if b[0] == "li"]
    assert any(b[1] == 1 for b in items)                              # nested list
    assert any(b[2].startswith("1. ") for b in items)                 # numbered steps keep numbers
    keys = next(b[1] for b in blocks if b[0] == "table" and b[1][0] == ["Key", "Action"])
    assert ["Ctrl+Q", "Quit"] in keys
    text = " ".join(str(b) for b in blocks)
    assert "**" not in text and "](" not in text
    assert all(t in text for t in TABS)


def test_scene_library_file(tmp_path, monkeypatch):
    from sfere import library
    monkeypatch.setattr(settings, "PATH", tmp_path / "settings.toml")
    # first start after the upgrade: legacy layer edits from settings.toml are carried over
    legacy = {"scene_layers": {"Rave": [{"effect": "orb"}]}}
    specs = library.load(legacy)
    rave = next(s for s in specs if s["name"] == "Rave")
    assert rave["layers"] == [{"effect": "orb"}] and rave["preset"] == "Rave"
    specs.append(library.blank(library.unique_name("Rave", [s["name"] for s in specs])))
    library.save(specs)
    assert library.load({}) == specs and specs[-1]["name"] == "Rave 2"
    library.path().write_text("{ not json")
    assert [s["name"] for s in library.load({})][0] == "Rave"       # broken file: defaults, file kept aside
    assert (tmp_path / "scenes.json.broken").exists()


def test_new_built_in_scenes_join_an_existing_library(tmp_path, monkeypatch):
    import json
    from sfere import library
    monkeypatch.setattr(settings, "PATH", tmp_path / "settings.toml")
    # a library saved before Slipstream existed, where the user deleted Museum
    old = [s for s in library.defaults() if s["name"] in library.FIRST_PRESETS and s["name"] != "Museum"]
    library.path().write_text(json.dumps({"version": 1, "scenes": old}))
    names = [s["name"] for s in library.load({})]
    newer = [p["name"] for p in library.PRESETS if p["name"] not in library.FIRST_PRESETS]
    assert names[len(old):] == newer and newer[0] == "Slipstream" and "Museum" not in names
    library.save(library.load({}))
    assert [s["name"] for s in library.load({})].count("Slipstream") == 1     # added once
    specs = library.load({})
    library.save([s for s in specs if s["name"] != "Slipstream"])
    assert "Slipstream" not in [s["name"] for s in library.load({})]          # deleting it sticks


def test_missing_input_files_are_refused(tmp_path, capsys):
    from sfere.__main__ import main
    for argv in (["--video", str(tmp_path / "nope.mp4")], ["--audio-file", str(tmp_path / "nope.wav")]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2 and "no such file" in capsys.readouterr().err


def test_webcam_modes_and_fallback(monkeypatch, tmp_path):
    """A webcam's modes from v4l2-ctl (MJPG preferred); a missing device falls back to one connected."""
    import subprocess
    from sfere import camera
    listing = """ioctl: VIDIOC_ENUM_FMT
	[0]: 'MJPG' (Motion-JPEG, compressed)
		Size: Discrete 1280x720
			Interval: Discrete 0.011s (90.000 fps)
			Interval: Discrete 0.033s (30.000 fps)
		Size: Discrete 640x480
			Interval: Discrete 0.008s (120.000 fps)
	[1]: 'YUYV' (YUYV 4:2:2)
		Size: Discrete 1920x1080
			Interval: Discrete 0.200s (5.000 fps)
"""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, listing, ""))
    assert camera.camera_modes("/dev/video1") == [(1280, 720, 90.0), (1280, 720, 30.0), (640, 480, 120.0)]
    monkeypatch.setattr(camera, "list_cameras", lambda: [{"path": "/dev/v4l/by-id/elp", "device": "/dev/video1",
                                                           "name": "Global Shutter Camera"}])
    dev, note = camera.pick_device(str(tmp_path / "video0"))
    assert dev == "/dev/v4l/by-id/elp" and "Global Shutter Camera" in note
    here = tmp_path / "video3"
    here.touch()
    assert camera.pick_device(str(here)) == (str(here), "")
    assert not camera.CaptureThread("/dev/v4l/by-id/elp", lambda f, t: None).is_file


def test_favorites(tmp_path):
    """Favorite the playing or the prior track; kept on disk; a set's picker prefers favorites."""
    import random
    from types import SimpleNamespace
    from sfere.app import App
    from sfere.music.favorites import Favorites
    from sfere.music.picker import choose
    fav = Favorites(tmp_path / "favorites.json")
    tracks = [{"id": f"t{i}", "title": f"T{i}", "artist": f"A{i}", "bpm": 128.0, "key": "8A", "duration": 300,
               "link": f"https://audius.co/t{i}"} for i in range(4)]
    # the App's track and favorite logic, without a window
    app = SimpleNamespace(favorites=fav, last_set=[], dj_log=[], settings={"music": {"genre": "techno"}},
                          dj=SimpleNamespace(history=tracks[:3], playing=tracks[2]))
    app.track = App.track.__get__(app)
    assert app.track("playing")["id"] == "t2" and app.track("prior")["id"] == "t1"
    assert "♥" in App.favorite(app, "prior") and fav.has("t1")
    assert "Already" in App.favorite(app, "prior", True)
    App.favorite(app, "playing")
    assert "No longer" in App.favorite(app, "playing") and not fav.has("t2")
    app.dj, app.last_set = None, tracks[:3]
    assert app.track("prior")["id"] == "t2" and app.track("playing") is None
    # on disk, newest first, with an .m3u; for the genre it was made in
    again = Favorites(tmp_path / "favorites.json")
    assert [t["id"] for t in again.tracks] == ["t1"] and again.for_genre("techno")[0]["set_genre"] == "techno"
    assert "https://audius.co/t1" in (tmp_path / "favorites.m3u").read_text()
    # the picker prefers a favorite among equals
    pool = [dict(t) for t in tracks]
    pool[3]["fav"] = True
    assert choose(pool, 128.0, None, set(), n=1, rng=random.Random(0))[0]["id"] == "t3"


def test_bouncing_ball():
    """Each time a new harmonic shape; the ball stays in the picture, moves at about the pace asked,
    and with a tempo the shape comes round in a whole number of bars."""
    import math
    import numpy as np
    from sfere.bounce import BouncingBall, to_canvas
    names = set()
    for seed in range(40):
        b = BouncingBall(seed)
        names.add(b.shape.name.split(",")[0])
        t, pts = 0.0, []
        for _ in range(600):
            st = b.ball(t, 16 / 9, 0.5, 120.0 if seed % 2 else 0.0)
            pts.append((st.x, st.y))
            t += 1 / 60
        P = np.array(pts)
        assert P.min() > 0.03 and P.max() < 0.97 and st.state == "tracking" and st.visible == 1.0
        if seed % 2:
            turn = 2 * math.pi * b.shape.turns / b.rate
            bars = turn / 2.0                                    # a bar at 120 BPM: 2 s
            assert abs(bars - round(bars)) < 0.01
        else:
            speed = np.linalg.norm(np.diff(P * (16 / 9, 1), axis=0), axis=1).mean() * 60
            assert 0.3 < speed < 0.7
    assert len(names) >= 6
    sb = to_canvas(st, 16 / 9)
    assert abs(sb.u - st.x) < 1e-9 and abs(sb.v - (1 - st.y)) < 1e-9 and abs(sb.x - sb.u * 16 / 9) < 1e-9
