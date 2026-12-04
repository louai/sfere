"""sfere's MCP server: lets an agent drive the running sfere.

Run as `sfere mcp` (stdio transport). Register it with an MCP client such as Claude Code:
    claude mcp add --scope user sfere -- ~/.local/bin/sfere mcp
It needs no extra packages: it speaks MCP's JSON-RPC over stdin/stdout and forwards each
tool to the running app through its control socket (sfere/control.py), so the agent sees
and changes the same scenes, layers and outputs as the person at the control window.
"""
from __future__ import annotations

import json
import sys

from .control import send_control

PROTOCOL = "2025-06-18"
SOURCES = ("audio.sub, audio.bass, audio.mid, audio.high, audio.level, audio.beat, audio.beat_phase, "
           "ball.speed, ball.accel, ball.curvature")
SCENE = {"description": "A scene's name (or a unique part of it) or its number from 1.",
         "type": ["string", "integer"]}
LAYER = {"description": "Layer number in the current scene: 1 is the bottom (drawn first), the highest is on top.",
         "type": "integer"}


def _obj(props=None, required=()):
    return {"type": "object", "properties": props or {}, "required": list(required), "additionalProperties": False}


TOOLS = [
    ("status", "What sfere is doing now: current scene and the list of scenes, frame rate, the ball (tracking/lost, "
     "position, speed), the music (tempo, lock, band levels, audio sources), camera, output (fullscreen display, "
     "blackout, freeze), recording, virtual camera, and recent messages such as shader errors.", _obj(), "status"),
    ("list_scenes", "Every scene in the library in order (the first nine are on the number keys), with its layers "
     "and whether it's a built-in that can be reset.", _obj(), "list_scenes"),
    ("get_scene", "The current scene live: crossfade, palette, post settings, and each layer (numbered from 1 at the "
     "bottom) with its effect, on/off and every parameter's value, range, default and binding. With scene: another "
     "scene's saved spec.", _obj({"scene": SCENE}), "get_scene"),
    ("list_effects", "Effects that can be added as layers: built-in effects (with a one-line description) and "
     "Shadertoy/ISF shaders (keys like 'isf:vidvox/Bad TV'). Filters process the layers below them.",
     _obj({"query": {"type": "string", "description": "Part of the effect key."}}), "list_effects"),
    ("screenshot", "Save what the output shows right now as a PNG and return its path (look at it to judge a change). "
     "window 'control' saves the control window instead, on the given tab.",
     _obj({"path": {"type": "string", "description": "Where to save; default ~/.cache/sfere/output-<time>.png"},
           "width": {"type": "integer", "default": 1280, "description": "Scale down to this width."},
           "window": {"type": "string", "enum": ["output", "control"], "default": "output"},
           "tab": {"type": "string", "description": "With window 'control': the tab to show (e.g. Projection)."},
           "scroll": {"type": "number", "description": "With window 'control': scroll the tab down this far (pixels)."}}),
     "screenshot"),
    ("select_scene", "Switch the output to a scene, with the crossfade (or at once).",
     _obj({"scene": SCENE, "immediate": {"type": "boolean", "default": False}}, ["scene"]), "select_scene"),
    ("new_scene", "Create a scene after the current one and switch to it: blank (backdrop and orb) or a copy of the "
     "current scene.", _obj({"copy_current": {"type": "boolean", "default": False},
                             "name": {"type": "string", "description": "Its name (must be unique)."}}), "new_scene"),
    ("rename_scene", "Rename the current scene.", _obj({"name": {"type": "string"}}, ["name"]), "rename_scene"),
    ("delete_scene", "Delete the current scene (can't be undone; needs confirm=true) and crossfade to its neighbour.",
     _obj({"confirm": {"type": "boolean"}}, ["confirm"]), "delete_scene"),
    ("move_scene", "Move the current scene earlier (-1) or later (+1) in the list, which changes its number key.",
     _obj({"delta": {"type": "integer"}}, ["delta"]), "move_scene"),
    ("reset_scene", "Put a built-in scene back the way sfere ships it (replaces its layers; needs confirm=true).",
     _obj({"confirm": {"type": "boolean"}}, ["confirm"]), "reset_scene"),
    ("cycle", "Cycle through the scenes automatically: on/off, every N seconds, in list order or shuffled, and "
     "whether a due change waits for the next beat (when the tempo is locked). Any manual scene change restarts "
     "the countdown.", _obj({"on": {"type": "boolean"}, "seconds": {"type": "number"},
                             "order": {"type": "string", "enum": ["in order", "shuffle"]},
                             "on_beat": {"type": "boolean"}}), "cycle"),
    ("set_look", "Change the current scene's post settings (decay, bloom, bloom_threshold, exposure, vignette, zoom, "
     "rotate, hue_shift, kaleido, kaleido_spin), its palette (hex colors the effects take their colors from) or "
     "the crossfade time.", _obj({"post": {"type": "object", "description": "{setting: value}"},
                                  "palette": {"type": "array", "items": {"type": "string"}},
                                  "crossfade_s": {"type": "number"}}), "set_look"),
    ("set_layer", "Change a layer's parameters (names and ranges from get_scene; values are clamped to the range; "
     "colors as hex) and/or turn it on or off.",
     _obj({"layer": LAYER, "values": {"type": "object", "description": "{param: value}"},
           "enabled": {"type": "boolean"}}, ["layer"]), "set_layer"),
    ("add_layer", "Add an effect on top of the current scene (keys from list_effects).",
     _obj({"effect": {"type": "string"}}, ["effect"]), "add_layer"),
    ("layer_tool", "Remove a layer, move it up (towards the top) or down, duplicate it, or reset it to default "
     "settings without bindings.",
     _obj({"layer": LAYER, "action": {"type": "string", "enum": ["remove", "up", "down", "duplicate", "reset"]}},
          ["layer", "action"]), "layer_tool"),
    ("bind", "Make a number setting follow the music or the ball: between at_rest (quiet / still) and at_full "
     "(loud / fast), with smoothing in seconds. target is 'post.<setting>' or '<layer>.<param>' (e.g. '3.size'). "
     f"source is one of: {SOURCES}; null stops the binding.",
     _obj({"target": {"type": "string"}, "source": {"type": ["string", "null"]},
           "at_rest": {"type": "number"}, "at_full": {"type": "number"},
           "smoothing_s": {"type": "number", "default": 0.15}}, ["target"]), "bind"),
    ("show", "Show controls: blackout, freeze the output, pause (stop rendering the output altogether; the "
     "projector keeps the last frame), mirror the camera, the debug marker, fullscreen on a display (name from "
     "status), back to a window, or one tap of tap tempo. bouncing_ball: true/false, or 'new' for another shape: "
     "sfere's own ball moving through harmonic shapes (Lissajous, bouncing off the edges or along the floor, roses, "
     "spirographs, harmonographs) instead of the tracked one, a new one at random each time; bounce_speed (picture "
     "heights a second, 0.1-2), bounce_with_music (a whole number of bars per turn once the tempo is known).",
     _obj({"blackout": {"type": "boolean"}, "freeze": {"type": "boolean"}, "pause": {"type": "boolean"},
           "mirror": {"type": "boolean"},
           "debug_marker": {"type": "boolean"}, "fullscreen": {"type": "string"}, "window": {"type": "boolean"},
           "tap_tempo": {"type": "boolean"}, "bouncing_ball": {"type": ["boolean", "string"]},
           "bounce_speed": {"type": "number"}, "bounce_with_music": {"type": "boolean"}}), "show"),
    ("record", "Start or stop recording, or read its status. Recordings go to ~/Videos/sfere: the output and the "
     "camera, each with the music added when the recording stops, and the music as WAV, as separate files or (layout 'stacked') as one video with the output "
     "on top and the camera below. Settings (output, camera, layout, height 720/1080/1440/0 for full, fps, "
     "folder) can change while not recording. Files are finished in the background after stop; status lists them.",
     _obj({"action": {"type": "string", "enum": ["start", "stop", "status"], "default": "status"},
           "output": {"type": "boolean"}, "camera": {"type": "boolean"}, "height": {"type": "integer"},
           "fps": {"type": "integer"}, "folder": {"type": "string"},
           "layout": {"type": "string", "enum": ["separate", "stacked"]}}), "record"),
    ("virtual_camera", "Turn the virtual camera named 'sfere' on or off, or change its size; returns where other apps "
     "find it.", _obj({"on": {"type": "boolean"}, "width": {"type": "integer"}, "height": {"type": "integer"}}),
     "virtual_camera"),
    ("list_videos", "Videos sfere can play instead of the webcam: its own recordings (a camera recording comes "
     "with its music) and clips in ~/Videos/Camera, numbered.", _obj(), "list_videos"),
    ("play_video", "Play a video as the input instead of the webcam (number from list_videos, or a path), or "
     "'webcam' to go back. A sfere camera recording also plays the music recorded with it.",
     _obj({"video": {"type": ["string", "integer"]}}, ["video"]), "play_video"),
    ("music_status", "The DJ set: the tempo read from the ball's movement (bpm, cycle, confidence), the target "
     "BPM (locked / manual), the playing tempo, the genre, and the queue (playing, next, planned) of Audius tracks "
     "with links.", _obj(), "music_status"),
    ("music_start", "Start a DJ set: sfere picks Audius tracks near the movement's tempo in the genre (see "
     "music_genres), beat-matches and mixes them, and follows the movement's tempo.",
     _obj({"genre": {"type": "string", "description": "A genre key from music_genres."}}), "music_start"),
    ("music_stop", "Stop the DJ set (the set list is saved to ~/Music/sfere).", _obj(), "music_stop"),
    ("music_skip", "Mix into the next track now (a short 4-bar mix on the next bar).", _obj(), "music_skip"),
    ("music_favorite", "Favorite the DJ set's playing track (track 'playing') or the one before it ('prior'; after a "
     "set stops, the last it played); favorite=false unfavorites; track 'none' with list=true just lists the "
     "favorites. Favorites are saved in ~/Music/sfere/favorites.json/.m3u and picked more often in their genre's sets.",
     _obj({"track": {"type": "string", "enum": ["playing", "prior", "none"], "default": "playing"},
           "favorite": {"type": "boolean", "default": True}, "list": {"type": "boolean"}}), "music_favorite"),
    ("music_tempo", "Steer the set's tempo: lock the target, set a manual BPM (0 or null to follow the movement "
     "again), whether the playing track's tempo follows changes, or the genre.",
     _obj({"lock": {"type": "boolean"}, "manual_bpm": {"type": ["number", "null"]}, "follow": {"type": "boolean"},
           "genre": {"type": "string", "description": "A genre key from music_genres."}}), "music_tempo"),
    ("music_genres", "The set's genres (editable): each with key, name, BPM range, the Audius genres it searches "
     "or keeps, keywords searched for (Audius has no genre for e.g. SWANA or South Asian dance music, so those "
     "are found by keyword), Audius genres excluded, and whether tracks tagged at half/double tempo count.",
     _obj(), "music_genres"),
    ("music_genre_save", "Create or change a genre: {key?, name, bpm: [min, max], audius: [...], keywords: [...], "
     "exclude: [...], avoid: [words in titles that rule a track out], octaves: bool}. Without a key it's a new genre.",
     _obj({"genre": {"type": "object"}}, ["genre"]), "music_genre_save"),
    ("music_genre_delete", "Delete a genre by key.", _obj({"key": {"type": "string"}}, ["key"]), "music_genre_delete"),
    ("camera_snapshot", "Save what the camera sees right now as a PNG and return its path (look at it). Drawn on top "
     "(overlay, default on): the pixels the tracker takes for the ball (green), the ball, and with a projection "
     "setup the projector's frame, the picture's corners, the masks and the dark disc over the ball (pink).",
     _obj({"path": {"type": "string"}, "overlay": {"type": "boolean", "default": True},
           "width": {"type": "integer", "default": 1280}}), "camera_snapshot"),
    ("camera", "The webcam's exposure (lower: darker, less blur; the lit ball should stay colored, not white), "
     "gain, and focus (0 far .. 250 near; auto_focus true hands it back to the camera); digital zoom (1-4, the "
     "tracker looks at part of the frame around zoom_center [x, y], 0..1) and crop ([x0, y0, x1, y1]: the ball "
     "counts only inside; [] for none), neither of which affects the projection setup; and the camera's own "
     "hw_zoom/hw_pan/hw_tilt (V4L2), which change its view (run the projection setup again). Saved like the Camera tab. "
     "The result lists the webcams connected and the current one's modes; device (a path from that list) switches "
     "webcam, mode [width, height, fps] picks one of its modes (run the projection setup again after either).",
     _obj({"device": {"type": "string"}, "mode": {"type": "array", "items": {"type": "number"}},
           "exposure": {"type": "integer"}, "gain": {"type": "integer"}, "focus": {"type": "integer"},
           "auto_focus": {"type": "boolean"}, "zoom": {"type": "number"},
           "zoom_center": {"type": "array", "items": {"type": "number"}},
           "crop": {"type": "array", "items": {"type": "number"}}, "hw_zoom": {"type": "integer"},
           "hw_pan": {"type": "integer"}, "hw_tilt": {"type": "integer"}}), "camera"),
    ("calibrate_ball", "Calibrate the ball's color from the camera: at x, y (0..1 of the camera image, not mirrored) "
     "or, without them, where the tracked ball is (else the most saturated bright spot). Black out the projector "
     "first so only the ball is lit.",
     _obj({"x": {"type": "number"}, "y": {"type": "number"}}), "calibrate_ball"),
    ("projection", "Front projection (projector on a wall, the performer in front, the webcam on the projector). "
     "action 'setup' runs the automatic setup (10-15 s of patterns on the projector: mapping camera to projector, "
     "steadying a DLP projector's colors for the camera, the delay, how the camera sees projected colors); poll "
     "with 'status'. On a surface that isn't flat (a corner, a column, a round object) the setup measures it and "
     "finds its flat faces (status 'surface'); light: 'all', 'seen' (only where the camera saw the projection "
     "land) or a list of faces, e.g. [1, 2]. Settings: enabled (projection mapping), "
     "ball_mask (dark disc keeping light off the ball), mask_size (ball radii), nudge_disc_px [dx, dy] (moves the "
     "disc onto the ball), latency_adjust_ms, lead_visuals, avoid_colors (keep the ball's color out of the "
     "projection), avoid_margin (degrees), dim_when_lost, lost_level, corners (4 [x, y] in 0..1 of the projector's "
     "frame: TL, TR, BR, BL), add_mask ([[x, y], ...]), delete_mask (number), clear_masks, test ('card', 'white' "
     "with the disc and masks dark against it, or 'off'), guides "
     "(outline, corners, masks and disc on the wall). 'forget' (confirm=true) drops the measurements. "
     "Camera standing apart from the projector: camera_apart=true, camera_distance_m (camera to the projector's "
     "lens), then 'setup_lens' with the camera near the projector's lens looking the same way, then the camera to "
     "its place and 'setup'; both must see a surface that isn't flat (a corner). The ball is then placed in 3D, its "
     "distance from its size: 'measure_ball' while the ball is held against the wall sets ball_diameter_mm. "
     "camera_hfov_deg 0 = worked out. 'forget_lens' drops the setup near the lens. Lengths may be given in feet "
     "and inches instead: camera_distance_ft and camera_distance_in (added, e.g. 3 and 2 for 3'2\"), "
     "ball_diameter_in; units ('metric' or 'imperial') sets how the app shows them. pov: whose eyes the picture is "
     "made for on a corner or curve: 'projector', 'camera', or 'custom' (needs the camera apart and both setups) "
     "with pov_eye and pov_target as [right, up, ahead] in meters in the room as seen from the projector ([] = the "
     "camera's place / the wall's middle); the corners then work as seen from that eye. pov_follow (custom only) "
     "tracks the ball in two axes: 'look' turns the eye to the ball (pan and tilt), 'move' moves the eye with it "
     "(left-right and up-down, keeping its distance ahead), 'off' (default) keeps it still. lens: the camera's lens "
     "distortion, 'measured' by the setup on the wall's flat faces, 'manual' (lens_corner_pct: how far the "
     "picture's corners move when straightened, + for barrel) or 'off'; status 'lens' says what was measured.",
     _obj({"action": {"type": "string", "enum": ["status", "setup", "setup_lens", "measure_ball", "cancel", "forget",
                                                 "forget_lens"], "default": "status"},
           "camera_apart": {"type": "boolean"}, "camera_distance_m": {"type": "number"},
           "camera_hfov_deg": {"type": "number"}, "ball_diameter_mm": {"type": "number"},
           "camera_distance_ft": {"type": "number"}, "camera_distance_in": {"type": "number"},
           "ball_diameter_in": {"type": "number"}, "units": {"type": "string", "enum": ["metric", "imperial"]},
           "pov": {"type": "string", "enum": ["projector", "camera", "custom"]},
           "lens": {"type": "string", "enum": ["measured", "manual", "off"]}, "lens_corner_pct": {"type": "number"},
           "pov_eye": {"type": "array", "items": {"type": "number"}},
           "pov_target": {"type": "array", "items": {"type": "number"}},
           "pov_follow": {"type": "string", "enum": ["off", "look", "move"]},
           "enabled": {"type": "boolean"}, "ball_mask": {"type": "boolean"}, "mask_size": {"type": "number"},
           "nudge_disc_px": {"type": "array", "items": {"type": "number"}},
           "reset_disc_offset": {"type": "boolean"}, "latency_adjust_ms": {"type": "number"},
           "lead_visuals": {"type": "boolean"}, "avoid_colors": {"type": "boolean"}, "avoid_margin": {"type": "number"},
           "dim_when_lost": {"type": "boolean"}, "lost_level": {"type": "number"},
           "corners": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
           "reset_corners": {"type": "boolean"},
           "add_mask": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
           "delete_mask": {"type": "integer"}, "clear_masks": {"type": "boolean"},
           "test": {"type": "string", "enum": ["card", "white", "off"]},
           "guides": {"type": "boolean"}, "light": {"type": ["string", "array"], "items": {"type": "integer"}},
           "confirm": {"type": "boolean"}}), "projection"),
    ("audio", "List the audio sources (other apps' output, mics, line-ins) and which are on; turn one on or off; "
     "set an active source's gain (0–4).",
     _obj({"enable": {"type": "string"}, "disable": {"type": "string"}, "source": {"type": "string"},
           "gain": {"type": "number"}}), "audio"),
]
COMMANDS = {name: cmd for name, _, _, cmd in TOOLS}
NOT_RUNNING = ("sfere isn't running (or its control socket is off). Ask the user to start it: "
               "type `sfere` in a terminal or open it from the app drawer.")


def call(name: str, args: dict) -> tuple[dict, bool]:
    cmd = COMMANDS.get(name)
    if cmd is None:
        return {"message": f"Unknown tool {name}"}, True
    reply = send_control({"cmd": cmd, **args}, timeout=40)
    if reply is None:
        return {"message": NOT_RUNNING}, True
    return reply, not reply.get("ok", True)


def handle(req: dict) -> dict | None:
    method, rid = req.get("method"), req.get("id")
    if method == "initialize":
        ver = (req.get("params") or {}).get("protocolVersion") or PROTOCOL
        result = {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": {"name": "sfere", "version": "1.0"},
                  "instructions": "Drives the user's running sfere: music-reactive visuals around a tracked "
                                  "juggling ball, shown live on a projector. Read status/get_scene before "
                                  "changing things, keep changes gentle during a show, and use screenshot to "
                                  "see the result. Layers are numbered from 1 at the bottom."}
    elif method == "tools/list":
        result = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, d, s, _ in TOOLS]}
    elif method == "tools/call":
        params = req.get("params") or {}
        out, err = call(params.get("name"), params.get("arguments") or {})
        result = {"content": [{"type": "text", "text": json.dumps(out, indent=1, default=str)}], "isError": bool(err)}
    elif method == "ping":
        result = {}
    elif rid is None:               # a notification (initialized, cancelled, …): no reply
        return None
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            try:
                reply = handle(req)
            except Exception as e:   # never die mid-session
                reply = {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32603, "message": str(e)}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
