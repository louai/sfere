"""Favorite tracks, kept across sets: ~/Music/sfere/favorites.json, and favorites.m3u beside it
to open the list elsewhere.

A favorite is the track as describe() gave it, plus when it was favorited and the set's genre
then. A set in that genre adds its favorites near the tempo to the tracks it picks from, and
prefers them a little (picker.score).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

KEEP = ("id", "title", "artist", "bpm", "key", "genre", "duration", "plays", "favorites", "license", "link")


def default_path() -> Path:
    from .session import SETLISTS
    return SETLISTS / "favorites.json"


class Favorites:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_path()
        self._lock = threading.Lock()
        self.error = ""
        try:
            self._tracks: list[dict] = list(json.loads(self.path.read_text()).get("tracks", []))
        except FileNotFoundError:
            self._tracks = []
        except (OSError, ValueError, AttributeError) as e:
            self._tracks, self.error = [], f"{self.path.name} is unreadable ({e}); new favorites start a new list"

    @property
    def tracks(self) -> list[dict]:
        """Newest first."""
        with self._lock:
            return list(reversed(self._tracks))

    def has(self, track: dict | str | None) -> bool:
        tid = track.get("id") if isinstance(track, dict) else track
        with self._lock:
            return any(t["id"] == tid for t in self._tracks)

    def add(self, track: dict, set_genre: str = "") -> bool:
        """Favorite a track (as describe() gave it); False if it already was."""
        if self.has(track):
            return False
        entry = {k: track[k] for k in KEEP if k in track}
        entry.update(favorited=time.strftime("%Y-%m-%d %H:%M"), set_genre=set_genre)
        with self._lock:
            self._tracks.append(entry)
        self._save()
        return True

    def remove(self, track: dict | str) -> bool:
        tid = track.get("id") if isinstance(track, dict) else track
        with self._lock:
            before = len(self._tracks)
            self._tracks = [t for t in self._tracks if t["id"] != tid]
            changed = len(self._tracks) != before
        if changed:
            self._save()
        return changed

    def toggle(self, track: dict, set_genre: str = "") -> bool:
        """Favorite or unfavorite; returns whether it's a favorite now."""
        if self.remove(track):
            return False
        self.add(track, set_genre)
        return True

    def for_genre(self, key: str) -> list[dict]:
        """The favorites made during sets in this genre."""
        with self._lock:
            return [dict(t) for t in self._tracks if t.get("set_genre") == key]

    def _save(self) -> None:
        with self._lock:
            tracks = list(self._tracks)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"tracks": tracks}, indent=1))
            tmp.replace(self.path)
            lines = ["#EXTM3U"]
            for t in tracks:
                lines += [f"#EXTINF:{int(t.get('duration') or 0)},{t.get('artist', '?')} - {t.get('title', '?')}",
                          t.get("link", "")]
            self.path.with_suffix(".m3u").write_text("\n".join(lines) + "\n")
            self.error = ""
        except OSError as e:
            self.error = f"couldn't save the favorites: {e}"
