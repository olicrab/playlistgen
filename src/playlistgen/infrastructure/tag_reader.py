from __future__ import annotations

from pathlib import Path

from playlistgen.domain.models import TrackTags
from playlistgen.domain.ports import TagReader


class MutagenTagReader(TagReader):
    def read(self, path: Path) -> TrackTags:
        try:
            from mutagen import File
        except ImportError:  # pragma: no cover
            return TrackTags(None, None, None, None)

        audio = File(path, easy=True)
        if audio is None:
            return TrackTags(None, None, None, None)

        def first(key: str) -> str | None:
            values = audio.get(key) if audio else None
            if not values:
                return None
            text = str(values[0]).strip()
            return text or None

        duration = None
        info = getattr(audio, "info", None)
        length = getattr(info, "length", None) if info is not None else None
        if length is not None:
            try:
                duration = float(length)
            except (TypeError, ValueError):
                duration = None

        return TrackTags(
            title=first("title"),
            artist=first("artist"),
            album=first("album"),
            duration_sec=duration,
        )
