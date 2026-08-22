from __future__ import annotations

from datetime import datetime

from playlistgen.domain.models import Preset


def sanitize_playlist_name(name: str) -> str:
    cleaned = "".join(
        ch if ch >= " " and ch != "\x7f" else " " for ch in name
    )
    cleaned = " ".join(cleaned.split())
    return cleaned[:120] or "Новый плейлист"


def auto_playlist_name(prompt: str, preset: Preset | None = None) -> str:
    if preset is not None:
        base = preset.name.split("/")[0].strip()
    else:
        base = " ".join(prompt.split())
        if len(base) > 48:
            base = base[:48].rstrip() + "…"
    stamp = datetime.now().strftime("%d.%m %H:%M")
    return sanitize_playlist_name(f"{base} · {stamp}")
