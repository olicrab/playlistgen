from __future__ import annotations

from pathlib import Path

from playlistgen.domain.ports import MusicFileScanner

AUDIO_SUFFIXES = {
    ".mp3",
    ".aac",
    ".alac",
    ".flac",
    ".m4a",
    ".wav",
    ".aiff",
    ".aif",
    ".ogg",
    ".opus",
    ".wma",
}


def is_audio_file(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name
    if name.startswith(".") or name.startswith("._"):
        return False
    return path.suffix.lower() in AUDIO_SUFFIXES


class FilesystemScanner(MusicFileScanner):
    def scan(self, root: Path) -> list[Path]:
        if not root.is_dir():
            return []
        found: list[Path] = []
        for path in root.rglob("*"):
            if any(part.startswith(".") for part in path.parts[len(root.parts) :]):
                continue
            if is_audio_file(path):
                found.append(path)
        found.sort(key=lambda item: item.as_posix().lower())
        return found
