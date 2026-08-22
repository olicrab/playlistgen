from __future__ import annotations

from pathlib import Path

from playlistgen.infrastructure.file_scanner import FilesystemScanner


def test_scanner_keeps_audio_and_skips_junk(tmp_path: Path) -> None:
    (tmp_path / "keep.mp3").write_bytes(b"a")
    (tmp_path / "keep.flac").write_bytes(b"a")
    (tmp_path / "skip.txt").write_bytes(b"a")
    (tmp_path / "._hidden.mp3").write_bytes(b"a")
    nested = tmp_path / "album"
    nested.mkdir()
    (nested / "song.m4a").write_bytes(b"a")
    ignored = tmp_path / ".Trash"
    ignored.mkdir()
    (ignored / "gone.mp3").write_bytes(b"a")

    found = FilesystemScanner().scan(tmp_path)
    names = {path.name for path in found}
    assert names == {"keep.mp3", "keep.flac", "song.m4a"}
