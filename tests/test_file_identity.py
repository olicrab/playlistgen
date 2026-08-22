from __future__ import annotations

from pathlib import Path

from playlistgen.application.file_identity import fingerprint, track_id_for


def test_fingerprint_stable_for_unchanged_file(tmp_path: Path) -> None:
    path = tmp_path / "a.mp3"
    path.write_bytes(b"abc")
    first = fingerprint(path)
    second = fingerprint(path)
    assert first == second
    assert first[0] == 3


def test_fingerprint_changes_on_size(tmp_path: Path) -> None:
    path = tmp_path / "a.mp3"
    path.write_bytes(b"abc")
    before = fingerprint(path)
    path.write_bytes(b"abcd")
    after = fingerprint(path)
    assert before[2] != after[2]


def test_track_id_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "song.flac"
    path.write_bytes(b"x")
    assert track_id_for(path) == track_id_for(path.resolve())
