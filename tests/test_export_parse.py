from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from playlistgen.domain.models import Track
from playlistgen.infrastructure.applescript_exporter import (
    MUSIC_AUTOMATION_HINT,
    _build_payload,
    _humanize_applescript_error,
    _parse_output,
)


def test_parse_ok_and_failures() -> None:
    raw = "OK\tРок · 01.01 12:00\t2\nFAIL\t/tmp/a.mp3\tfile not found\n"
    result = _parse_output(raw, expected_name="Рок")
    assert result.playlist_name.startswith("Рок")
    assert result.added == 2
    assert len(result.skipped) == 1


def test_automation_error_message() -> None:
    message = _humanize_applescript_error("Not authorized to send Apple events")
    assert message == MUSIC_AUTOMATION_HINT


def test_payload_has_name_and_paths(tmp_path: Path) -> None:
    tracks = [
        Track(
            id="1",
            path=tmp_path / "a.mp3",
            title="A",
            artist="X",
            album=None,
            duration_sec=1.0,
            size_bytes=1,
            mtime=1.0,
            file_hash="h",
        ),
        Track(
            id="2",
            path=tmp_path / "b.mp3",
            title="B",
            artist="Y",
            album=None,
            duration_sec=1.0,
            size_bytes=1,
            mtime=1.0,
            file_hash="h",
        ),
    ]
    for track in tracks:
        track.path.write_bytes(b"x")
    payload = _build_payload("Грустный вечер", tracks)
    lines = [line for line in payload.split("\n") if line]
    assert lines[0] == "Грустный вечер"
    assert len(lines) == 3
    assert lines[1].endswith("a.mp3")
    assert lines[2].endswith("b.mp3")


@pytest.mark.skipif(sys.platform != "darwin", reason="osascript есть только на macOS")
def test_applescript_paragraphs_see_paths(tmp_path: Path) -> None:
    list_file = tmp_path / "list.txt"
    list_file.write_text("Мой плейлист\n/tmp/one.mp3\n/tmp/two.mp3\n", encoding="utf-8")
    snippet = tmp_path / "count.applescript"
    snippet.write_text(
        """
on run argv
    set rawText to do shell script "/bin/cat " & quoted form of (item 1 of argv)
    set theLines to paragraphs of rawText
    set playlistName to ""
    set n to 0
    repeat with rawLine in theLines
        set theLine to rawLine as text
        if theLine is not "" then
            if playlistName is "" then
                set playlistName to theLine
            else
                set n to n + 1
            end if
        end if
    end repeat
    return playlistName & tab & (n as text)
end run
""",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["osascript", str(snippet), str(list_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    name, count = completed.stdout.strip().split("\t")
    assert name == "Мой плейлист"
    assert count == "2"
