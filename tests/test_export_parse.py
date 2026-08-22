from __future__ import annotations

from playlistgen.infrastructure.applescript_exporter import (
    MUSIC_AUTOMATION_HINT,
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
