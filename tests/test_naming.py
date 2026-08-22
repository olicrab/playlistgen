from __future__ import annotations

from playlistgen.application.naming import auto_playlist_name, sanitize_playlist_name
from playlistgen.domain.models import Preset


def test_sanitize_strips_controls_and_truncates() -> None:
    assert sanitize_playlist_name("  Рок\nвечер  ") == "Рок вечер"
    long = "я" * 200
    assert len(sanitize_playlist_name(long)) == 120


def test_auto_name_uses_preset() -> None:
    preset = Preset(
        id="sad",
        name="Грустно / Меланхолия",
        description="",
        prompt="грусть",
    )
    name = auto_playlist_name("ignored", preset)
    assert name.startswith("Грустно · ")
