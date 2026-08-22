from __future__ import annotations

from pathlib import Path

from playlistgen.infrastructure.settings import resolve_config_path


def test_resolve_walks_up_to_workspace_config(
    tmp_path: Path, monkeypatch: object
) -> None:
    workspace = tmp_path / "music_sorter"
    nested = workspace / "playlistgen"
    nested.mkdir(parents=True)
    config = workspace / "config"
    config.mkdir()
    (config / "config.toml").write_text("default_count = 30\n", encoding="utf-8")
    monkeypatch.chdir(nested)  # type: ignore[attr-defined]
    found = resolve_config_path(None)
    assert found == (config / "config.toml").resolve()
