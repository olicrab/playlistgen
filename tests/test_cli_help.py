from __future__ import annotations

from typer.testing import CliRunner

from playlistgen.interface.cli import app

runner = CliRunner()


def test_root_help_is_english() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "playlist" in result.output.lower()
    assert "library" in result.output
    assert "index" in result.output
    assert "generate" in result.output
    assert "gui" in result.output
    assert "библиотека" not in result.output


def test_russian_alias_still_works() -> None:
    result = runner.invoke(app, ["пресеты", "--help"])
    assert result.exit_code == 0
