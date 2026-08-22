from __future__ import annotations

from typer.testing import CliRunner

from playlistgen.interface.cli import app

runner = CliRunner()


def test_root_help_is_russian() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "плейлист" in result.output.lower() or "Плейлист" in result.output
    assert "библиотека" in result.output
    assert "индекс" in result.output
    assert "создать" in result.output


def test_english_alias_is_hidden_but_callable() -> None:
    result = runner.invoke(app, ["presets", "--help"])
    assert result.exit_code == 0
