from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Sequence

from playlistgen.domain.exceptions import ExportError
from playlistgen.domain.models import ExportResult, Track
from playlistgen.domain.ports import PlaylistExporter

log = logging.getLogger("playlistgen.export")

SCRIPT_PACKAGE = "playlistgen.infrastructure.scripts"
SCRIPT_NAME = "create_playlist.applescript"
MUSIC_AUTOMATION_HINT = (
    "Нет доступа к Music.app. Разрешите управление в "
    "Системных настройках → Конфиденциальность и безопасность → Автоматизация "
    "для терминала / Python."
)


class AppleScriptPlaylistExporter(PlaylistExporter):
    def __init__(self, timeout_sec: int = 600) -> None:
        self._timeout = timeout_sec

    def export(self, name: str, tracks: Sequence[Track]) -> ExportResult:
        if sys.platform != "darwin":
            raise ExportError("Экспорт в Apple Music доступен только на macOS.")
        if not tracks:
            raise ExportError("Нечего добавлять в плейлист: список треков пуст.")

        payload = _build_payload(name, tracks)
        log.info("Экспорт %s треков в плейлист «%s»", len(tracks), name)
        traversable = resources.files(SCRIPT_PACKAGE).joinpath(SCRIPT_NAME)
        if not traversable.is_file():
            raise ExportError("Не найден AppleScript для создания плейлиста.")

        with resources.as_file(traversable) as script:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".txt",
                delete=False,
            ) as handle:
                handle.write(payload)
                list_path = Path(handle.name)
            try:
                completed = subprocess.run(
                    ["osascript", str(script), str(list_path)],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise ExportError("Команда osascript не найдена.") from exc
            except subprocess.TimeoutExpired as exc:
                raise ExportError(
                    "Music.app не ответила вовремя при создании плейлиста."
                ) from exc
            finally:
                list_path.unlink(missing_ok=True)

        stdout = (completed.stdout or "").strip()
        stderr = (completed.stderr or "").strip()
        if completed.returncode != 0:
            log.error("osascript failed: %s", stderr or stdout)
            raise ExportError(_humanize_applescript_error(stderr or stdout))

        return _parse_output(stdout, expected_name=name)


def _build_payload(name: str, tracks: Sequence[Track]) -> str:
    lines = [name]
    for track in tracks:
        lines.append(str(track.path.resolve()))
    return "\n".join(lines) + "\n"


def _parse_output(stdout: str, expected_name: str) -> ExportResult:
    skipped: list[str] = []
    warnings: list[str] = []
    playlist_name = expected_name
    added = 0
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if parts[0] == "OK" and len(parts) >= 3:
            playlist_name = parts[1] or expected_name
            try:
                added = int(parts[2])
            except ValueError:
                added = 0
        elif parts[0] == "FAIL" and len(parts) >= 2:
            path = parts[1]
            reason = parts[2] if len(parts) > 2 else ""
            skipped.append(path)
            if reason:
                warnings.append(f"{path}: {reason}")
        else:
            warnings.append(line)
    return ExportResult(
        playlist_name=playlist_name,
        added=added,
        skipped=tuple(skipped),
        warnings=tuple(warnings),
    )


def _humanize_applescript_error(raw: str) -> str:
    lowered = raw.lower()
    if "not authorized" in lowered or "не разреш" in lowered or "-1743" in raw:
        return MUSIC_AUTOMATION_HINT
    if "application isn't running" in lowered or "(-600)" in raw:
        return "Music.app не запущена и не удалось её открыть."
    if raw.strip():
        return f"Ошибка AppleScript: {raw.strip()}"
    return "Неизвестная ошибка при обращении к Music.app."
