from __future__ import annotations

import tomllib
from importlib import resources

from playlistgen.application.preset_service import InMemoryPresetCatalog
from playlistgen.domain.exceptions import ConfigError
from playlistgen.domain.models import Preset

PRESET_RESOURCE = "presets.toml"


def load_preset_catalog() -> InMemoryPresetCatalog:
    traversable = resources.files("playlistgen.interface").joinpath(PRESET_RESOURCE)
    if not traversable.is_file():
        raise ConfigError("Не найден файл пресетов presets.toml")
    payload = tomllib.loads(traversable.read_text(encoding="utf-8"))
    rows = payload.get("preset") or []
    presets: list[Preset] = []
    for row in rows:
        presets.append(
            Preset(
                id=str(row["id"]),
                name=str(row["name"]),
                description=str(row["description"]),
                prompt=str(row["prompt"]),
                aliases=tuple(str(item) for item in row.get("aliases", [])),
                bpm_min=_opt_float(row.get("bpm_min")),
                bpm_max=_opt_float(row.get("bpm_max")),
                energy_min=_opt_float(row.get("energy_min")),
                energy_max=_opt_float(row.get("energy_max")),
            )
        )
    return InMemoryPresetCatalog(presets)


def _opt_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)
