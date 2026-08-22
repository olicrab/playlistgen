from __future__ import annotations

from collections.abc import Sequence

from playlistgen.domain.exceptions import PresetNotFoundError
from playlistgen.domain.models import Preset
from playlistgen.domain.ports import PresetCatalog


class InMemoryPresetCatalog(PresetCatalog):
    def __init__(self, presets: Sequence[Preset]) -> None:
        if not presets:
            raise ValueError("Список пресетов пуст")
        self._presets = tuple(presets)

    def all(self) -> tuple[Preset, ...]:
        return self._presets

    def find(self, query: str) -> Preset:
        needle = query.strip().lower()
        if not needle:
            raise PresetNotFoundError(query)
        for preset in self._presets:
            names = {preset.id.lower(), preset.name.lower()}
            names.update(alias.lower() for alias in preset.aliases)
            names.add(preset.name.split("/")[0].strip().lower())
            names.add(preset.name.split("/")[-1].strip().lower())
            if needle in names:
                return preset
        raise PresetNotFoundError(query)
