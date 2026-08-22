from __future__ import annotations

import pytest

from playlistgen.domain.exceptions import PresetNotFoundError
from playlistgen.interface.preset_loader import load_preset_catalog


def test_required_presets_are_present() -> None:
    catalog = load_preset_catalog()
    names = {item.name for item in catalog.all()}
    assert "Рок" in names
    assert "Грустно / Меланхолия" in names
    assert "Весело / Позитив" in names
    assert "Рэп / Хип-хоп" in names
    assert "Чилл / Эмбиент" in names
    assert "Энергично / Тренировка" in names
    assert "Фокус / Концентрация" in names
    assert "Вечеринка" in names


def test_find_by_russian_alias() -> None:
    catalog = load_preset_catalog()
    assert catalog.find("рок").id == "rock"
    assert catalog.find("Меланхолия").id == "sad"
    assert catalog.find("тренировка").id == "energy"


def test_unknown_preset() -> None:
    catalog = load_preset_catalog()
    with pytest.raises(PresetNotFoundError):
        catalog.find("транс-гопак")
