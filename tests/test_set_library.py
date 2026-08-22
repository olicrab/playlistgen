from __future__ import annotations

from pathlib import Path

import pytest

from playlistgen.application.set_library import SetLibrary
from playlistgen.domain.exceptions import LibraryNotFoundError
from tests.fakes import InMemoryMetadata


def test_set_library_saves_resolved_path(tmp_path: Path) -> None:
    metadata = InMemoryMetadata()
    resolved = SetLibrary(metadata).execute(tmp_path)
    assert resolved == tmp_path.resolve()
    assert metadata.get_library_path() == tmp_path.resolve()


def test_set_library_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(LibraryNotFoundError):
        SetLibrary(InMemoryMetadata()).execute(tmp_path / "нет-такой-папки")
