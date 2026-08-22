from __future__ import annotations

from pathlib import Path

from playlistgen.domain.exceptions import LibraryNotFoundError
from playlistgen.domain.ports import MetadataStore


class SetLibrary:
    def __init__(self, metadata: MetadataStore) -> None:
        self._metadata = metadata

    def execute(self, path: Path) -> Path:
        resolved = path.expanduser().resolve()
        if not resolved.is_dir():
            raise LibraryNotFoundError(str(resolved))
        self._metadata.set_library_path(resolved)
        return resolved
