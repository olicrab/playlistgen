from __future__ import annotations

from pathlib import Path

from playlistgen.application.cache import cache_version
from playlistgen.domain.models import LibraryStatus
from playlistgen.domain.ports import (
    AudioEmbedder,
    FeatureExtractor,
    MetadataStore,
    MusicFileScanner,
)


class GetLibraryStatus:
    def __init__(
        self,
        metadata: MetadataStore,
        scanner: MusicFileScanner,
        embedder: AudioEmbedder,
        extractor: FeatureExtractor,
        data_dir: Path,
    ) -> None:
        self._metadata = metadata
        self._scanner = scanner
        self._embedder = embedder
        self._extractor = extractor
        self._data_dir = data_dir

    def execute(self) -> LibraryStatus:
        root = self._metadata.get_library_path()
        scanned = 0
        if root is not None and root.is_dir():
            scanned = len(self._scanner.scan(root))
        version = cache_version(self._embedder, self._extractor)
        return LibraryStatus(
            library_path=root,
            scanned_hint=scanned,
            indexed=self._metadata.count_indexed(version),
            cache_version=self._metadata.get_index_cache_version(),
            data_dir=self._data_dir,
            model_name=self._embedder.model_name,
        )
