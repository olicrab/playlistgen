from __future__ import annotations

import logging
from pathlib import Path

from playlistgen.application.generate_playlist import GeneratePlaylist
from playlistgen.application.index_library import IndexLibrary
from playlistgen.application.library_status import GetLibraryStatus
from playlistgen.application.preset_service import InMemoryPresetCatalog
from playlistgen.application.set_library import SetLibrary
from playlistgen.domain.ports import (
    AudioEmbedder,
    FeatureExtractor,
    MetadataStore,
    PlaylistExporter,
    VectorStore,
)
from playlistgen.infrastructure.applescript_exporter import AppleScriptPlaylistExporter
from playlistgen.infrastructure.clap_embedder import ClapAudioEmbedder
from playlistgen.infrastructure.file_scanner import FilesystemScanner
from playlistgen.infrastructure.librosa_features import LibrosaFeatureExtractor
from playlistgen.infrastructure.numpy_vector_store import NumpyVectorStore
from playlistgen.infrastructure.settings import Settings, load_settings
from playlistgen.infrastructure.sqlite_metadata import SqliteMetadataStore
from playlistgen.infrastructure.tag_reader import MutagenTagReader
from playlistgen.interface.preset_loader import load_preset_catalog

log = logging.getLogger("playlistgen")


class AppContext:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.scanner = FilesystemScanner()
        self.tags = MutagenTagReader()
        self.presets: InMemoryPresetCatalog = load_preset_catalog()
        self._metadata: MetadataStore | None = None
        self._embedder: AudioEmbedder | None = None
        self._extractor: FeatureExtractor | None = None
        self._vectors: VectorStore | None = None
        self._exporter: PlaylistExporter | None = None

    @property
    def metadata(self) -> MetadataStore:
        if self._metadata is None:
            self.settings.ensure_dirs()
            self._metadata = SqliteMetadataStore(self.settings.db_path)
            if (
                self.settings.library_path is not None
                and self._metadata.get_library_path() is None
            ):
                self._metadata.set_library_path(self.settings.library_path)
        return self._metadata

    @property
    def embedder(self) -> AudioEmbedder:
        if self._embedder is None:
            self._embedder = ClapAudioEmbedder(
                self.settings.clap_model,
                device=self.settings.device,
                sample_rate=self.settings.sample_rate,
                audio_seconds=self.settings.audio_seconds,
                hf_home=self.settings.hf_home,
            )
        return self._embedder

    @property
    def extractor(self) -> FeatureExtractor:
        if self._extractor is None:
            self._extractor = LibrosaFeatureExtractor()
        return self._extractor

    @property
    def vectors(self) -> VectorStore:
        if self._vectors is None:
            self._vectors = _build_vector_store(self.settings)
        return self._vectors

    @property
    def exporter(self) -> PlaylistExporter:
        if self._exporter is None:
            self._exporter = AppleScriptPlaylistExporter()
        return self._exporter

    def set_library(self) -> SetLibrary:
        return SetLibrary(self.metadata)

    def index_library(self) -> IndexLibrary:
        return IndexLibrary(
            scanner=self.scanner,
            embedder=self.embedder,
            extractor=self.extractor,
            tags=self.tags,
            metadata=self.metadata,
            vectors=self.vectors,
        )

    def generate_playlist(self) -> GeneratePlaylist:
        return GeneratePlaylist(
            embedder=self.embedder,
            extractor=self.extractor,
            metadata=self.metadata,
            vectors=self.vectors,
            exporter=self.exporter,
        )

    def status(self) -> GetLibraryStatus:
        return GetLibraryStatus(
            metadata=self.metadata,
            scanner=self.scanner,
            embedder=self.embedder,
            extractor=self.extractor,
            data_dir=self.settings.data_dir,
        )


def build_context(config: Path | None = None) -> AppContext:
    return AppContext(load_settings(config))


def _build_vector_store(settings: Settings) -> VectorStore:
    try:
        import faiss  # noqa: F401

        from playlistgen.infrastructure.faiss_vector_store import FaissVectorStore

        log.info("Векторный поиск: FAISS IndexFlatIP")
        return FaissVectorStore(settings.faiss_path, settings.vector_ids_path)
    except ImportError:
        log.warning("FAISS недоступен, используется numpy-поиск")
        return NumpyVectorStore(settings.numpy_index_path)
