"""Порты (интерфейсы) для внедрения зависимостей."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Sequence

from playlistgen.domain.models import (
    AudioEmbedding,
    AudioFeatures,
    ExportResult,
    Preset,
    Track,
    TrackTags,
    Vector,
)

ProgressCallback = Callable[[int, int, str], None]


class AudioEmbedder(ABC):
    """Аудио-текстовые эмбеддинги (CLAP и аналоги)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError

    @property
    def cache_key(self) -> str:
        # Имя модели достаточно: размерность проверяется при записи эмбеддинга.
        return self.model_name

    @abstractmethod
    def embed_audio(self, path: Path) -> Vector:
        raise NotImplementedError

    @abstractmethod
    def embed_text(self, text: str) -> Vector:
        raise NotImplementedError


class FeatureExtractor(ABC):
    """Дополнительные MIR-признаки (BPM, энергия, тональность)."""

    @property
    @abstractmethod
    def version(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def extract(self, path: Path, track_id: str) -> AudioFeatures:
        raise NotImplementedError


class TagReader(ABC):
    @abstractmethod
    def read(self, path: Path) -> TrackTags:
        raise NotImplementedError


class MusicFileScanner(ABC):
    @abstractmethod
    def scan(self, root: Path) -> list[Path]:
        raise NotImplementedError


class MetadataStore(ABC):
    @abstractmethod
    def get_library_path(self) -> Path | None:
        raise NotImplementedError

    @abstractmethod
    def set_library_path(self, path: Path) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_track(self, track_id: str) -> Track | None:
        raise NotImplementedError

    @abstractmethod
    def get_track_by_path(self, path: str) -> Track | None:
        raise NotImplementedError

    @abstractmethod
    def list_tracks(self) -> list[Track]:
        raise NotImplementedError

    @abstractmethod
    def upsert_track(self, track: Track) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_tracks(self, track_ids: Sequence[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_embedding(self, track_id: str) -> AudioEmbedding | None:
        raise NotImplementedError

    @abstractmethod
    def list_embeddings(self, cache_version: str) -> list[AudioEmbedding]:
        raise NotImplementedError

    @abstractmethod
    def upsert_embedding(self, embedding: AudioEmbedding) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_features(self, track_id: str) -> AudioFeatures | None:
        raise NotImplementedError

    @abstractmethod
    def upsert_features(self, features: AudioFeatures) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_index_cache_version(self) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def set_index_cache_version(self, version: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def count_indexed(self, cache_version: str) -> int:
        raise NotImplementedError


class VectorStore(ABC):
    @abstractmethod
    def rebuild(self, embeddings: Sequence[AudioEmbedding]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        """Возвращает пары (track_id, score) по убыванию сходства."""
        raise NotImplementedError

    @abstractmethod
    def size(self) -> int:
        raise NotImplementedError


class PlaylistExporter(ABC):
    @abstractmethod
    def export(self, name: str, tracks: Sequence[Track]) -> ExportResult:
        raise NotImplementedError


class PresetCatalog(ABC):
    @abstractmethod
    def all(self) -> tuple[Preset, ...]:
        raise NotImplementedError

    @abstractmethod
    def find(self, query: str) -> Preset:
        raise NotImplementedError
