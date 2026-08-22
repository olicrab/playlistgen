"""Доменные сущности. Без зависимостей от инфраструктуры."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class TrackTags:
    title: str | None
    artist: str | None
    album: str | None
    duration_sec: float | None


@dataclass(frozen=True, slots=True)
class Track:
    id: str
    path: Path
    title: str | None
    artist: str | None
    album: str | None
    duration_sec: float | None
    size_bytes: int
    mtime: float
    file_hash: str

    @property
    def display_title(self) -> str:
        return self.title or self.path.stem

    @property
    def display_artist(self) -> str:
        return self.artist or "Неизвестный исполнитель"

    @property
    def display_name(self) -> str:
        return f"{self.display_artist} — {self.display_title}"


@dataclass(frozen=True, slots=True)
class AudioEmbedding:
    track_id: str
    vector: Vector
    model_name: str
    dim: int
    cache_version: str

    def __post_init__(self) -> None:
        if self.vector.ndim != 1:
            raise ValueError("Вектор эмбеддинга должен быть одномерным")
        if int(self.vector.shape[0]) != self.dim:
            raise ValueError("Размерность эмбеддинга не совпадает с dim")


@dataclass(frozen=True, slots=True)
class AudioFeatures:
    track_id: str
    bpm: float | None
    energy: float | None
    musical_key: str | None
    feature_version: str


@dataclass(frozen=True, slots=True)
class ScoredTrack:
    track: Track
    score: float
    features: AudioFeatures | None = None


@dataclass(frozen=True, slots=True)
class TrackFilter:
    bpm_min: float | None = None
    bpm_max: float | None = None
    energy_min: float | None = None
    energy_max: float | None = None
    hard: bool = False


@dataclass(frozen=True, slots=True)
class Preset:
    id: str
    name: str
    description: str
    prompt: str
    aliases: tuple[str, ...] = ()
    bpm_min: float | None = None
    bpm_max: float | None = None
    energy_min: float | None = None
    energy_max: float | None = None


@dataclass(frozen=True, slots=True)
class PlaylistDraft:
    name: str
    prompt: str
    tracks: tuple[ScoredTrack, ...]
    preset_id: str | None = None
    search_captions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExportResult:
    playlist_name: str
    added: int
    skipped: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IndexResult:
    scanned: int
    processed: int
    skipped: int
    failed: int
    removed: int
    cache_version: str


@dataclass(frozen=True, slots=True)
class LibraryStatus:
    library_path: Path | None
    scanned_hint: int
    indexed: int
    cache_version: str | None
    data_dir: Path
    model_name: str
