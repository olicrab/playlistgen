from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from playlistgen.domain.models import (
    AudioEmbedding,
    AudioFeatures,
    ExportResult,
    Track,
    TrackTags,
    Vector,
)
from playlistgen.domain.ports import (
    AudioEmbedder,
    FeatureExtractor,
    MetadataStore,
    MusicFileScanner,
    PlaylistExporter,
    TagReader,
    VectorStore,
)
from playlistgen.infrastructure.vectors import as_float32_matrix, l2_normalize


class FakeEmbedder(AudioEmbedder):
    def __init__(self, dim: int = 8, model_name: str = "fake-clap") -> None:
        self._dim = dim
        self._model_name = model_name
        self.audio_calls: list[Path] = []
        self.text_calls: list[str] = []
        self.audio_vectors: dict[str, Vector] = {}
        self.text_vectors: dict[str, Vector] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dim

    def set_audio(self, path: Path, vector: Sequence[float]) -> None:
        self.audio_vectors[str(path.resolve())] = l2_normalize(np.asarray(vector))

    def set_text(self, text: str, vector: Sequence[float]) -> None:
        self.text_vectors[text] = l2_normalize(np.asarray(vector))

    def embed_audio(self, path: Path) -> Vector:
        self.audio_calls.append(path)
        key = str(path.resolve())
        if key in self.audio_vectors:
            return self.audio_vectors[key]
        return _from_seed(key, self._dim)

    def embed_text(self, text: str) -> Vector:
        self.text_calls.append(text)
        if text in self.text_vectors:
            return self.text_vectors[text]
        return _from_seed(text, self._dim)


class FakeFeatures(FeatureExtractor):
    def __init__(self, version: str = "fake-features-v1") -> None:
        self._version = version

    @property
    def version(self) -> str:
        return self._version

    def extract(self, path: Path, track_id: str) -> AudioFeatures:
        return AudioFeatures(track_id, bpm=120.0, energy=0.4, musical_key="C", feature_version=self.version)


class FakeTags(TagReader):
    def read(self, path: Path) -> TrackTags:
        return TrackTags(title=path.stem, artist="Исполнитель", album="Альбом", duration_sec=180.0)


class FakeScanner(MusicFileScanner):
    def __init__(self, files: list[Path] | None = None) -> None:
        self.files = files or []

    def scan(self, root: Path) -> list[Path]:
        return list(self.files)


class InMemoryMetadata(MetadataStore):
    def __init__(self) -> None:
        self.library: Path | None = None
        self.tracks: dict[str, Track] = {}
        self.by_path: dict[str, str] = {}
        self.embeddings: dict[str, AudioEmbedding] = {}
        self.features: dict[str, AudioFeatures] = {}
        self.version: str | None = None

    def get_library_path(self) -> Path | None:
        return self.library

    def set_library_path(self, path: Path) -> None:
        self.library = path.resolve()

    def get_track(self, track_id: str) -> Track | None:
        return self.tracks.get(track_id)

    def get_track_by_path(self, path: str) -> Track | None:
        track_id = self.by_path.get(path)
        return self.tracks.get(track_id) if track_id else None

    def list_tracks(self) -> list[Track]:
        return list(self.tracks.values())

    def upsert_track(self, track: Track) -> None:
        self.tracks[track.id] = track
        self.by_path[str(track.path)] = track.id

    def delete_tracks(self, track_ids: Sequence[str]) -> None:
        for track_id in track_ids:
            track = self.tracks.pop(track_id, None)
            if track is not None:
                self.by_path.pop(str(track.path), None)
            self.embeddings.pop(track_id, None)
            self.features.pop(track_id, None)

    def get_embedding(self, track_id: str) -> AudioEmbedding | None:
        return self.embeddings.get(track_id)

    def list_embeddings(self, cache_version: str) -> list[AudioEmbedding]:
        return [item for item in self.embeddings.values() if item.cache_version == cache_version]

    def upsert_embedding(self, embedding: AudioEmbedding) -> None:
        self.embeddings[embedding.track_id] = embedding

    def get_features(self, track_id: str) -> AudioFeatures | None:
        return self.features.get(track_id)

    def upsert_features(self, features: AudioFeatures) -> None:
        self.features[features.track_id] = features

    def get_index_cache_version(self) -> str | None:
        return self.version

    def set_index_cache_version(self, version: str) -> None:
        self.version = version

    def count_indexed(self, cache_version: str) -> int:
        return len(self.list_embeddings(cache_version))


class InMemoryVectors(VectorStore):
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def rebuild(self, embeddings: Sequence[AudioEmbedding]) -> None:
        self._ids = [item.track_id for item in embeddings]
        self._matrix = as_float32_matrix([item.vector for item in embeddings])

    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        scores = self._matrix @ l2_normalize(query)
        take = min(max(k, 1), len(self._ids))
        order = np.argsort(-scores)[:take]
        return [(self._ids[int(i)], float(scores[int(i)])) for i in order]

    def size(self) -> int:
        return len(self._ids)


class FakeExporter(PlaylistExporter):
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def export(self, name: str, tracks: Sequence[Track]) -> ExportResult:
        self.calls.append((name, [str(track.path) for track in tracks]))
        return ExportResult(playlist_name=name, added=len(tracks))


def _from_seed(seed: str, dim: int) -> Vector:
    rng = np.random.default_rng(abs(hash(seed)) % (2**32))
    return l2_normalize(rng.random(dim, dtype=np.float32))
