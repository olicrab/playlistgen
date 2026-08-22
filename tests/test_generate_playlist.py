from __future__ import annotations

from pathlib import Path

import numpy as np

from playlistgen.application.generate_playlist import GeneratePlaylist
from playlistgen.application.prompt_expand import captions_for
from playlistgen.domain.models import AudioEmbedding, AudioFeatures, Track
from playlistgen.infrastructure.vectors import l2_normalize
from tests.fakes import FakeEmbedder, FakeExporter, FakeFeatures, InMemoryMetadata, InMemoryVectors


def _track(tmp_path: Path, name: str) -> Track:
    path = tmp_path / f"{name}.mp3"
    path.write_bytes(b"x")
    return Track(
        id=name,
        path=path,
        title=name,
        artist="Test",
        album=None,
        duration_sec=10.0,
        size_bytes=1,
        mtime=1.0,
        file_hash="h",
    )


def test_generate_ranks_closest_track(tmp_path: Path) -> None:
    embedder = FakeEmbedder(dim=4)
    extractor = FakeFeatures()
    metadata = InMemoryMetadata()
    vectors = InMemoryVectors()
    exporter = FakeExporter()
    version = f"{embedder.model_name}:{extractor.version}"

    specs = {
        "rock": [1.0, 0.0, 0.0, 0.0],
        "sad": [0.0, 1.0, 0.0, 0.0],
        "chill": [0.0, 0.0, 1.0, 0.0],
    }
    embeddings = []
    for name, raw in specs.items():
        track = _track(tmp_path, name)
        vector = l2_normalize(np.asarray(raw, dtype=np.float32))
        embedding = AudioEmbedding(
            track_id=track.id,
            vector=vector,
            model_name=embedder.model_name,
            dim=4,
            cache_version=version,
        )
        metadata.upsert_track(track)
        metadata.upsert_embedding(embedding)
        metadata.upsert_features(
            AudioFeatures(track.id, 120, 0.5, "C", extractor.version)
        )
        embeddings.append(embedding)

    vectors.rebuild(embeddings)
    metadata.set_index_cache_version(version)
    for caption in captions_for("рок гитары"):
        embedder.set_text(caption, [1.0, 0.0, 0.0, 0.0])

    use_case = GeneratePlaylist(embedder, extractor, metadata, vectors, exporter)
    draft, result = use_case.execute(
        "рок гитары", count=2, playlist_name="Рок", export=True
    )

    assert draft.tracks[0].track.id == "rock"
    assert result is not None
    assert result.added == 2
    assert exporter.calls[0][0] == "Рок"
    assert exporter.calls[0][1][0].endswith("rock.mp3")
