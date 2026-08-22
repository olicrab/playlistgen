from __future__ import annotations

from pathlib import Path

import numpy as np

from playlistgen.domain.models import AudioEmbedding, Track
from playlistgen.infrastructure.sqlite_metadata import SqliteMetadataStore
from playlistgen.infrastructure.vectors import l2_normalize


def test_sqlite_roundtrip(tmp_path: Path) -> None:
    store = SqliteMetadataStore(tmp_path / "db.sqlite")
    store.set_library_path(tmp_path)
    assert store.get_library_path() == tmp_path.resolve()

    track = Track(
        id="t1",
        path=tmp_path / "a.mp3",
        title="Песня",
        artist="Артист",
        album="Альбом",
        duration_sec=12.5,
        size_bytes=10,
        mtime=1.0,
        file_hash="abc",
    )
    store.upsert_track(track)
    embedding = AudioEmbedding(
        track_id="t1",
        vector=l2_normalize(np.array([0.2, 0.4, 0.4], dtype=np.float32)),
        model_name="fake",
        dim=3,
        cache_version="fake:v1",
    )
    store.upsert_embedding(embedding)
    loaded = store.get_embedding("t1")
    assert loaded is not None
    assert loaded.dim == 3
    assert store.count_indexed("fake:v1") == 1
    store.delete_tracks(["t1"])
    assert store.get_track("t1") is None
    assert store.get_embedding("t1") is None
