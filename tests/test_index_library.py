from __future__ import annotations

from pathlib import Path

from playlistgen.application.cache import cache_version
from playlistgen.application.index_library import IndexLibrary
from tests.fakes import (
    FakeEmbedder,
    FakeFeatures,
    FakeScanner,
    FakeTags,
    InMemoryMetadata,
    InMemoryVectors,
)


def _touch(path: Path) -> Path:
    path.write_bytes(b"audio")
    return path


def test_incremental_index_skips_unchanged(tmp_path: Path) -> None:
    a = _touch(tmp_path / "a.mp3")
    b = _touch(tmp_path / "b.mp3")
    metadata = InMemoryMetadata()
    metadata.set_library_path(tmp_path)
    embedder = FakeEmbedder()
    extractor = FakeFeatures()
    vectors = InMemoryVectors()
    use_case = IndexLibrary(
        scanner=FakeScanner([a, b]),
        embedder=embedder,
        extractor=extractor,
        tags=FakeTags(),
        metadata=metadata,
        vectors=vectors,
    )

    first = use_case.execute()
    assert first.processed == 2
    assert first.skipped == 0
    assert vectors.size() == 2
    calls = len(embedder.audio_calls)

    second = use_case.execute()
    assert second.processed == 0
    assert second.skipped == 2
    assert len(embedder.audio_calls) == calls
    assert metadata.get_index_cache_version() == cache_version(embedder, extractor)


def test_force_reindexes(tmp_path: Path) -> None:
    a = _touch(tmp_path / "a.mp3")
    metadata = InMemoryMetadata()
    metadata.set_library_path(tmp_path)
    embedder = FakeEmbedder()
    use_case = IndexLibrary(
        scanner=FakeScanner([a]),
        embedder=embedder,
        extractor=FakeFeatures(),
        tags=FakeTags(),
        metadata=metadata,
        vectors=InMemoryVectors(),
    )
    use_case.execute()
    use_case.execute(force=True)
    assert len(embedder.audio_calls) == 2


def test_missing_files_are_pruned(tmp_path: Path) -> None:
    a = _touch(tmp_path / "a.mp3")
    b = _touch(tmp_path / "b.mp3")
    metadata = InMemoryMetadata()
    metadata.set_library_path(tmp_path)
    scanner = FakeScanner([a, b])
    use_case = IndexLibrary(
        scanner=scanner,
        embedder=FakeEmbedder(),
        extractor=FakeFeatures(),
        tags=FakeTags(),
        metadata=metadata,
        vectors=InMemoryVectors(),
    )
    use_case.execute()
    assert len(metadata.list_tracks()) == 2
    scanner.files = [a]
    result = use_case.execute()
    assert result.removed == 1
    assert len(metadata.list_tracks()) == 1
