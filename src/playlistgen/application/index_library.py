from __future__ import annotations

import logging
from pathlib import Path

from playlistgen.application.cache import cache_version
from playlistgen.application.file_identity import fingerprint, track_id_for
from playlistgen.domain.exceptions import LibraryNotFoundError, LibraryNotSetError
from playlistgen.domain.models import AudioEmbedding, IndexResult, Track
from playlistgen.domain.ports import (
    AudioEmbedder,
    FeatureExtractor,
    MetadataStore,
    MusicFileScanner,
    ProgressCallback,
    TagReader,
    VectorStore,
)

log = logging.getLogger("playlistgen.index")


class IndexLibrary:
    def __init__(
        self,
        scanner: MusicFileScanner,
        embedder: AudioEmbedder,
        extractor: FeatureExtractor,
        tags: TagReader,
        metadata: MetadataStore,
        vectors: VectorStore,
    ) -> None:
        self._scanner = scanner
        self._embedder = embedder
        self._extractor = extractor
        self._tags = tags
        self._metadata = metadata
        self._vectors = vectors

    def execute(
        self,
        *,
        force: bool = False,
        progress: ProgressCallback | None = None,
    ) -> IndexResult:
        root = self._metadata.get_library_path()
        if root is None:
            raise LibraryNotSetError()
        if not root.is_dir():
            raise LibraryNotFoundError(str(root))

        version = cache_version(self._embedder, self._extractor)
        files = self._scanner.scan(root)
        existing = {
            str(track.path.resolve()): track for track in self._metadata.list_tracks()
        }
        seen_paths: set[str] = set()

        processed = skipped = failed = 0
        total = len(files)
        removed = 0

        try:
            for index, path in enumerate(files, start=1):
                resolved = path.resolve()
                key = str(resolved)
                seen_paths.add(key)
                if progress is not None:
                    progress(index - 1, total, resolved.name)

                try:
                    if self._index_one(
                        resolved,
                        existing.get(key),
                        version,
                        force=force,
                    ):
                        processed += 1
                    else:
                        skipped += 1
                except Exception as exc:  # noqa: BLE001 — продолжаем индекс
                    failed += 1
                    log.warning("Не удалось обработать %s: %s", resolved, exc)

                if progress is not None:
                    progress(index, total, resolved.name)
            # Только после полного обхода: иначе прерывание удалило бы ещё не просмотренные треки.
            removed = self._prune_missing(existing, seen_paths)
        except KeyboardInterrupt:
            log.warning("Индексация прервана, уже обработанные файлы сохранены")
            raise
        finally:
            embeddings = self._metadata.list_embeddings(version)
            self._vectors.rebuild(embeddings)
            self._metadata.set_index_cache_version(version)

        if progress is not None:
            progress(total, total, "готово")

        return IndexResult(
            scanned=total,
            processed=processed,
            skipped=skipped,
            failed=failed,
            removed=removed,
            cache_version=version,
        )

    def _index_one(
        self,
        path: Path,
        existing: Track | None,
        version: str,
        *,
        force: bool,
    ) -> bool:
        size, mtime, digest = fingerprint(path)
        stored = self._metadata.get_embedding(existing.id) if existing else None
        if (
            not force
            and existing is not None
            and existing.file_hash == digest
            and stored is not None
            and stored.cache_version == version
        ):
            return False

        tags = self._tags.read(path)
        track = Track(
            id=existing.id if existing else track_id_for(path),
            path=path,
            title=tags.title,
            artist=tags.artist,
            album=tags.album,
            duration_sec=tags.duration_sec,
            size_bytes=size,
            mtime=mtime,
            file_hash=digest,
        )
        vector = self._embedder.embed_audio(path)
        embedding = AudioEmbedding(
            track_id=track.id,
            vector=vector,
            model_name=self._embedder.model_name,
            dim=self._embedder.dimension,
            cache_version=version,
        )
        features = self._extractor.extract(path, track.id)
        self._metadata.upsert_track(track)
        self._metadata.upsert_embedding(embedding)
        self._metadata.upsert_features(features)
        return True

    def _prune_missing(
        self,
        existing: dict[str, Track],
        seen_paths: set[str],
    ) -> int:
        stale_ids = [
            track.id for key, track in existing.items() if key not in seen_paths
        ]
        if stale_ids:
            self._metadata.delete_tracks(stale_ids)
        return len(stale_ids)
