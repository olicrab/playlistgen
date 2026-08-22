from __future__ import annotations

from playlistgen.application.cache import cache_version
from playlistgen.application.naming import auto_playlist_name, sanitize_playlist_name
from playlistgen.application.prompt_expand import captions_for
from playlistgen.application.ranking import (
    apply_hard_filters,
    apply_soft_filters,
    mean_query,
    mmr_select,
)
from playlistgen.domain.exceptions import IndexEmptyError, IndexStaleError
from playlistgen.domain.models import (
    ExportResult,
    PlaylistDraft,
    Preset,
    ScoredTrack,
    TrackFilter,
)
from playlistgen.domain.ports import (
    AudioEmbedder,
    FeatureExtractor,
    MetadataStore,
    PlaylistExporter,
    VectorStore,
)

OVERFETCH = 5
MIN_OVERFETCH = 20


class GeneratePlaylist:
    def __init__(
        self,
        embedder: AudioEmbedder,
        extractor: FeatureExtractor,
        metadata: MetadataStore,
        vectors: VectorStore,
        exporter: PlaylistExporter,
    ) -> None:
        self._embedder = embedder
        self._extractor = extractor
        self._metadata = metadata
        self._vectors = vectors
        self._exporter = exporter

    def build(
        self,
        prompt: str,
        *,
        count: int,
        playlist_name: str | None = None,
        preset: Preset | None = None,
        track_filter: TrackFilter | None = None,
    ) -> PlaylistDraft:
        if count < 1:
            raise ValueError("Количество треков должно быть больше нуля")

        version = cache_version(self._embedder, self._extractor)
        self._ensure_index(version)

        source_text = preset.prompt if preset is not None else prompt
        captions = captions_for(source_text)
        query = mean_query([self._embedder.embed_text(item) for item in captions])
        fetch_k = max(count * OVERFETCH, MIN_OVERFETCH, count)
        hits = self._vectors.search(query, fetch_k)
        if not hits:
            raise IndexEmptyError()

        scored: list[ScoredTrack] = []
        embeddings = {}
        for track_id, score in hits:
            track = self._metadata.get_track(track_id)
            if track is None:
                continue
            features = self._metadata.get_features(track_id)
            scored.append(ScoredTrack(track=track, score=float(score), features=features))
            stored = self._metadata.get_embedding(track_id)
            if stored is not None:
                embeddings[track_id] = stored.vector

        filtered = apply_hard_filters(scored, track_filter)
        if not filtered:
            filtered = scored
        reranked = apply_soft_filters(filtered, preset)
        ranked = mmr_select(reranked, embeddings, count)
        if not ranked:
            raise IndexEmptyError()

        name = sanitize_playlist_name(
            playlist_name if playlist_name else auto_playlist_name(prompt, preset)
        )
        return PlaylistDraft(
            name=name,
            prompt=source_text,
            tracks=tuple(ranked),
            preset_id=preset.id if preset else None,
            search_captions=tuple(captions),
        )

    def export_draft(self, draft: PlaylistDraft) -> ExportResult:
        return self._exporter.export(
            draft.name, [item.track for item in draft.tracks]
        )

    def execute(
        self,
        prompt: str,
        *,
        count: int,
        playlist_name: str | None = None,
        export: bool = True,
        preset: Preset | None = None,
        track_filter: TrackFilter | None = None,
    ) -> tuple[PlaylistDraft, ExportResult | None]:
        draft = self.build(
            prompt,
            count=count,
            playlist_name=playlist_name,
            preset=preset,
            track_filter=track_filter,
        )
        result: ExportResult | None = None
        if export:
            result = self.export_draft(draft)
            if result.playlist_name and result.playlist_name != draft.name:
                draft = PlaylistDraft(
                    name=result.playlist_name,
                    prompt=draft.prompt,
                    tracks=draft.tracks,
                    preset_id=draft.preset_id,
                    search_captions=draft.search_captions,
                )
        return draft, result

    def _ensure_index(self, version: str) -> None:
        embeddings = self._metadata.list_embeddings(version)
        if not embeddings:
            stored = self._metadata.get_index_cache_version()
            if stored and stored != version:
                raise IndexStaleError(stored, version)
            raise IndexEmptyError()
        if self._vectors.size() != len(embeddings):
            self._vectors.rebuild(embeddings)
