from __future__ import annotations

from playlistgen.domain.ports import AudioEmbedder, FeatureExtractor


def cache_version(embedder: AudioEmbedder, extractor: FeatureExtractor) -> str:
    """Версия кэша: смена модели, размерности или фич-экстрактора инвалидирует индекс."""
    return f"{embedder.cache_key}:{extractor.version}"
