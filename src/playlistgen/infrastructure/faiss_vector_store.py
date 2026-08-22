from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from playlistgen.domain.models import AudioEmbedding, Vector
from playlistgen.domain.ports import VectorStore
from playlistgen.infrastructure.vectors import as_float32_matrix, l2_normalize

log = logging.getLogger("playlistgen.faiss")


class FaissVectorStore(VectorStore):
    def __init__(self, index_path: Path, ids_path: Path) -> None:
        self._index_path = index_path
        self._ids_path = ids_path
        self._index = None
        self._ids: list[str] = []
        self._load()

    def rebuild(self, embeddings: Sequence[AudioEmbedding]) -> None:
        import faiss

        self._ids = [item.track_id for item in embeddings]
        if not embeddings:
            self._index = None
            self._persist()
            return
        matrix = as_float32_matrix([item.vector for item in embeddings])
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._index = index
        self._persist()

    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        if self._index is None or not self._ids:
            return []
        matrix = l2_normalize(query).reshape(1, -1)
        take = min(max(k, 1), len(self._ids))
        scores, indices = self._index.search(matrix, take)
        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if int(idx) < 0:
                continue
            results.append((self._ids[int(idx)], float(score)))
        return results

    def size(self) -> int:
        return len(self._ids)

    def _persist(self) -> None:
        import faiss

        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._ids_path.write_text(
            json.dumps(self._ids, ensure_ascii=False), encoding="utf-8"
        )
        if self._index is None:
            if self._index_path.exists():
                self._index_path.unlink()
            return
        faiss.write_index(self._index, str(self._index_path))

    def _load(self) -> None:
        if not self._index_path.is_file() or not self._ids_path.is_file():
            return
        try:
            import faiss

            self._index = faiss.read_index(str(self._index_path))
            self._ids = json.loads(self._ids_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось загрузить FAISS-индекс: %s", exc)
            self._index = None
            self._ids = []
