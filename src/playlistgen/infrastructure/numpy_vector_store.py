from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from playlistgen.domain.models import AudioEmbedding, Vector
from playlistgen.domain.ports import VectorStore
from playlistgen.infrastructure.vectors import as_float32_matrix, l2_normalize

log = logging.getLogger("playlistgen.numpy_index")


class NumpyVectorStore(VectorStore):
    """Запасной поиск на numpy, если FAISS недоступен. Для ~1600 треков достаточно."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._load()

    def rebuild(self, embeddings: Sequence[AudioEmbedding]) -> None:
        self._ids = [item.track_id for item in embeddings]
        self._matrix = as_float32_matrix([item.vector for item in embeddings])
        self._persist()

    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        q = l2_normalize(query)
        scores = self._matrix @ q
        take = min(max(k, 1), len(self._ids))
        order = np.argsort(-scores)[:take]
        return [(self._ids[int(i)], float(scores[int(i)])) for i in order]

    def size(self) -> int:
        return len(self._ids)

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self._path,
            ids=np.array(self._ids, dtype=object),
            matrix=self._matrix,
        )

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            payload = np.load(self._path, allow_pickle=True)
            self._ids = [str(item) for item in payload["ids"].tolist()]
            self._matrix = np.asarray(payload["matrix"], dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось загрузить numpy-индекс: %s", exc)
            self._ids = []
            self._matrix = np.zeros((0, 0), dtype=np.float32)
