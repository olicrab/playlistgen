from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from playlistgen.domain.models import Vector


def l2_normalize(vector: NDArray[np.floating]) -> Vector:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / np.float32(norm)


def as_float32_matrix(vectors: list[Vector]) -> NDArray[np.float32]:
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    stacked = np.stack([l2_normalize(item) for item in vectors]).astype(np.float32)
    return np.ascontiguousarray(stacked)
