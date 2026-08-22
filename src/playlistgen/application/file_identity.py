from __future__ import annotations

import hashlib
import uuid
from pathlib import Path


def fingerprint(path: Path) -> tuple[int, float, str]:
    """Хеш пути + mtime + size для инкрементальной индексации."""
    resolved = path.resolve()
    stat = resolved.stat()
    size = int(stat.st_size)
    mtime = float(stat.st_mtime)
    payload = f"{resolved.as_posix()}|{mtime}|{size}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return size, mtime, digest


def track_id_for(path: Path) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, path.resolve().as_posix()))
