from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence

import numpy as np

from playlistgen.domain.models import AudioEmbedding, AudioFeatures, Track
from playlistgen.domain.ports import MetadataStore


SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracks (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    title TEXT,
    artist TEXT,
    album TEXT,
    duration_sec REAL,
    size_bytes INTEGER NOT NULL,
    mtime REAL NOT NULL,
    file_hash TEXT NOT NULL,
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS embeddings (
    track_id TEXT PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    cache_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS features (
    track_id TEXT PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    bpm REAL,
    energy REAL,
    musical_key TEXT,
    feature_version TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embeddings_version ON embeddings(cache_version);
"""

LIBRARY_KEY = "library_path"
CACHE_KEY = "index_cache_version"


class SqliteMetadataStore(MetadataStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _get_kv(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM kv WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else None

    def _set_kv(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO kv(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self._conn.commit()

    def get_library_path(self) -> Path | None:
        value = self._get_kv(LIBRARY_KEY)
        return Path(value) if value else None

    def set_library_path(self, path: Path) -> None:
        self._set_kv(LIBRARY_KEY, str(path.resolve()))

    def get_track(self, track_id: str) -> Track | None:
        row = self._conn.execute(
            "SELECT * FROM tracks WHERE id = ?", (track_id,)
        ).fetchone()
        return _row_to_track(row) if row else None

    def get_track_by_path(self, path: str) -> Track | None:
        row = self._conn.execute(
            "SELECT * FROM tracks WHERE path = ?", (path,)
        ).fetchone()
        return _row_to_track(row) if row else None

    def list_tracks(self) -> list[Track]:
        rows = self._conn.execute("SELECT * FROM tracks ORDER BY path").fetchall()
        return [_row_to_track(row) for row in rows]

    def upsert_track(self, track: Track) -> None:
        self._conn.execute(
            """
            INSERT INTO tracks(
                id, path, title, artist, album, duration_sec,
                size_bytes, mtime, file_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                path = excluded.path,
                title = excluded.title,
                artist = excluded.artist,
                album = excluded.album,
                duration_sec = excluded.duration_sec,
                size_bytes = excluded.size_bytes,
                mtime = excluded.mtime,
                file_hash = excluded.file_hash,
                indexed_at = CURRENT_TIMESTAMP
            """,
            (
                track.id,
                str(track.path),
                track.title,
                track.artist,
                track.album,
                track.duration_sec,
                track.size_bytes,
                track.mtime,
                track.file_hash,
            ),
        )
        self._conn.commit()

    def delete_tracks(self, track_ids: Sequence[str]) -> None:
        if not track_ids:
            return
        placeholders = ",".join("?" * len(track_ids))
        self._conn.execute(
            f"DELETE FROM tracks WHERE id IN ({placeholders})", tuple(track_ids)
        )
        self._conn.commit()

    def get_embedding(self, track_id: str) -> AudioEmbedding | None:
        row = self._conn.execute(
            "SELECT * FROM embeddings WHERE track_id = ?", (track_id,)
        ).fetchone()
        return _row_to_embedding(row) if row else None

    def list_embeddings(self, cache_version: str) -> list[AudioEmbedding]:
        rows = self._conn.execute(
            "SELECT * FROM embeddings WHERE cache_version = ?",
            (cache_version,),
        ).fetchall()
        return [_row_to_embedding(row) for row in rows]

    def upsert_embedding(self, embedding: AudioEmbedding) -> None:
        blob = np.asarray(embedding.vector, dtype=np.float32).tobytes()
        self._conn.execute(
            """
            INSERT INTO embeddings(track_id, vector, model_name, dim, cache_version)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
                vector = excluded.vector,
                model_name = excluded.model_name,
                dim = excluded.dim,
                cache_version = excluded.cache_version
            """,
            (
                embedding.track_id,
                blob,
                embedding.model_name,
                embedding.dim,
                embedding.cache_version,
            ),
        )
        self._conn.commit()

    def get_features(self, track_id: str) -> AudioFeatures | None:
        row = self._conn.execute(
            "SELECT * FROM features WHERE track_id = ?", (track_id,)
        ).fetchone()
        return _row_to_features(row) if row else None

    def upsert_features(self, features: AudioFeatures) -> None:
        self._conn.execute(
            """
            INSERT INTO features(track_id, bpm, energy, musical_key, feature_version)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
                bpm = excluded.bpm,
                energy = excluded.energy,
                musical_key = excluded.musical_key,
                feature_version = excluded.feature_version
            """,
            (
                features.track_id,
                features.bpm,
                features.energy,
                features.musical_key,
                features.feature_version,
            ),
        )
        self._conn.commit()

    def get_index_cache_version(self) -> str | None:
        return self._get_kv(CACHE_KEY)

    def set_index_cache_version(self, version: str) -> None:
        self._set_kv(CACHE_KEY, version)

    def count_indexed(self, cache_version: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM embeddings WHERE cache_version = ?",
            (cache_version,),
        ).fetchone()
        return int(row["n"]) if row else 0


def _row_to_track(row: sqlite3.Row) -> Track:
    return Track(
        id=str(row["id"]),
        path=Path(row["path"]),
        title=row["title"],
        artist=row["artist"],
        album=row["album"],
        duration_sec=row["duration_sec"],
        size_bytes=int(row["size_bytes"]),
        mtime=float(row["mtime"]),
        file_hash=str(row["file_hash"]),
    )


def _row_to_embedding(row: sqlite3.Row) -> AudioEmbedding:
    vector = np.frombuffer(row["vector"], dtype=np.float32).copy()
    return AudioEmbedding(
        track_id=str(row["track_id"]),
        vector=vector,
        model_name=str(row["model_name"]),
        dim=int(row["dim"]),
        cache_version=str(row["cache_version"]),
    )


def _row_to_features(row: sqlite3.Row) -> AudioFeatures:
    return AudioFeatures(
        track_id=str(row["track_id"]),
        bpm=row["bpm"],
        energy=row["energy"],
        musical_key=row["musical_key"],
        feature_version=str(row["feature_version"]),
    )
