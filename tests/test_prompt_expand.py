from __future__ import annotations

from playlistgen.application.prompt_expand import captions_for
from playlistgen.application.ranking import mmr_select
from playlistgen.domain.models import ScoredTrack, Track
from pathlib import Path
import numpy as np


def test_sad_and_happy_expand_to_different_english() -> None:
    sad = " ".join(captions_for("грустный вечер у окна")).lower()
    happy = " ".join(captions_for("веселый танцевальный плейлист")).lower()
    assert "sad" in sad or "melancholic" in sad
    assert "happy" in happy or "upbeat" in happy or "dance" in happy
    assert sad != happy


def test_english_prompt_kept() -> None:
    captions = captions_for("slow sad piano ballad")
    assert any("slow sad piano ballad" in item for item in captions)


def test_mmr_avoids_near_duplicates() -> None:
    def track(name: str) -> Track:
        return Track(
            id=name,
            path=Path(f"/{name}.mp3"),
            title=name,
            artist="A",
            album=None,
            duration_sec=1.0,
            size_bytes=1,
            mtime=0.0,
            file_hash="x",
        )

    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.99, 0.01], dtype=np.float32)
    c = np.array([0.0, 1.0], dtype=np.float32)
    scored = [
        ScoredTrack(track("a"), 0.99),
        ScoredTrack(track("b"), 0.98),
        ScoredTrack(track("c"), 0.80),
    ]
    chosen = mmr_select(
        scored,
        {"a": a, "b": b, "c": c},
        count=2,
        lambda_=0.5,
    )
    ids = [item.track.id for item in chosen]
    assert ids[0] == "a"
    assert "c" in ids
