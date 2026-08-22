from __future__ import annotations

from pathlib import Path

from playlistgen.application.ranking import apply_hard_filters, apply_soft_filters, take_top
from playlistgen.domain.models import AudioFeatures, Preset, ScoredTrack, Track, TrackFilter


def _track(name: str) -> Track:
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


def test_soft_bpm_filter_reorders() -> None:
    preset = Preset(
        id="energy",
        name="Энергично",
        description="",
        prompt="x",
        bpm_min=120,
    )
    slow = ScoredTrack(
        track=_track("slow"),
        score=0.99,
        features=AudioFeatures("slow", bpm=70, energy=0.2, musical_key="A", feature_version="v"),
    )
    fast = ScoredTrack(
        track=_track("fast"),
        score=0.90,
        features=AudioFeatures("fast", bpm=140, energy=0.8, musical_key="C", feature_version="v"),
    )
    ranked = apply_soft_filters([slow, fast], preset)
    assert ranked[0].track.id == "fast"
    assert ranked[1].score < slow.score


def test_hard_bpm_filter_drops_out_of_range() -> None:
    slow = ScoredTrack(
        track=_track("slow"),
        score=0.99,
        features=AudioFeatures("slow", bpm=70, energy=0.2, musical_key="A", feature_version="v"),
    )
    fast = ScoredTrack(
        track=_track("fast"),
        score=0.50,
        features=AudioFeatures("fast", bpm=140, energy=0.8, musical_key="C", feature_version="v"),
    )
    kept = apply_hard_filters(
        [slow, fast],
        TrackFilter(bpm_min=120, bpm_max=180, hard=True),
    )
    assert [item.track.id for item in kept] == ["fast"]


def test_take_top() -> None:
    items = [
        ScoredTrack(_track("a"), 0.2),
        ScoredTrack(_track("b"), 0.9),
        ScoredTrack(_track("c"), 0.5),
    ]
    assert [item.track.id for item in take_top(items, 2)] == ["a", "b"]
