from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from playlistgen.domain.models import Preset, ScoredTrack, TrackFilter, Vector

BPM_PENALTY = 0.75
ENERGY_PENALTY = 0.85
MMR_LAMBDA = 0.78


def apply_soft_filters(
    scored: list[ScoredTrack],
    preset: Preset | None,
) -> list[ScoredTrack]:
    """Мягко штрафует треки вне желаемого BPM/энергии, не выкидывая их."""
    if preset is None:
        return list(scored)

    adjusted: list[ScoredTrack] = []
    for item in scored:
        score = item.score
        feat = item.features
        if feat is not None:
            if (
                preset.bpm_min is not None
                and feat.bpm is not None
                and feat.bpm < preset.bpm_min
            ):
                score *= BPM_PENALTY
            if (
                preset.bpm_max is not None
                and feat.bpm is not None
                and feat.bpm > preset.bpm_max
            ):
                score *= BPM_PENALTY
            if (
                preset.energy_min is not None
                and feat.energy is not None
                and feat.energy < preset.energy_min
            ):
                score *= ENERGY_PENALTY
            if (
                preset.energy_max is not None
                and feat.energy is not None
                and feat.energy > preset.energy_max
            ):
                score *= ENERGY_PENALTY
        adjusted.append(replace(item, score=score))

    adjusted.sort(key=lambda item: item.score, reverse=True)
    return adjusted


def take_top(scored: list[ScoredTrack], count: int) -> list[ScoredTrack]:
    return scored[: max(0, count)]


def apply_hard_filters(
    scored: list[ScoredTrack],
    track_filter: TrackFilter | None,
) -> list[ScoredTrack]:
    """Жёстко отсекает треки вне BPM/энергии. Треки без фич сохраняются."""
    if track_filter is None or not track_filter.hard:
        return list(scored)
    kept: list[ScoredTrack] = []
    for item in scored:
        feat = item.features
        if feat is None:
            kept.append(item)
            continue
        if (
            track_filter.bpm_min is not None
            and feat.bpm is not None
            and feat.bpm < track_filter.bpm_min
        ):
            continue
        if (
            track_filter.bpm_max is not None
            and feat.bpm is not None
            and feat.bpm > track_filter.bpm_max
        ):
            continue
        if (
            track_filter.energy_min is not None
            and feat.energy is not None
            and feat.energy < track_filter.energy_min
        ):
            continue
        if (
            track_filter.energy_max is not None
            and feat.energy is not None
            and feat.energy > track_filter.energy_max
        ):
            continue
        kept.append(item)
    return kept


def mmr_select(
    scored: list[ScoredTrack],
    embeddings: dict[str, Vector],
    count: int,
    *,
    lambda_: float = MMR_LAMBDA,
) -> list[ScoredTrack]:
    """Смешивает релевантность и разнообразие, чтобы плейлист не схлопывался в один кластер."""
    if count <= 0 or not scored:
        return []
    remaining = list(scored)
    selected: list[ScoredTrack] = [remaining.pop(0)]
    while remaining and len(selected) < count:
        best_index = 0
        best_value = float("-inf")
        for index, item in enumerate(remaining):
            vector = embeddings.get(item.track.id)
            if vector is None:
                value = float(item.score)
            else:
                diversity = max(
                    (
                        _cosine(vector, embeddings[chosen.track.id])
                        for chosen in selected
                        if chosen.track.id in embeddings
                    ),
                    default=0.0,
                )
                value = lambda_ * float(item.score) - (1.0 - lambda_) * diversity
            if value > best_value:
                best_value = value
                best_index = index
        selected.append(remaining.pop(best_index))
    return selected


def mean_query(vectors: list[Vector]) -> Vector:
    stacked = np.stack([np.asarray(item, dtype=np.float32).reshape(-1) for item in vectors])
    mean = stacked.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:
        return mean.astype(np.float32)
    return (mean / np.float32(norm)).astype(np.float32)


def _cosine(left: NDArray[np.floating], right: NDArray[np.floating]) -> float:
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
