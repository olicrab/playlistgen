from __future__ import annotations

from dataclasses import replace

from playlistgen.domain.models import Preset, ScoredTrack

BPM_PENALTY = 0.85
ENERGY_PENALTY = 0.9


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
