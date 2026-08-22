from __future__ import annotations

from playlistgen.infrastructure.clap_embedder import audio_kwarg_name


class _NewProcessor:
    def __call__(self, audio=None, text=None, **kwargs):  # noqa: ANN001
        return audio


class _LegacyProcessor:
    def __call__(self, audios=None, text=None, **kwargs):  # noqa: ANN001
        return audios


def test_prefers_new_audio_kwarg() -> None:
    assert audio_kwarg_name(_NewProcessor()) == "audio"


def test_falls_back_to_legacy_audios() -> None:
    assert audio_kwarg_name(_LegacyProcessor()) == "audios"
