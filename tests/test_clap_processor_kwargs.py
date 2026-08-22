from __future__ import annotations

import numpy as np

from playlistgen.infrastructure.clap_embedder import (
    audio_kwarg_name,
    embedding_tensor,
    _select_inputs,
    _to_numpy_vector,
)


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


class _PoolingOutput:
    def __init__(self, vector: np.ndarray) -> None:
        self.pooler_output = _FakeTensor(vector)


class _FakeTensor:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def squeeze(self, dim: int = 0) -> _FakeTensor:
        return _FakeTensor(np.squeeze(self._data, axis=dim))

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._data


def test_embedding_tensor_from_pooler_output() -> None:
    vector = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    extracted = embedding_tensor(_PoolingOutput(vector))
    assert isinstance(extracted, _FakeTensor)
    np.testing.assert_array_equal(_to_numpy_vector(extracted), np.array([0.1, 0.2, 0.3], dtype=np.float32))


def test_embedding_tensor_from_plain_tensor() -> None:
    tensor = _FakeTensor(np.array([[1.0, 0.0]], dtype=np.float32))
    assert embedding_tensor(tensor) is tensor


def test_select_inputs_keeps_audio_keys() -> None:
    selected = _select_inputs(
        {"input_features": 1, "is_longer": 2, "input_ids": 3, "foo": 4},
        ("input_features", "is_longer", "attention_mask"),
    )
    assert selected == {"input_features": 1, "is_longer": 2}
