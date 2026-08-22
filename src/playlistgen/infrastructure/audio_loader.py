from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from playlistgen.domain.exceptions import EmbeddingError


def load_mono_segment(
    path: Path,
    sample_rate: int,
    seconds: float,
) -> NDArray[np.float32]:
    """Загружает моно-фрагмент из середины файла."""
    audio = _read_audio(path, sample_rate)
    if audio.size == 0:
        raise EmbeddingError(f"Пустой аудиофайл: {path}")
    target = int(sample_rate * max(seconds, 0.5))
    if audio.size > target:
        start = (audio.size - target) // 2
        audio = audio[start : start + target]
    return np.ascontiguousarray(audio, dtype=np.float32)


def _read_audio(path: Path, sample_rate: int) -> NDArray[np.float32]:
    errors: list[str] = []

    try:
        import soundfile as sf

        data, file_sr = sf.read(str(path), always_2d=False)
        audio = _to_mono(np.asarray(data, dtype=np.float32))
        return _resample(audio, int(file_sr), sample_rate)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"soundfile: {exc}")

    try:
        import librosa

        audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
        return np.asarray(audio, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"librosa: {exc}")

    raise EmbeddingError(
        f"Не удалось декодировать {path}. "
        f"Установите ffmpeg (brew install ffmpeg). Детали: {'; '.join(errors)}"
    )


def _to_mono(audio: NDArray[np.floating]) -> NDArray[np.float32]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=1).astype(np.float32)


def _resample(
    audio: NDArray[np.float32], source_sr: int, target_sr: int
) -> NDArray[np.float32]:
    if source_sr == target_sr:
        return audio
    import librosa

    return np.asarray(
        librosa.resample(audio, orig_sr=source_sr, target_sr=target_sr),
        dtype=np.float32,
    )
