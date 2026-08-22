from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from playlistgen.domain.models import AudioFeatures
from playlistgen.domain.ports import FeatureExtractor

log = logging.getLogger("playlistgen.features")

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FEATURE_VERSION = "librosa-v1"


class LibrosaFeatureExtractor(FeatureExtractor):
    def __init__(self, duration_sec: float = 45.0) -> None:
        self._duration = duration_sec

    @property
    def version(self) -> str:
        return FEATURE_VERSION

    def extract(self, path: Path, track_id: str) -> AudioFeatures:
        try:
            import librosa

            audio, sample_rate = librosa.load(
                str(path), sr=22050, mono=True, duration=self._duration
            )
            if audio.size == 0:
                return AudioFeatures(track_id, None, None, None, self.version)

            tempo, _ = librosa.beat.beat_track(y=audio, sr=sample_rate)
            bpm = float(np.atleast_1d(tempo)[0])
            rms = librosa.feature.rms(y=audio)
            energy = float(np.clip(np.mean(rms) * 8.0, 0.0, 1.0))
            chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
            key_idx = int(np.argmax(np.mean(chroma, axis=1)))
            key = KEYS[key_idx % len(KEYS)]
            return AudioFeatures(
                track_id=track_id,
                bpm=bpm,
                energy=energy,
                musical_key=key,
                feature_version=self.version,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось извлечь признаки %s: %s", path, exc)
            return AudioFeatures(track_id, None, None, None, self.version)
