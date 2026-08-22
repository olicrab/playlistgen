from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path

from playlistgen.domain.exceptions import EmbeddingError
from playlistgen.domain.models import Vector
from playlistgen.domain.ports import AudioEmbedder
from playlistgen.infrastructure.audio_loader import load_mono_segment
from playlistgen.infrastructure.vectors import l2_normalize

log = logging.getLogger("playlistgen.clap")


class ClapAudioEmbedder(AudioEmbedder):
    """CLAP через Hugging Face Transformers. Веса грузятся лениво."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "auto",
        sample_rate: int = 48000,
        audio_seconds: float = 10.0,
        hf_home: Path | None = None,
    ) -> None:
        self._model_name = model_name
        self._requested_device = device
        self._sample_rate = sample_rate
        self._audio_seconds = audio_seconds
        self._hf_home = hf_home
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._dim: int | None = None
        self._audio_kwarg = "audio"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def embed_audio(self, path: Path) -> Vector:
        self._ensure_loaded()
        audio = load_mono_segment(path, self._sample_rate, self._audio_seconds)
        try:
            import torch

            inputs = self._process_audio(audio)
            inputs = {
                key: value.to(self._device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
            with torch.inference_mode():
                vector = self._model.get_audio_features(**inputs)
            return l2_normalize(vector.squeeze(0).detach().cpu().numpy())
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"CLAP не смог обработать аудио {path}: {exc}") from exc

    def embed_text(self, text: str) -> Vector:
        self._ensure_loaded()
        cleaned = text.strip()
        if not cleaned:
            raise EmbeddingError("Пустой текстовый промпт")
        try:
            import torch

            inputs = self._processor(
                text=[cleaned],
                return_tensors="pt",
                padding=True,
            )
            inputs = {
                key: value.to(self._device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
            with torch.inference_mode():
                vector = self._model.get_text_features(**inputs)
            return l2_normalize(vector.squeeze(0).detach().cpu().numpy())
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"CLAP не смог обработать текст: {exc}") from exc

    def _process_audio(self, waveform: object) -> object:
        names: list[str] = []
        for name in (self._audio_kwarg, "audio", "audios"):
            if name not in names:
                names.append(name)
        last_error: Exception | None = None
        for name in names:
            try:
                return self._processor(
                    **{
                        name: [waveform],
                        "sampling_rate": self._sample_rate,
                        "return_tensors": "pt",
                        "padding": True,
                    }
                )
            except (TypeError, ValueError) as exc:
                last_error = exc
                message = str(exc).lower()
                if "audio" in message or "keyword" in message or "deprecated" in message:
                    continue
                raise
        assert last_error is not None
        raise last_error

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if self._hf_home is not None:
            os.environ.setdefault("HF_HOME", str(self._hf_home))
        try:
            import torch
            from transformers import ClapModel, ClapProcessor
        except ImportError as exc:  # pragma: no cover
            raise EmbeddingError(
                "Не установлены torch/transformers. Выполните: pip install -e ."
            ) from exc

        device = _resolve_device(self._requested_device)
        log.info("Загрузка CLAP-модели %s на устройство %s", self._model_name, device)
        try:
            processor = ClapProcessor.from_pretrained(self._model_name)
            model = ClapModel.from_pretrained(self._model_name)
            model.eval()
            try:
                model.to(device)
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "Не удалось перенести модель на %s (%s), используем CPU",
                    device,
                    exc,
                )
                device = "cpu"
                model.to(device)
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(
                f"Не удалось загрузить модель {self._model_name}: {exc}"
            ) from exc

        dim = int(getattr(model.config, "projection_dim", 0) or 0)
        if dim <= 0:
            with torch.inference_mode():
                dummy = processor(
                    text=["probe"], return_tensors="pt", padding=True
                )
                dummy = {
                    key: value.to(device) if hasattr(value, "to") else value
                    for key, value in dummy.items()
                }
                dim = int(model.get_text_features(**dummy).shape[-1])

        self._processor = processor
        self._model = model
        self._device = device
        self._dim = dim
        self._audio_kwarg = audio_kwarg_name(processor)
        log.info("CLAP готов (dim=%s, device=%s)", dim, device)


def audio_kwarg_name(processor: object) -> str:
    """transformers 5+: `audio`; старые CLAP Processor — `audios`."""
    try:
        params = inspect.signature(processor.__call__).parameters
    except (TypeError, ValueError):
        return "audio"
    if "audio" in params:
        return "audio"
    if "audios" in params:
        return "audios"
    return "audio"


def _resolve_device(requested: str) -> str:
    import torch

    name = requested.strip().lower()
    if name == "auto":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return name
