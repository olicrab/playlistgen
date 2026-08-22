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

_AUDIO_INPUT_KEYS = ("input_features", "is_longer", "attention_mask")
_TEXT_INPUT_KEYS = ("input_ids", "attention_mask", "position_ids")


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

            inputs = _move_to_device(
                _select_inputs(self._process_audio(audio), _AUDIO_INPUT_KEYS),
                self._device,
            )
            with torch.inference_mode():
                output = self._model.get_audio_features(**inputs)
            return l2_normalize(_to_numpy_vector(embedding_tensor(output)))
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"CLAP не смог обработать аудио {path}: {exc}") from exc

    def embed_text(self, text: str) -> Vector:
        self._ensure_loaded()
        cleaned = text.strip()
        if not cleaned:
            raise EmbeddingError("Пустой текстовый промпт")
        try:
            import torch

            inputs = _move_to_device(
                _select_inputs(
                    self._processor(
                        text=[cleaned],
                        return_tensors="pt",
                        padding=True,
                    ),
                    _TEXT_INPUT_KEYS,
                ),
                self._device,
            )
            with torch.inference_mode():
                output = self._model.get_text_features(**inputs)
            return l2_normalize(_to_numpy_vector(embedding_tensor(output)))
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
                dummy = _move_to_device(
                    _select_inputs(
                        processor(text=["probe"], return_tensors="pt", padding=True),
                        _TEXT_INPUT_KEYS,
                    ),
                    device,
                )
                dim = int(embedding_tensor(model.get_text_features(**dummy)).shape[-1])

        extractor = getattr(processor, "feature_extractor", None) or getattr(
            processor, "_audio_processor", None
        )
        native_sr = getattr(extractor, "sampling_rate", None)
        if native_sr:
            self._sample_rate = int(native_sr)

        self._processor = processor
        self._model = model
        self._device = device
        self._dim = dim
        self._audio_kwarg = audio_kwarg_name(processor)
        log.info(
            "CLAP готов (dim=%s, device=%s, sr=%s)",
            dim,
            device,
            self._sample_rate,
        )
        self._assert_text_tower()

    def _assert_text_tower(self) -> None:
        sad = self.embed_text("a sad slow piano ballad")
        metal = self.embed_text("fast aggressive heavy metal guitar")
        similarity = float((sad * metal).sum())
        log.info("Проверка текстового энкодера: косинус sad/metal=%.3f", similarity)
        if similarity > 0.95:
            raise EmbeddingError(
                f"Текстовый энкодер {self.model_name} почти не различает промпты "
                f"(косинус={similarity:.3f}). Это известная поломка "
                f"laion/larger_clap_music. Смените clap_model на "
                f"laion/larger_clap_general или laion/clap-htsat-unfused "
                f"и переиндексируйте библиотеку."
            )


def embedding_tensor(output: object) -> object:
    """transformers 5 возвращает BaseModelOutputWithPooling; раньше был сырой тензор."""
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if isinstance(output, dict) and output.get("pooler_output") is not None:
        return output["pooler_output"]
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if hasattr(first, "pooler_output") and first.pooler_output is not None:
            return first.pooler_output
        return first
    if hasattr(output, "squeeze"):
        return output
    raise TypeError(f"Неожиданный выход CLAP: {type(output)!r}")


def _select_inputs(batch: object, allowed: tuple[str, ...]) -> dict[str, object]:
    items = dict(batch.items() if hasattr(batch, "items") else batch)
    selected = {key: value for key, value in items.items() if key in allowed}
    return selected or items


def _move_to_device(inputs: dict[str, object], device: str) -> dict[str, object]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


def _to_numpy_vector(tensor: object):
    squeezed = tensor.squeeze(0) if hasattr(tensor, "squeeze") else tensor
    if hasattr(squeezed, "detach"):
        squeezed = squeezed.detach()
    if hasattr(squeezed, "cpu"):
        squeezed = squeezed.cpu()
    if hasattr(squeezed, "numpy"):
        squeezed = squeezed.numpy()
    return squeezed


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
