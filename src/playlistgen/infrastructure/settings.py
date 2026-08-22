from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from playlistgen.domain.exceptions import ConfigError

# larger_clap_music в transformers отдаёт почти константный текстовый вектор
# и ломает retrieval. Рабочие чекпоинты: clap-htsat-unfused, larger_clap_general.
DEFAULT_MODEL = "laion/larger_clap_general"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PLAYLISTGEN_",
        extra="ignore",
    )

    data_dir: Path = Field(default_factory=lambda: Path.home() / ".playlistgen")
    library_path: Path | None = None
    clap_model: str = DEFAULT_MODEL
    device: str = "auto"
    default_count: int = 30
    audio_seconds: float = 10.0
    sample_rate: int = 48000

    @field_validator("default_count")
    @classmethod
    def _count_range(cls, value: int) -> int:
        if value < 1 or value > 500:
            raise ValueError("default_count должен быть в диапазоне 1–500")
        return value

    @property
    def db_path(self) -> Path:
        return self.data_dir / "db" / "metadata.sqlite"

    @property
    def faiss_path(self) -> Path:
        return self.data_dir / "vectors" / "vectors.faiss"

    @property
    def vector_ids_path(self) -> Path:
        return self.data_dir / "vectors" / "ids.json"

    @property
    def numpy_index_path(self) -> Path:
        return self.data_dir / "vectors" / "vectors.npz"

    @property
    def hf_home(self) -> Path:
        return self.data_dir / "models"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss_path.parent.mkdir(parents=True, exist_ok=True)
        self.hf_home.mkdir(parents=True, exist_ok=True)


def resolve_config_path(cli_path: Path | None) -> Path | None:
    if cli_path is not None:
        return cli_path.expanduser().resolve()
    cwd = Path.cwd()
    for folder in (cwd, *cwd.parents):
        candidate = folder / "config" / "config.toml"
        if candidate.is_file():
            return candidate
    home = Path.home() / ".playlistgen" / "config.toml"
    if home.is_file():
        return home
    return None


def _as_path(value: object) -> Path | None:
    if value is None or value == "":
        return None
    return Path(str(value)).expanduser()


def load_settings(cli_config: Path | None = None) -> Settings:
    path = resolve_config_path(cli_config)
    raw: dict[str, object] = {}
    if path is not None:
        if not path.is_file():
            raise ConfigError(f"Файл конфигурации не найден: {path}")
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Некорректный TOML в {path}: {exc}") from exc

        data_dir = _as_path(raw.get("data_dir"))
        if data_dir is not None and not data_dir.is_absolute():
            raw["data_dir"] = (path.parent / data_dir).resolve()
        library = _as_path(raw.get("library_path"))
        if library is not None and not library.is_absolute():
            raw["library_path"] = (path.parent / library).resolve()
        elif library is not None:
            raw["library_path"] = library.resolve()

    try:
        settings = Settings.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise ConfigError(f"Ошибка конфигурации: {exc}") from exc
    settings.ensure_dirs()
    return settings
