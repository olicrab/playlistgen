"""Исключения домена. Сообщения сразу на русском — это пользовательский контракт CLI."""

from __future__ import annotations


class PlaylistGenError(Exception):
    """Базовая ошибка приложения."""


class LibraryNotSetError(PlaylistGenError):
    def __init__(self) -> None:
        super().__init__(
            "Папка музыкальной библиотеки не задана. "
            "Выполните: playlistgen library <path>"
        )


class LibraryNotFoundError(PlaylistGenError):
    def __init__(self, path: str) -> None:
        super().__init__(f"Папка библиотеки не найдена: {path}")


class IndexEmptyError(PlaylistGenError):
    def __init__(self) -> None:
        super().__init__(
            "Индекс пуст или устарел. Сначала выполните: playlistgen index"
        )


class IndexStaleError(PlaylistGenError):
    def __init__(self, have: str, need: str) -> None:
        super().__init__(
            f"Индекс построен для «{have}», сейчас модель «{need}». "
            "Выполните: playlistgen index"
        )


class PresetNotFoundError(PlaylistGenError):
    def __init__(self, query: str) -> None:
        super().__init__(
            f"Пресет «{query}» не найден. Список: playlistgen presets"
        )


class ExportError(PlaylistGenError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


class EmbeddingError(PlaylistGenError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


class ConfigError(PlaylistGenError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
