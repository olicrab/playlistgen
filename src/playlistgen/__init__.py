"""Локальный генератор плейлистов Apple Music по текстовому промпту."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("playlistgen")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0"

__all__ = ["__version__"]
