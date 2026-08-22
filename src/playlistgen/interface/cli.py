from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from playlistgen.domain.exceptions import PlaylistGenError
from playlistgen.domain.models import ExportResult, PlaylistDraft
from playlistgen.interface.composition import AppContext, build_context

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="playlistgen",
    help="Local Apple Music playlist generator from a text prompt.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode="rich",
)

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to config.toml"),
]


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(console=err_console, show_path=False, markup=True)],
        force=True,
    )
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _context(config: Path | None) -> AppContext:
    _setup_logging()
    return build_context(config)


def _handle(exc: Exception) -> None:
    if isinstance(exc, PlaylistGenError):
        err_console.print(f"[red]Ошибка:[/red] {exc}")
        raise typer.Exit(code=1)
    if isinstance(exc, typer.Exit):
        raise exc
    logging.getLogger("playlistgen").exception("Непредвиденная ошибка")
    err_console.print(f"[red]Непредвиденная ошибка:[/red] {exc}")
    raise typer.Exit(code=1)


def _register(name_en: str, help_text: str, *aliases: str):
    def decorator(func):  # type: ignore[no-untyped-def]
        app.command(name=name_en, help=help_text)(func)
        for alias in aliases:
            app.command(name=alias, help=help_text, hidden=True)(func)
        return func

    return decorator


@_register("library", "Set the local music folder", "библиотека")
def set_library(
    path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            help="Music folder",
        ),
    ],
    config: ConfigOption = None,
) -> None:
    try:
        resolved = _context(config).set_library().execute(path)
    except Exception as exc:  # noqa: BLE001
        _handle(exc)
        return
    console.print(f"Библиотека: [bold]{resolved}[/bold]")


@_register("index", "Index the library (incremental, resumable)", "индекс")
def index_library(
    force: Annotated[
        bool,
        typer.Option("--force", help="Recompute all embeddings"),
    ] = False,
    config: ConfigOption = None,
) -> None:
    try:
        ctx = _context(config)
        use_case = ctx.index_library()
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Индексация", total=1)

            def report(current: int, total: int, message: str) -> None:
                progress.update(
                    task_id,
                    completed=current,
                    total=max(total, 1),
                    description=f"Индексация · {message}",
                )

            result = use_case.execute(force=force, progress=report)
    except Exception as exc:  # noqa: BLE001
        _handle(exc)
        return

    console.print(
        f"Готово: просмотрено [bold]{result.scanned}[/bold], "
        f"обработано [bold]{result.processed}[/bold], "
        f"пропущено {result.skipped}, ошибок {result.failed}, "
        f"удалено устаревших {result.removed}."
    )
    console.print(f"Версия кэша: {result.cache_version}")


@_register("generate", "Build a playlist from a free-text prompt", "создать")
def generate(
    prompt: Annotated[str, typer.Argument(help="Text prompt (Russian or English)")],
    count: Annotated[
        int | None,
        typer.Option("--count", "-n", help="How many tracks to include"),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", "-N", help="Apple Music playlist name"),
    ] = None,
    no_export: Annotated[
        bool,
        typer.Option(
            "--no-export",
            help="Print matches only, do not create a playlist",
        ),
    ] = False,
    config: ConfigOption = None,
) -> None:
    _run_generate(
        prompt=prompt,
        preset_query=None,
        count=count,
        name=name,
        no_export=no_export,
        config=config,
    )


@_register("preset", "Build a playlist from a named preset", "пресет")
def generate_preset(
    preset: Annotated[str, typer.Argument(help="Preset name, e.g. rock, sad, chill")],
    count: Annotated[
        int | None,
        typer.Option("--count", "-n", help="How many tracks to include"),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", "-N", help="Apple Music playlist name"),
    ] = None,
    no_export: Annotated[
        bool,
        typer.Option(
            "--no-export",
            help="Print matches only, do not create a playlist",
        ),
    ] = False,
    config: ConfigOption = None,
) -> None:
    _run_generate(
        prompt=preset,
        preset_query=preset,
        count=count,
        name=name,
        no_export=no_export,
        config=config,
    )


@_register("presets", "List built-in presets", "пресеты")
def list_presets(config: ConfigOption = None) -> None:
    try:
        presets = _context(config).presets.all()
    except Exception as exc:  # noqa: BLE001
        _handle(exc)
        return
    table = Table(title="Пресеты", show_lines=False)
    table.add_column("Команда", style="cyan")
    table.add_column("Название")
    table.add_column("Описание")
    for item in presets:
        table.add_row(item.id, item.name, item.description)
    console.print(table)
    console.print("Example: [bold]playlistgen preset rock --count 30[/bold]")


@_register("gui", "Open the graphical interface")
def gui_command(config: ConfigOption = None) -> None:
    try:
        from playlistgen.interface.gui.app import run_app
    except ImportError as exc:
        err_console.print(
            "[red]GUI dependencies are missing.[/red] Install with: pip install -e '.[gui]'"
        )
        raise typer.Exit(code=1) from exc
    run_app(config)


@_register("status", "Show library path, model, and index size", "статус")
def status(config: ConfigOption = None) -> None:
    try:
        info = _context(config).status().execute()
    except Exception as exc:  # noqa: BLE001
        _handle(exc)
        return
    table = Table(show_header=False, box=None)
    table.add_row("Библиотека", str(info.library_path) if info.library_path else "не задана")
    table.add_row("Файлов в папке", str(info.scanned_hint))
    table.add_row("Проиндексировано", str(info.indexed))
    table.add_row("Модель", info.model_name)
    table.add_row("Версия кэша", info.cache_version or "—")
    table.add_row("Данные", str(info.data_dir))
    console.print(table)


def _run_generate(
    *,
    prompt: str,
    preset_query: str | None,
    count: int | None,
    name: str | None,
    no_export: bool,
    config: Path | None,
) -> None:
    try:
        ctx = _context(config)
        preset = ctx.presets.find(preset_query) if preset_query else None
        size = count if count is not None else ctx.settings.default_count
        use_case = ctx.generate_playlist()
        draft = use_case.build(
            prompt,
            count=size,
            playlist_name=name,
            preset=preset,
        )
    except Exception as exc:  # noqa: BLE001
        _handle(exc)
        return
    _print_draft(draft, exported=None, show_export_status=False)
    if no_export:
        console.print("[yellow]Экспорт в Apple Music пропущен.[/yellow]")
        return
    try:
        exported = use_case.export_draft(draft)
    except Exception as exc:  # noqa: BLE001
        _handle(exc)
        return
    _print_export(exported)


def _print_draft(
    draft: PlaylistDraft,
    exported: ExportResult | None = None,
    *,
    show_export_status: bool = True,
) -> None:
    table = Table(title=f"Плейлист: {draft.name}")
    table.add_column("#", justify="right")
    table.add_column("Исполнитель")
    table.add_column("Трек")
    table.add_column("Сходство", justify="right")
    table.add_column("BPM", justify="right")
    for index, item in enumerate(draft.tracks, start=1):
        bpm = "—"
        if item.features is not None and item.features.bpm is not None:
            bpm = f"{item.features.bpm:.0f}"
        table.add_row(
            str(index),
            item.track.display_artist,
            item.track.display_title,
            f"{item.score:.3f}",
            bpm,
        )
    console.print(table)
    console.print(f"Промпт: [italic]{draft.prompt}[/italic]")
    if draft.search_captions:
        console.print(
            "Поиск: [dim]"
            + " · ".join(draft.search_captions[:3])
            + "[/dim]"
        )
    if not show_export_status:
        return
    if exported is None:
        console.print("[yellow]Экспорт в Apple Music пропущен.[/yellow]")
        return
    _print_export(exported)


def _print_export(exported: ExportResult) -> None:
    console.print(
        f"В Music.app создан плейлист [bold]{exported.playlist_name}[/bold] "
        f"({exported.added} треков)."
    )
    if exported.skipped:
        err_console.print(
            f"[yellow]Не добавлено {len(exported.skipped)} файл(ов).[/yellow]"
        )
        for warning in exported.warnings:
            err_console.print(f"  {warning}")


def main() -> None:
    app()
