from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tkinter import filedialog, messagebox

from playlistgen.domain.exceptions import PlaylistGenError
from playlistgen.domain.models import (
    LibraryStatus,
    PlaylistDraft,
    Preset,
    ScoredTrack,
    TrackFilter,
)
from playlistgen.interface.composition import AppContext
from playlistgen.interface.gui.worker import ProgressFn, SerialWorker

HISTORY_LIMIT = 25


def run_app(config: Path | None = None) -> None:
    try:
        import customtkinter as ctk
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "GUI extra is not installed. Run: pip install -e '.[gui]'"
        ) from exc

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = PlaylistGenApp(config)
    app.mainloop()


class PlaylistGenApp:
    def __init__(self, config: Path | None) -> None:
        import customtkinter as ctk

        self._ctk = ctk
        self.window = ctk.CTk()
        self.window.title("playlistgen")
        self.window.geometry("1180x760")
        self.window.minsize(960, 640)

        self._draft: PlaylistDraft | None = None
        self._rows: list[tuple[ScoredTrack, object]] = []
        self._busy = False
        self._selected_preset: Preset | None = None
        self._presets: tuple[Preset, ...] = ()

        self.worker = SerialWorker(config, marshal=self._marshal)
        self.worker.start()

        self._build()
        self.window.after(80, self._bootstrap)
        self.window.protocol("WM_DELETE_WINDOW", self._on_close)

    def _marshal(self, callback) -> None:  # type: ignore[no-untyped-def]
        self.window.after(0, callback)

    def _build(self) -> None:
        ctk = self._ctk
        root = self.window
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(root, width=320, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(sidebar, text="playlistgen", font=ctk.CTkFont(size=22, weight="bold")).grid(
            row=0, column=0, padx=18, pady=(20, 4), sticky="w"
        )
        ctk.CTkLabel(
            sidebar,
            text="Local Apple Music playlists from a prompt",
            font=ctk.CTkFont(size=12),
            text_color=("gray40", "gray70"),
        ).grid(row=1, column=0, padx=18, pady=(0, 16), sticky="w")

        ctk.CTkLabel(sidebar, text="Library", font=ctk.CTkFont(weight="bold")).grid(
            row=2, column=0, padx=18, sticky="w"
        )
        self.library_var = ctk.StringVar(value="Not set")
        ctk.CTkLabel(sidebar, textvariable=self.library_var, wraplength=280, justify="left").grid(
            row=3, column=0, padx=18, pady=(4, 8), sticky="w"
        )
        ctk.CTkButton(sidebar, text="Choose folder…", command=self._choose_library).grid(
            row=4, column=0, padx=18, pady=(0, 12), sticky="ew"
        )

        self.status_box = ctk.CTkTextbox(sidebar, height=120, font=ctk.CTkFont(size=12))
        self.status_box.grid(row=5, column=0, padx=18, pady=(0, 12), sticky="ew")
        self.status_box.insert("1.0", "Starting…")
        self.status_box.configure(state="disabled")

        self.force_index = ctk.CTkCheckBox(sidebar, text="Recompute all embeddings")
        self.force_index.grid(row=6, column=0, padx=18, pady=(0, 8), sticky="w")
        self.index_btn = ctk.CTkButton(sidebar, text="Index library", command=self._index)
        self.index_btn.grid(row=7, column=0, padx=18, pady=(0, 8), sticky="ew")

        self.progress = ctk.CTkProgressBar(sidebar)
        self.progress.grid(row=8, column=0, padx=18, pady=(4, 4), sticky="ew")
        self.progress.set(0)
        self.progress_label = ctk.CTkLabel(sidebar, text="Idle", text_color=("gray40", "gray70"))
        self.progress_label.grid(row=9, column=0, padx=18, pady=(0, 16), sticky="w")

        self.log_box = ctk.CTkTextbox(sidebar, height=180, font=ctk.CTkFont(size=11))
        self.log_box.grid(row=10, column=0, padx=18, pady=(0, 18), sticky="nsew")
        sidebar.grid_rowconfigure(10, weight=1)

        main = ctk.CTkFrame(root, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=18, pady=16)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(6, weight=1)

        ctk.CTkLabel(main, text="Prompt", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.prompt = ctk.CTkTextbox(main, height=88)
        self.prompt.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        self.prompt.bind("<KeyRelease>", lambda _e: self._clear_preset_if_edited())

        self.history_menu = ctk.CTkOptionMenu(
            main, values=["Recent prompts"], command=self._apply_history
        )
        self.history_menu.grid(row=2, column=0, sticky="w", pady=(0, 10))
        self.history_menu.set("Recent prompts")

        presets_wrap = ctk.CTkFrame(main, fg_color="transparent")
        presets_wrap.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        self._presets_frame = presets_wrap

        params = ctk.CTkFrame(main)
        params.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        for col in range(4):
            params.grid_columnconfigure(col, weight=1)

        ctk.CTkLabel(params, text="Tracks").grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")
        self.count_var = ctk.IntVar(value=30)
        self.count_label = ctk.CTkLabel(params, text="30")
        self.count_label.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="e")
        self.count_slider = ctk.CTkSlider(
            params, from_=10, to=80, number_of_steps=70, command=self._on_count
        )
        self.count_slider.set(30)
        self.count_slider.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(params, text="Playlist name").grid(
            row=0, column=1, padx=10, pady=(10, 0), sticky="w"
        )
        self.name_entry = ctk.CTkEntry(params, placeholder_text="Auto from prompt")
        self.name_entry.grid(row=1, column=1, padx=10, pady=(0, 10), sticky="ew")

        self.bpm_enabled = ctk.CTkCheckBox(params, text="Limit BPM", command=self._sync_bpm_state)
        self.bpm_enabled.grid(row=0, column=2, padx=10, pady=(10, 0), sticky="w")
        bpm_row = ctk.CTkFrame(params, fg_color="transparent")
        bpm_row.grid(row=1, column=2, padx=10, pady=(0, 10), sticky="ew")
        self.bpm_min = ctk.CTkEntry(bpm_row, width=64, placeholder_text="min")
        self.bpm_min.pack(side="left")
        ctk.CTkLabel(bpm_row, text="–").pack(side="left", padx=6)
        self.bpm_max = ctk.CTkEntry(bpm_row, width=64, placeholder_text="max")
        self.bpm_max.pack(side="left")
        self.bpm_min.insert(0, "90")
        self.bpm_max.insert(0, "140")
        self._sync_bpm_state()

        actions = ctk.CTkFrame(params, fg_color="transparent")
        actions.grid(row=0, column=3, rowspan=2, padx=10, pady=10, sticky="e")
        self.generate_btn = ctk.CTkButton(
            actions, text="Generate preview", width=160, command=self._generate
        )
        self.generate_btn.pack(pady=(0, 8))
        self.export_btn = ctk.CTkButton(
            actions, text="Export to Music", width=160, command=self._export, state="disabled"
        )
        self.export_btn.pack()

        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=5, column=0, sticky="ew")
        ctk.CTkLabel(header, text="Results", font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkButton(header, text="Select all", width=90, command=lambda: self._set_all(True)).pack(
            side="right", padx=(8, 0)
        )
        ctk.CTkButton(header, text="None", width=70, command=lambda: self._set_all(False)).pack(
            side="right"
        )

        self.results = ctk.CTkScrollableFrame(main)
        self.results.grid(row=6, column=0, sticky="nsew", pady=(8, 0))
        self.results.grid_columnconfigure(1, weight=1)
        self.caption_var = ctk.StringVar(value="")
        ctk.CTkLabel(
            main,
            textvariable=self.caption_var,
            text_color=("gray40", "gray70"),
            wraplength=760,
            justify="left",
        ).grid(row=7, column=0, sticky="w", pady=(8, 0))

    def _bootstrap(self) -> None:
        try:
            self.worker.wait_ready(timeout=60)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("playlistgen", str(exc))
            return
        assert self.worker.ctx is not None
        self._presets = self.worker.ctx.presets.all()
        self._render_presets()
        self._reload_history()
        self._refresh_status()
        self._log("Ready.")

    def _render_presets(self) -> None:
        ctk = self._ctk
        for child in self._presets_frame.winfo_children():
            child.destroy()
        ctk.CTkLabel(self._presets_frame, text="Presets").pack(anchor="w")
        chips = ctk.CTkFrame(self._presets_frame, fg_color="transparent")
        chips.pack(fill="x", pady=(4, 0))
        for index, preset in enumerate(self._presets):
            btn = ctk.CTkButton(
                chips,
                text=preset.name.split("/")[0].strip(),
                width=110,
                height=28,
                fg_color=("gray80", "gray25"),
                text_color=("gray10", "gray90"),
                hover_color=("gray70", "gray35"),
                command=lambda p=preset: self._apply_preset(p),
            )
            btn.grid(row=index // 5, column=index % 5, padx=4, pady=4, sticky="w")

    def _apply_preset(self, preset: Preset) -> None:
        self._selected_preset = preset
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", preset.name)
        if preset.bpm_min is not None or preset.bpm_max is not None:
            self.bpm_enabled.select()
            self.bpm_min.delete(0, "end")
            self.bpm_max.delete(0, "end")
            self.bpm_min.insert(0, str(int(preset.bpm_min or 60)))
            self.bpm_max.insert(0, str(int(preset.bpm_max or 180)))
        else:
            self.bpm_enabled.deselect()
        self._sync_bpm_state()
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, preset.name.split("/")[0].strip())

    def _clear_preset_if_edited(self) -> None:
        if self._selected_preset is None:
            return
        text = self.prompt.get("1.0", "end").strip()
        if text != self._selected_preset.name:
            self._selected_preset = None

    def _on_count(self, value: float) -> None:
        self.count_var.set(int(value))
        self.count_label.configure(text=str(int(value)))

    def _sync_bpm_state(self) -> None:
        state = "normal" if self.bpm_enabled.get() else "disabled"
        self.bpm_min.configure(state=state)
        self.bpm_max.configure(state=state)

    def _choose_library(self) -> None:
        path = filedialog.askdirectory(title="Music library folder")
        if not path:
            return

        def job(ctx: AppContext, _progress: ProgressFn | None) -> Path:
            return ctx.set_library().execute(Path(path))

        self._run(job, on_success=self._on_library_set, label="Setting library…")

    def _on_library_set(self, path: Path) -> None:
        self.library_var.set(str(path))
        self._log(f"Library: {path}")
        self._refresh_status()

    def _index(self) -> None:
        force = bool(self.force_index.get())

        def job(ctx: AppContext, progress: ProgressFn | None):
            return ctx.index_library().execute(force=force, progress=progress)

        self._run(job, on_success=self._on_indexed, label="Indexing…", with_progress=True)

    def _on_indexed(self, result) -> None:  # noqa: ANN001
        self._log(
            f"Indexed {result.processed} files, skipped {result.skipped}, "
            f"failed {result.failed}, cache {result.cache_version}"
        )
        self._refresh_status()

    def _generate(self) -> None:
        prompt = self.prompt.get("1.0", "end").strip()
        if not prompt:
            messagebox.showinfo("playlistgen", "Enter a prompt or click a preset.")
            return
        name = self.name_entry.get().strip() or None
        count = int(self.count_slider.get())
        preset = self._selected_preset
        track_filter = self._read_filter()

        def job(ctx: AppContext, _progress: ProgressFn | None) -> PlaylistDraft:
            return ctx.generate_playlist().build(
                prompt,
                count=count,
                playlist_name=name,
                preset=preset,
                track_filter=track_filter,
            )

        self._run(job, on_success=self._on_generated, label="Generating…")

    def _read_filter(self) -> TrackFilter | None:
        if not self.bpm_enabled.get():
            return None
        try:
            lo = float(self.bpm_min.get()) if self.bpm_min.get().strip() else None
            hi = float(self.bpm_max.get()) if self.bpm_max.get().strip() else None
        except ValueError:
            messagebox.showerror("playlistgen", "BPM min/max must be numbers.")
            return None
        return TrackFilter(bpm_min=lo, bpm_max=hi, hard=True)

    def _on_generated(self, draft: PlaylistDraft) -> None:
        self._draft = draft
        self._remember_prompt(self.prompt.get("1.0", "end").strip())
        self._render_results(draft)
        self.export_btn.configure(state="normal")
        captions = " · ".join(draft.search_captions[:3])
        self.caption_var.set(f"{len(draft.tracks)} tracks · {captions}")
        self._log(f"Preview: {draft.name} ({len(draft.tracks)} tracks)")

    def _render_results(self, draft: PlaylistDraft) -> None:
        ctk = self._ctk
        for child in self.results.winfo_children():
            child.destroy()
        self._rows = []
        header = ("", "#", "Artist", "Title", "Score", "BPM", "")
        widths = (36, 36, 180, 280, 70, 60, 90)
        for col, text in enumerate(header):
            lbl = ctk.CTkLabel(self.results, text=text, font=ctk.CTkFont(size=12, weight="bold"))
            lbl.grid(row=0, column=col, padx=4, pady=(0, 6), sticky="w")
        for index, item in enumerate(draft.tracks, start=1):
            checked = ctk.CTkCheckBox(self.results, text="", width=28)
            checked.select()
            checked.grid(row=index, column=0, padx=4, pady=2)
            bpm = "—"
            if item.features is not None and item.features.bpm is not None:
                bpm = f"{item.features.bpm:.0f}"
            values = (
                str(index),
                item.track.display_artist,
                item.track.display_title,
                f"{item.score:.3f}",
                bpm,
            )
            for col, text in enumerate(values, start=1):
                ctk.CTkLabel(self.results, text=text, anchor="w").grid(
                    row=index, column=col, padx=4, pady=2, sticky="w"
                )
            path = item.track.path
            ctk.CTkButton(
                self.results,
                text="Finder",
                width=70,
                height=24,
                command=lambda p=path: self._reveal(p),
            ).grid(row=index, column=6, padx=4, pady=2)
            self._rows.append((item, checked))
        for col, width in enumerate(widths):
            self.results.grid_columnconfigure(col, minsize=width)

    def _set_all(self, value: bool) -> None:
        for _item, box in self._rows:
            if value:
                box.select()
            else:
                box.deselect()

    def _export(self) -> None:
        if self._draft is None:
            return
        selected = [item for item, box in self._rows if box.get()]
        if not selected:
            messagebox.showinfo("playlistgen", "Select at least one track.")
            return
        name = self.name_entry.get().strip() or self._draft.name
        draft = PlaylistDraft(
            name=name,
            prompt=self._draft.prompt,
            tracks=tuple(selected),
            preset_id=self._draft.preset_id,
            search_captions=self._draft.search_captions,
        )

        def job(ctx: AppContext, _progress: ProgressFn | None):
            return ctx.generate_playlist().export_draft(draft)

        self._run(job, on_success=self._on_exported, label="Exporting to Music.app…")

    def _on_exported(self, result) -> None:  # noqa: ANN001
        msg = f"Created «{result.playlist_name}» ({result.added} tracks) in Music.app"
        self._log(msg)
        if result.skipped:
            self._log(f"Skipped {len(result.skipped)} files")
        messagebox.showinfo("playlistgen", msg)

    def _reveal(self, path: Path) -> None:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            subprocess.Popen(["open", str(path.parent)])

    def _refresh_status(self) -> None:
        def job(ctx: AppContext, _progress: ProgressFn | None) -> LibraryStatus:
            return ctx.status().execute()

        self.worker.submit(
            job,
            on_success=self._show_status,
            on_error=lambda exc: self._log(f"Status error: {exc}"),
        )

    def _show_status(self, info: LibraryStatus) -> None:
        path = str(info.library_path) if info.library_path else "Not set"
        self.library_var.set(path)
        text = (
            f"Library: {path}\n"
            f"Files on disk: {info.scanned_hint}\n"
            f"Indexed: {info.indexed}\n"
            f"Model: {info.model_name}\n"
            f"Cache: {info.cache_version or '—'}"
        )
        self.status_box.configure(state="normal")
        self.status_box.delete("1.0", "end")
        self.status_box.insert("1.0", text)
        self.status_box.configure(state="disabled")

    def _run(self, job, *, on_success, label: str, with_progress: bool = False) -> None:  # noqa: ANN001
        if self._busy:
            return
        self._set_busy(True, label)

        def progress(current: int, total: int, message: str) -> None:
            self._marshal(lambda: self._set_progress(current, total, message))

        self.worker.submit(
            job,
            on_success=lambda result: self._finish_ok(result, on_success),
            on_error=self._finish_err,
            on_progress=progress if with_progress else None,
        )

    def _finish_ok(self, result, on_success) -> None:  # noqa: ANN001
        self._set_busy(False, "Idle")
        on_success(result)

    def _finish_err(self, exc: BaseException) -> None:
        self._set_busy(False, "Idle")
        message = str(exc) if isinstance(exc, PlaylistGenError) else f"{type(exc).__name__}: {exc}"
        self._log(message)
        messagebox.showerror("playlistgen", message)

    def _set_busy(self, busy: bool, label: str) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        for widget in (self.index_btn, self.generate_btn):
            widget.configure(state=state)
        if not busy:
            self.export_btn.configure(state="normal" if self._draft else "disabled")
        else:
            self.export_btn.configure(state="disabled")
        self.progress_label.configure(text=label)
        if not busy:
            self.progress.set(0)

    def _set_progress(self, current: int, total: int, message: str) -> None:
        fraction = current / total if total else 0
        self.progress.set(min(max(fraction, 0.0), 1.0))
        self.progress_label.configure(text=f"{current}/{total}  {message}")

    def _history_path(self) -> Path | None:
        ctx = self.worker.ctx
        if ctx is None:
            return None
        return ctx.settings.data_dir / "gui_history.json"

    def _reload_history(self) -> None:
        path = self._history_path()
        prompts = []
        if path is not None and path.is_file():
            try:
                prompts = json.loads(path.read_text(encoding="utf-8")).get("prompts", [])
            except json.JSONDecodeError:
                prompts = []
        values = ["Recent prompts", *prompts[:HISTORY_LIMIT]]
        self.history_menu.configure(values=values)

    def _remember_prompt(self, prompt: str) -> None:
        path = self._history_path()
        if path is None or not prompt:
            return
        items: list[str] = []
        if path.is_file():
            try:
                items = list(json.loads(path.read_text(encoding="utf-8")).get("prompts", []))
            except json.JSONDecodeError:
                items = []
        items = [prompt, *[item for item in items if item != prompt]][:HISTORY_LIMIT]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"prompts": items}, ensure_ascii=False, indent=2), encoding="utf-8")
        self.history_menu.configure(values=["Recent prompts", *items])

    def _apply_history(self, value: str) -> None:
        if value == "Recent prompts":
            return
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", value)
        self._selected_preset = None
        self.history_menu.set("Recent prompts")

    def _log(self, message: str) -> None:
        self.log_box.insert("end", message + "\n")
        self.log_box.see("end")

    def _on_close(self) -> None:
        self.worker.shutdown()
        self.window.destroy()

    def mainloop(self) -> None:
        self.window.mainloop()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="playlistgen-gui")
    parser.add_argument("--config", "-c", type=Path, default=None)
    args = parser.parse_args()
    run_app(args.config)
