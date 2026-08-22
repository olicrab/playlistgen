from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from playlistgen.interface.composition import AppContext, build_context

log = logging.getLogger("playlistgen.gui")

ProgressFn = Callable[[int, int, str], None]
SuccessFn = Callable[[Any], None]
ErrorFn = Callable[[BaseException], None]
JobFn = Callable[[AppContext, ProgressFn | None], Any]


class SerialWorker:
    """All AppContext / SQLite / model work runs on one background thread."""

    def __init__(self, config: Path | None, marshal: Callable[[Callable[[], None]], None]) -> None:
        self._config = config
        self._marshal = marshal
        self._jobs: queue.Queue[
            tuple[JobFn, SuccessFn | None, ErrorFn | None, ProgressFn | None] | None
        ] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="playlistgen-worker", daemon=True)
        self.ctx: AppContext | None = None
        self._ready = threading.Event()
        self._start_error: BaseException | None = None

    def start(self) -> None:
        self._thread.start()

    def wait_ready(self, timeout: float = 30.0) -> None:
        self._ready.wait(timeout=timeout)
        if self._start_error is not None:
            raise self._start_error

    def submit(
        self,
        job: JobFn,
        *,
        on_success: SuccessFn | None = None,
        on_error: ErrorFn | None = None,
        on_progress: ProgressFn | None = None,
    ) -> None:
        self._jobs.put((job, on_success, on_error, on_progress))

    def shutdown(self) -> None:
        self._jobs.put(None)

    def _loop(self) -> None:
        try:
            from playlistgen.interface.cli import _setup_logging

            _setup_logging()
            self.ctx = build_context(self._config)
        except BaseException as exc:  # noqa: BLE001
            self._start_error = exc
            self._ready.set()
            log.exception("Failed to start GUI worker")
            return
        self._ready.set()
        while True:
            item = self._jobs.get()
            if item is None:
                return
            job, on_success, on_error, on_progress = item
            try:
                assert self.ctx is not None
                result = job(self.ctx, on_progress)
            except BaseException as exc:  # noqa: BLE001
                log.exception("GUI job failed")
                if on_error is not None:
                    self._marshal(lambda err=exc: on_error(err))
                continue
            if on_success is not None:
                self._marshal(lambda value=result: on_success(value))
