"""Task progress lines: what is running, how long it has taken, and how long it took.

In a terminal, steps that do not stream output show a live elapsed timer.
Streamed replies and piped output get a start line and a finish line with
the total time, so nothing is overwritten.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

SPINNER = "|/-\\"
CLEAR = "\r" + " " * 79 + "\r"


def format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s"


class Tasks:
    def __init__(
        self,
        write: Callable[[str], None],
        interactive: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
        tick: float = 0.2,
    ) -> None:
        self._write = write
        self._interactive = sys.stdout.isatty() if interactive is None else interactive
        self._clock = clock
        self._tick = tick
        self._lock = threading.Lock()

    @contextmanager
    def run(self, label: str, live: bool = False) -> Iterator[None]:
        """Announce `label`, time the block, then report done or failed.

        `live=True` shows a spinner with the elapsed time while the block runs,
        but only in an interactive terminal. Use it for steps that print nothing
        themselves."""
        start = self._clock()
        stop = threading.Event()
        spinner = None
        if live and self._interactive:
            spinner = threading.Thread(target=self._spin, args=(label, start, stop), daemon=True)
            spinner.start()
        else:
            self._emit(f"> {label}...")
        try:
            yield
        except BaseException:
            self._finish(f"[failed] {label} after {self._elapsed(start)}", stop, spinner)
            raise
        self._finish(f"[done] {label} in {self._elapsed(start)}", stop, spinner)

    def _elapsed(self, start: float) -> str:
        return format_elapsed(self._clock() - start)

    def _spin(self, label: str, start: float, stop: threading.Event) -> None:
        frame = 0
        while not stop.wait(self._tick):
            with self._lock:
                self._write(f"\r{SPINNER[frame % len(SPINNER)]} {label}... {self._elapsed(start)}")
            frame += 1

    def _finish(self, line: str, stop: threading.Event, spinner: threading.Thread | None) -> None:
        stop.set()
        if spinner is not None:
            spinner.join()
        with self._lock:
            prefix = CLEAR if (spinner is not None or self._interactive) else ""
            self._write(f"{prefix}{line}\n")

    def _emit(self, line: str) -> None:
        with self._lock:
            self._write(line + "\n")
