"""Interactive session: model switching, downloads and `\\team`.

I/O and the model loader are injected, so the flow is testable without a
terminal or a GPU.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from splatoon.catalog import CATALOG, ModelSpec, find_spec, model_file
from splatoon.config import load_config, save_config
from splatoon.downloader import DownloadError, download, is_installed

LoaderFn = Callable[[Path], Any]  # path -> runtime with .stream(messages, max_tokens)


@dataclass
class IO:
    write: Callable[[str], None]  # print without newline (used for progress)
    ask: Callable[[str], str]  # prompt and read one line

    def say(self, text: str = "") -> None:
        self.write(text + "\n")


def qwen_models() -> list[ModelSpec]:
    """Every catalog entry is a Qwen model; `switch qwen` lists them all."""
    return list(CATALOG)


class Session:
    def __init__(
        self,
        io: IO,
        loader: LoaderFn,
        download_fn: Callable[..., None] = download,
    ) -> None:
        self.io = io
        self._loader = loader
        self._download = download_fn
        self.runtime: Any | None = None
        self.active: ModelSpec | None = None

    # ---- startup -------------------------------------------------------

    def load_path(self, path: Path) -> None:
        """Load an arbitrary .gguf file given with --model (not in the catalog)."""
        self.runtime = None
        self.active = None
        self.runtime = self._loader(path)

    def restore_last_model(self) -> None:
        """Load the model chosen last time, if it is still installed."""
        spec = find_spec(str(load_config().get("active_model", "")))
        if spec and is_installed(spec):
            self._load(spec)

    # ---- switch command ------------------------------------------------

    def switch(self, args: list[str]) -> None:
        if not args:
            self._show_status()
            return
        if [a.lower() for a in args] == ["qwen"]:
            self._pick_number(qwen_models())
            return
        spec = find_spec(" ".join(args))
        if spec is None:
            self.io.say("Unknown model. Type `switch qwen` to see the list.")
            return
        self._activate(spec)

    def _show_status(self) -> None:
        if self.active:
            self.io.say(f"Active model: {self.active.label}")
        else:
            self.io.say("No model loaded.")
        self.io.say("Type `switch qwen` to choose one.")

    def _pick_number(self, specs: list[ModelSpec]) -> None:
        self.io.say("Which one?")
        for i, spec in enumerate(specs, 1):
            mark = " [installed]" if is_installed(spec) else ""
            self.io.say(f"  {i}. {spec.label}  (~{spec.size_gb:.1f} GB){mark}")
        answer = self.io.ask("Type a number, or q to cancel: ").strip().lower()
        if answer in ("", "q", "cancel"):
            self.io.say("Cancelled.")
            return
        if not answer.isdigit() or not 1 <= int(answer) <= len(specs):
            self.io.say(f"Please enter a number from 1 to {len(specs)}.")
            return
        self._activate(specs[int(answer) - 1])

    def _activate(self, spec: ModelSpec) -> None:
        if not is_installed(spec):
            answer = self.io.ask(
                f"{spec.label} (~{spec.size_gb:.1f} GB) hasn't been downloaded. "
                "Download it now? [y/N]: "
            ).strip().lower()
            if answer not in ("y", "yes"):
                self.io.say("Cancelled. Nothing was downloaded.")
                return
            self.io.say(f"Downloading {spec.label}...")
            try:
                self._download(spec, progress=self._show_progress)
            except DownloadError as exc:
                self.io.say(f"\nDownload failed: {exc}")
                return
            self.io.say("\nDownload complete.")
        self._load(spec)

    def _show_progress(self, done: int, total: int) -> None:
        if total:
            pct = done * 100 // total
            self.io.write(f"\r  {pct:3d}%  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
        else:
            self.io.write(f"\r  {done / 1e9:.2f} GB")

    def _load(self, spec: ModelSpec) -> None:
        self.io.say(f"Loading {spec.label}...")
        self.runtime = None  # free the previous model before loading the next
        self.active = None
        try:
            self.runtime = self._loader(model_file(spec))
        except Exception as exc:  # llama.cpp raises a variety of errors
            self.io.say(f"Could not load {spec.label}: {exc}")
            return
        self.active = spec
        save_config({"active_model": spec.id})
        self.io.say(f"Now using {spec.label}.")
