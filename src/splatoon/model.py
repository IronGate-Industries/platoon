"""In-process Qwen GGUF runtime built on llama-cpp-python.

One `ModelRuntime` owns the only `llama_cpp.Llama` instance in the
process. All generation goes through a single lock, because a Llama
context is not safe for concurrent use. Stage 2 replaces the lock with a
scheduler over parallel KV-cache sequences so many subagents can share
the one set of weights without duplicating them in VRAM.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class Generator(Protocol):
    """Anything that can stream text for a chat. Lets tests inject a fake."""

    def stream(self, messages: list[dict[str, str]], max_tokens: int) -> Iterator[str]: ...


@dataclass(frozen=True)
class ModelConfig:
    model_path: Path
    n_ctx: int = 8192
    n_gpu_layers: int = -1  # -1 = offload every layer to the GPU if one is available
    n_threads: int | None = None
    temperature: float = 0.7
    top_p: float = 0.9


class ModelRuntime:
    """Loads a .gguf once and streams chat completions from it."""

    def __init__(self, config: ModelConfig) -> None:
        # Imported here so that `splatoon --help` and the unit tests work
        # on machines where llama-cpp-python is not installed yet.
        from llama_cpp import Llama

        if not config.model_path.is_file():
            raise FileNotFoundError(f"model file not found: {config.model_path}")

        self._config = config
        self._lock = threading.Lock()
        self._llm = Llama(
            model_path=str(config.model_path),
            n_ctx=config.n_ctx,
            n_gpu_layers=config.n_gpu_layers,
            n_threads=config.n_threads,
            chat_format=None,  # use the chat template embedded in the GGUF
            verbose=False,
        )

    @property
    def n_gpu_layers(self) -> int:
        return self._config.n_gpu_layers

    def stream(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> Iterator[str]:
        """Yield text chunks as they are produced. Holds the generation lock
        for the whole stream, so callers must not interleave streams."""
        with self._lock:
            chunks = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=self._config.temperature,
                top_p=self._config.top_p,
                stream=True,
            )
            for chunk in chunks:
                delta = chunk["choices"][0].get("delta", {})
                text = delta.get("content")
                if text:
                    yield text

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        """Non-streaming convenience wrapper around `stream`."""
        return "".join(self.stream(messages, max_tokens=max_tokens))
