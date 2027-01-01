"""In-process GGUF runtime with optional MTMD vision support.

Vision models use llama-cpp-python's MTMDChatHandler. The handler owns the
multimodal projector and converts OpenAI-style image_url message parts into
llama.cpp multimodal input.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


_NATIVE_STDERR_LOCK = threading.RLock()


@contextmanager
def _quiet_native_stderr():
    """Suppress noisy C/C++ backend diagnostics during inference."""
    with _NATIVE_STDERR_LOCK:
        try:
            sys.stderr.flush()
            saved_fd = os.dup(2)
            null_fd = os.open(os.devnull, os.O_WRONLY)
        except OSError:
            yield
            return
        try:
            os.dup2(null_fd, 2)
            with open(os.devnull, "w", encoding="utf-8") as sink:
                previous_stderr = sys.stderr
                sys.stderr = sink
                try:
                    yield
                finally:
                    sys.stderr = previous_stderr
                    sys.stderr.flush()
        finally:
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            os.close(null_fd)


class Generator(Protocol):
    """Anything that can stream text for a chat. Lets tests inject a fake."""

    def stream(self, messages: list[dict[str, Any]], max_tokens: int) -> Iterator[str]: ...


@dataclass(frozen=True)
class ModelConfig:
    model_path: Path
    n_ctx: int = 8192
    n_gpu_layers: int = -1
    n_threads: int | None = None
    temperature: float = 0.7
    top_p: float = 0.9
    mmproj_path: Path | None = None


def _contains_image(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") in ("image_url", "input_image")
            for part in content
        ):
            return True
    return False


class ModelRuntime:
    """Loads a GGUF model once and streams text or image-aware chat completions."""

    def __init__(self, config: ModelConfig) -> None:
        from llama_cpp import Llama

        if not config.model_path.is_file():
            raise FileNotFoundError(f"model file not found: {config.model_path}")

        mmproj_path = config.mmproj_path
        if mmproj_path is None:
            candidates = sorted(config.model_path.parent.glob("mmproj-*.gguf"))
            if len(candidates) > 1:
                raise ValueError(
                    f"multiple vision projectors found beside {config.model_path.name}; "
                    "select one explicitly with ModelConfig.mmproj_path"
                )
            if candidates:
                mmproj_path = candidates[0]
        if mmproj_path is not None and not mmproj_path.is_file():
            raise FileNotFoundError(f"vision projector not found: {mmproj_path}")

        self._config = config
        self._lock = threading.Lock()
        kwargs: dict[str, Any] = {
            "model_path": str(config.model_path),
            "n_ctx": config.n_ctx,
            "n_gpu_layers": config.n_gpu_layers,
            "n_threads": config.n_threads,
            "verbose": False,
        }

        self.vision_enabled = mmproj_path is not None
        if mmproj_path is not None:
            try:
                from llama_cpp.llama_chat_format import MTMDChatHandler
            except (ImportError, ModuleNotFoundError) as exc:
                raise RuntimeError(
                    "A vision projector is installed, but this llama-cpp-python build "
                    "does not include MTMD vision support. Rebuild Platoon with "
                    "llama-cpp-python 0.3.38 or newer and MTMD enabled."
                ) from exc

            # IMPORTANT: mmproj_path is NOT a Llama() constructor argument in the
            # upstream Python API. It must be attached through the MTMD handler.
            kwargs["chat_handler"] = MTMDChatHandler(
                clip_model_path=str(mmproj_path),
                verbose=False,
            )

        self._llm = Llama(**kwargs)

    @property
    def n_gpu_layers(self) -> int:
        return self._config.n_gpu_layers

    def stream(self, messages: list[dict[str, Any]], max_tokens: int = 1024) -> Iterator[str]:
        """Yield text chunks. Image messages require a loaded MTMD projector."""
        if _contains_image(messages) and not self.vision_enabled:
            raise RuntimeError(
                "This model has no vision projector loaded. Install the matching "
                "mmproj GGUF and restart Platoon before sending images."
            )
        with self._lock:
            with _quiet_native_stderr():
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

    def complete(self, messages: list[dict[str, Any]], max_tokens: int = 1024) -> str:
        return "".join(self.stream(messages, max_tokens=max_tokens))
