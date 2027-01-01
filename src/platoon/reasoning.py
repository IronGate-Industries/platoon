"""Reasoning amount: how much the model may write per reply.

The level caps the reply length in tokens. For Qwen3 models it also turns
thinking on or off with the `/think` and `/no_think` switches. Thinking
uses the same token budget as the answer, so a low level gives short,
direct replies.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

LEVELS: dict[str, int] = {"low": 256, "medium": 1024, "high": 4096}
DEFAULT_LEVEL = "medium"


def is_valid_level(level: str) -> bool:
    return level in LEVELS


def max_tokens(level: str) -> int:
    return LEVELS[level]


def thinking_directive(model_id: str, level: str) -> str:
    """Suffix for the last user message. Only Qwen3 understands these switches."""
    if not model_id.startswith("qwen3"):
        return ""
    return " /no_think" if level == "low" else " /think"
