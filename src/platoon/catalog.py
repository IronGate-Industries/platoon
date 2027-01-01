"""Catalog of downloadable open-weight multimodal GGUF models.

Each vision model includes its language weights and matching mmproj encoder.
Sizes are approximate and shown before a download starts.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

HF_BASE = "https://huggingface.co"


@dataclass(frozen=True)
class ModelFile:
    name: str
    size_bytes: int


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    repo: str
    files: tuple[ModelFile, ...]

    @property
    def size_gb(self) -> float:
        return sum(f.size_bytes for f in self.files) / 1e9

    @property
    def primary_file(self) -> str:
        """The first file is the language model passed to llama.cpp."""
        return self.files[0].name

    @property
    def mmproj_file(self) -> str | None:
        """Return the paired multimodal projector, if this is a vision model."""
        return next((f.name for f in self.files if f.name.startswith("mmproj-")), None)

    def url(self, filename: str, base: str = HF_BASE) -> str:
        return f"{base}/{self.repo}/resolve/main/{filename}"


# Official Qwen3-VL 8B Instruct GGUF. The Q4_K_M language model and Q8_0
# vision projector filenames and approximate sizes are listed by the publisher.
# Qwen3-VL is Apache-2.0 and supports visual GUI-agent tasks.
CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen3-vl-2b",
        label="Qwen3-VL 2B Instruct (Q4_K_M + Q8_0 vision)",
        repo="Qwen/Qwen3-VL-2B-Instruct-GGUF",
        files=(
            ModelFile("Qwen3VL-2B-Instruct-Q4_K_M.gguf", 1_110_000_000),
            ModelFile("mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", 445_000_000),
        ),
    ),
    ModelSpec(
        id="qwen3-vl-4b",
        label="Qwen3-VL 4B Instruct (Q4_K_M + Q8_0 vision)",
        repo="Qwen/Qwen3-VL-4B-Instruct-GGUF",
        files=(
            ModelFile("Qwen3VL-4B-Instruct-Q4_K_M.gguf", 2_500_000_000),
            ModelFile("mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf", 454_000_000),
        ),
    ),
    ModelSpec(
        id="qwen3-vl-8b",
        label="Qwen3-VL 8B Instruct (Q4_K_M + Q8_0 vision)",
        repo="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        files=(
            ModelFile("Qwen3VL-8B-Instruct-Q4_K_M.gguf", 5_030_000_000),
            ModelFile("mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf", 752_000_000),
        ),
    ),
)


def find_spec(query: str) -> ModelSpec | None:
    """Match by id or label, case-insensitively. Returns None if unknown."""
    q = query.strip().lower()
    for spec in CATALOG:
        if q in (spec.id, spec.label.lower()):
            return spec
    return None


def data_dir() -> Path:
    """Per-user data directory. PLATOON_HOME overrides it (used by tests)."""
    override = os.environ.get("PLATOON_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "platoon"


def models_dir() -> Path:
    return data_dir() / "models"


def model_dir(spec: ModelSpec) -> Path:
    """Each model lives in its own folder so paired files stay together."""
    return models_dir() / spec.id


def model_file(spec: ModelSpec) -> Path:
    return model_dir(spec) / spec.primary_file


def mmproj_file(spec: ModelSpec) -> Path | None:
    """Path to the matching vision projector, if the spec has one."""
    name = spec.mmproj_file
    return model_dir(spec) / name if name else None
