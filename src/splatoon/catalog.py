"""Catalog of downloadable open-weight Qwen GGUF models, and local storage paths.

Sizes are approximate and shown to the user before a download starts.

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
    size_bytes: int  # approximate, for display only


@dataclass(frozen=True)
class ModelSpec:
    id: str  # short name typed after `switch`, e.g. "qwen2.5-coder-7b"
    label: str  # human-readable name shown in the numbered list
    repo: str  # Hugging Face repo id, "owner/name"
    files: tuple[ModelFile, ...]  # split models list every part, in order

    @property
    def size_gb(self) -> float:
        return sum(f.size_bytes for f in self.files) / 1e9

    @property
    def primary_file(self) -> str:
        """The file to pass to llama.cpp. For split models it is part 1;
        llama.cpp loads the remaining parts from the same directory."""
        return self.files[0].name

    def url(self, filename: str, base: str = HF_BASE) -> str:
        return f"{base}/{self.repo}/resolve/main/{filename}"


# Every entry is an official Qwen GGUF repo. Filenames for the first three
# were checked against the Hugging Face file listings. The Qwen3 entries
# follow the same naming as Qwen/Qwen3-14B-GGUF, but their exact filenames
# were not checked; a 404 on download reports the problem instead of failing silently.
CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen2.5-coder-1.5b",
        label="Qwen2.5-Coder 1.5B (Q4_K_M)",
        repo="Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        files=(ModelFile("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", 1_120_000_000),),
    ),
    ModelSpec(
        id="qwen2.5-coder-3b",
        label="Qwen2.5-Coder 3B (Q4_K_M)",
        repo="Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        files=(ModelFile("qwen2.5-coder-3b-instruct-q4_k_m.gguf", 2_100_000_000),),
    ),
    ModelSpec(
        id="qwen2.5-coder-7b",
        label="Qwen2.5-Coder 7B (Q4_K_M)",
        repo="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        files=(
            ModelFile("qwen2.5-coder-7b-instruct-q4_k_m-00001-of-00002.gguf", 3_990_000_000),
            ModelFile("qwen2.5-coder-7b-instruct-q4_k_m-00002-of-00002.gguf", 690_000_000),
        ),
    ),
    ModelSpec(
        id="qwen3-4b",
        label="Qwen3 4B (Q4_K_M)",
        repo="Qwen/Qwen3-4B-GGUF",
        files=(ModelFile("Qwen3-4B-Q4_K_M.gguf", 2_500_000_000),),
    ),
    ModelSpec(
        id="qwen3-8b",
        label="Qwen3 8B (Q4_K_M)",
        repo="Qwen/Qwen3-8B-GGUF",
        files=(ModelFile("Qwen3-8B-Q4_K_M.gguf", 5_030_000_000),),
    ),
    ModelSpec(
        id="qwen3-14b",
        label="Qwen3 14B (Q4_K_M)",
        repo="Qwen/Qwen3-14B-GGUF",
        files=(ModelFile("Qwen3-14B-Q4_K_M.gguf", 9_001_752_960),),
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
    """Per-user data directory. SPLATOON_HOME overrides it (used by tests)."""
    override = os.environ.get("SPLATOON_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "splatoon"


def models_dir() -> Path:
    return data_dir() / "models"


def model_dir(spec: ModelSpec) -> Path:
    """Each model lives in its own folder so split parts stay together."""
    return models_dir() / spec.id


def model_file(spec: ModelSpec) -> Path:
    return model_dir(spec) / spec.primary_file
