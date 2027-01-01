"""OS-agnostic helpers: paths and shell selection.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import platform
import shutil
from pathlib import Path


def is_windows() -> bool:
    return platform.system() == "Windows"


def shell_argv(command: str) -> list[str]:
    """Return argv that runs `command` in the native shell for this OS.

    Windows uses PowerShell; Linux and macOS use sh (bash if present).
    The command is passed as a single argument, never interpolated into
    a larger shell string by us.
    """
    if is_windows():
        exe = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        return [exe, "-NoProfile", "-NonInteractive", "-Command", command]
    exe = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
    return [exe, "-c", command]


def resolve_in_workspace(workspace: Path, relative: str) -> Path:
    """Resolve a model-supplied relative path inside `workspace`.

    Raises ValueError if the result escapes the workspace (including via
    symlinks or '..' segments). Uses pathlib so separators are correct on
    every platform.
    """
    root = workspace.resolve()
    target = (root / Path(relative)).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace: {relative!r}") from exc
    return target
