"""Compact shared scratchpad persisted as `.team-state.json`.

Tracks decisions, file locks and open questions. The Planner is the only
writer, so no cross-process locking is needed in Stage 1.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

STATE_FILENAME = ".team-state.json"


@dataclass
class TeamState:
    task: str = ""
    decisions: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    # relative POSIX-style path -> owning agent id
    file_locks: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, workspace: Path) -> TeamState:
        path = workspace / STATE_FILENAME
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)

    def save(self, workspace: Path) -> Path:
        """Write atomically: temp file in the same directory, then replace."""
        path = workspace / STATE_FILENAME
        fd, tmp = tempfile.mkstemp(dir=workspace, prefix=".team-state.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(asdict(self), fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return path
