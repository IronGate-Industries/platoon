"""Editable rules, stored as rules.json in the Platoon data folder.

Rules decide three things:
  - which commands run inside the project folder without asking (project tier)
  - which commands are never allowed, whatever the user approves
  - how each kind of GitHub action is handled: "allow", "ask" or "deny"

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from platoon.catalog import data_dir

DEFAULT_RULES: dict = {
    "granted_tier": 2,
    "project_commands": [
        "git", "python", "python3", "py", "pip", "pytest", "ls", "dir", "cat", "type",
        "echo", "rg", "grep", "findstr",
    ],
    "blocked_patterns": [
        r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+/",
        r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r?\s+/",
        r"\bdel\s+/[sfq]",
        r"\brd\s+/s",
        r"\bformat\s+[a-zA-Z]:",
        r"\bshutdown\b",
        r"\bmkfs\b",
        r"\bdd\s+if=",
        r"\breg\s+delete\b",
        r"Remove-Item\b.*-Recurse",
        r"(curl|wget)\b.*\|\s*(sh|bash|powershell|iex)",
    ],
    "sensitive_names": [".env", "id_rsa", "id_ed25519", "github_token", "config.json"],
    "github": {"read": "allow", "push": "ask", "pull_request": "ask", "merge": "ask"},
}

_SHELL_CHAINING = re.compile(r"[;&|<>`]|\$\(")


def rules_path() -> Path:
    return data_dir() / "rules.json"


@dataclass
class Rules:
    granted_tier: int = 2
    project_commands: set[str] = field(default_factory=set)
    blocked: list[re.Pattern] = field(default_factory=list)
    sensitive_names: set[str] = field(default_factory=set)
    github: dict[str, str] = field(default_factory=dict)

    def is_blocked(self, command: str) -> bool:
        return any(p.search(command) for p in self.blocked)

    def is_sensitive(self, name: str) -> bool:
        lowered = name.lower()
        return any(lowered == s or (s.endswith("*") and lowered.startswith(s[:-1])) for s in self.sensitive_names) or lowered.startswith(".env")

    def project_safe(self, command: str, workspace: Path) -> bool:
        """True if the command can run at the project tier: a known command,
        no shell chaining, and no path that points outside the project folder."""
        stripped = command.strip()
        if not stripped or _SHELL_CHAINING.search(stripped):
            return False
        first = stripped.split()[0].lower()
        if first.endswith((".exe", ".cmd", ".bat")):
            first = first.rsplit(".", 1)[0]
        if first not in self.project_commands:
            return False
        for token in stripped.split()[1:]:
            if token.startswith(("/", "\\")) or re.match(r"^[a-zA-Z]:", token) or ".." in token:
                return False
        return True


def _merged(loaded: dict) -> dict:
    merged = dict(DEFAULT_RULES)
    merged.update({k: v for k, v in loaded.items() if k in DEFAULT_RULES})
    merged["github"] = {**DEFAULT_RULES["github"], **loaded.get("github", {})}
    return merged


def load_rules(path: Path | None = None) -> Rules:
    """Read rules.json. If it does not exist, write the defaults so the user can edit them."""
    path = path or rules_path()
    if path.is_file():
        try:
            data = _merged(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            data = dict(DEFAULT_RULES)  # a broken file falls back to the defaults
    else:
        data = dict(DEFAULT_RULES)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULT_RULES, indent=2) + "\n", encoding="utf-8")
    return Rules(
        granted_tier=int(data["granted_tier"]),
        project_commands={c.lower() for c in data["project_commands"]},
        blocked=[re.compile(p, re.IGNORECASE) for p in data["blocked_patterns"]],
        sensitive_names={s.lower() for s in data["sensitive_names"]},
        github=dict(data["github"]),
    )
