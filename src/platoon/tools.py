"""Tools the AI can call. Each one checks the permission tier and the rules first.

File and command tools work inside the project folder at the project tier.
Commands outside the rules' project allowlist, and anything beyond the project
folder, need the system tier. GitHub actions follow the rules: "allow", "ask"
or "deny" per kind.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import subprocess
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from platoon import github
from platoon.permissions import Denied, Permissions, Request, Tier
from platoon.platform_utils import resolve_in_workspace, shell_argv
from platoon.rules import Rules

MAX_OUTPUT = 4000
COMMAND_TIMEOUT = 120
MAX_LIST = 200


class ToolError(RuntimeError):
    pass


def _clip(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + "\n...[truncated]"


class ToolRunner:
    def __init__(self, workspace: Path, permissions: Permissions, rules: Rules) -> None:
        self.workspace = workspace.resolve()
        self.perm = permissions
        self.rules = rules
        self._table: dict[str, Callable[..., str]] = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "list_files": self.list_files,
            "run_command": self.run_command,
            "open_url": self.open_url,
            "github_issues": self.github_issues,
            "github_read_file": self.github_read_file,
            "github_push": self.github_push,
            "github_open_pr": self.github_open_pr,
            "github_merge": self.github_merge,
        }

    def call(self, name: str, args: dict[str, Any]) -> str:
        fn = self._table.get(name)
        if fn is None:
            return f"error: unknown tool {name!r}"
        try:
            return _clip(fn(**args))
        except Denied as exc:
            return f"denied: {exc}"
        except (ToolError, ValueError, OSError, TypeError, github.GitHubError) as exc:
            return f"error: {exc}"

    # ---- project files -------------------------------------------------

    def _project_path(self, path: str) -> Path:
        target = resolve_in_workspace(self.workspace, path)
        if self.rules.is_sensitive(target.name):
            raise ToolError(f"{target.name} is protected by the rules")
        return target

    def _rel(self, target: Path) -> str:
        return target.relative_to(self.workspace).as_posix() or "."

    def read_file(self, path: str) -> str:
        target = self._project_path(path)
        self.perm.require(Request("read_file", Tier.PROJECT, self._rel(target)))
        if not target.is_file():
            raise ToolError(f"{path} is not a file")
        return target.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str, content: str) -> str:
        target = self._project_path(path)
        self.perm.require(Request("write_file", Tier.PROJECT, self._rel(target)))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {self._rel(target)}"

    def list_files(self, path: str = ".") -> str:
        target = self._project_path(path)
        self.perm.require(Request("list_files", Tier.PROJECT, self._rel(target)))
        if not target.is_dir():
            raise ToolError(f"{path} is not a folder")
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries[:MAX_LIST]]
        if len(entries) > MAX_LIST:
            lines.append(f"...and {len(entries) - MAX_LIST} more")
        return "\n".join(lines) or "(empty)"

    # ---- commands and browser ----------------------------------------

    def run_command(self, command: str) -> str:
        if self.rules.is_blocked(command):
            raise ToolError("this command is blocked by the rules and cannot be run")
        tier = Tier.PROJECT if self.rules.project_safe(command, self.workspace) else Tier.SYSTEM
        self.perm.require(Request("run_command", tier, command))
        try:
            proc = subprocess.run(
                shell_argv(command), cwd=self.workspace, capture_output=True,
                text=True, timeout=COMMAND_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"command timed out after {COMMAND_TIMEOUT}s") from exc
        return f"exit {proc.returncode}\n{proc.stdout}{proc.stderr}".rstrip()

    def open_url(self, url: str) -> str:
        if not url.startswith(("https://", "http://")):
            raise ToolError("only http and https links can be opened")
        self.perm.require(Request("open_url", Tier.SYSTEM, url))
        webbrowser.open(url)
        return f"opened {url}"

    # ---- GitHub --------------------------------------------------------

    def _github_gate(self, kind: str, detail: str) -> None:
        mode = self.rules.github.get(kind, "ask")
        if mode == "deny":
            raise Denied(f"GitHub {kind.replace('_', ' ')} is turned off by the rules")
        if mode == "ask":
            self.perm.require(Request(f"github_{kind}", None, detail))

    def _github_context(self) -> tuple[str, str, str]:
        token = github.load_token()
        if not token:
            raise ToolError("not connected to GitHub. Type `github login` first")
        owner, repo = github.repo_from_workspace(self.workspace)
        return owner, repo, token

    def github_issues(self) -> str:
        self._github_gate("read", "list issues")
        owner, repo, token = self._github_context()
        issues = github.list_open_issues(owner, repo, token)
        if not issues:
            return "no open issues"
        return "\n".join(f"#{i['number']} {i['title']}" for i in issues)

    def github_read_file(self, path: str) -> str:
        self._github_gate("read", f"read {path}")
        owner, repo, token = self._github_context()
        return github.read_repo_file(owner, repo, path, token)

    def github_push(self, branch: str) -> str:
        self._github_gate("push", f"push branch {branch} to GitHub")
        _, _, token = self._github_context()
        return github.push_branch(self.workspace, branch, token)

    def github_open_pr(self, title: str, head: str, base: str = "main", body: str = "") -> str:
        self._github_gate("pull_request", f"open pull request '{title}' from {head} into {base}")
        owner, repo, token = self._github_context()
        pr = github.open_pull_request(owner, repo, token, title, head, base, body)
        return f"opened pull request #{pr.get('number')}: {pr.get('html_url', '')}"

    def github_merge(self, number: int) -> str:
        self._github_gate("merge", f"merge pull request #{number}")
        owner, repo, token = self._github_context()
        github.merge_pull_request(owner, repo, number, token)
        return f"merged pull request #{number}"
