"""Tiered permissions: what the AI may do on its own, and when it must ask first.

A higher tier includes the lower ones:
  1 SCREEN   the screen, mouse and keyboard
  2 PROJECT  files and commands inside the project folder
  3 SYSTEM   files and commands anywhere, the browser, other apps
  4 FULL     everything (the user can take control back; see control.py)

Actions outside the granted tier need a decision from the user, with three
choices: allow for this session, allow once, or deny. Rule-governed actions
(GitHub pushes and merges) have no tier; they always ask unless the rules
allow them or the user has allowed them for this session.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass


class Tier(enum.IntEnum):
    SCREEN = 1
    PROJECT = 2
    SYSTEM = 3
    FULL = 4

    @property
    def label(self) -> str:
        return {
            1: "screen, mouse and keyboard",
            2: "files and commands in the project folder",
            3: "files, commands, browser and other apps anywhere",
            4: "full control",
        }[int(self)]


class Decision(enum.Enum):
    ALLOW_SESSION = "allow for this session"
    ALLOW_ONCE = "allow once"
    DENY = "deny"


@dataclass(frozen=True)
class Request:
    action: str  # e.g. "run_command", "github_push"
    tier: Tier | None  # None for rule-governed actions
    detail: str  # what the user is approving, shown in the prompt


class Denied(PermissionError):
    """The user denied the request, or the rules forbid it."""


Approver = Callable[[Request], Decision]


class Permissions:
    def __init__(self, granted: Tier, approver: Approver) -> None:
        self.granted = Tier(granted)
        self._approver = approver
        self._session: set[str] = set()

    @staticmethod
    def _key(req: Request) -> str:
        # Session grants are per kind of action and tier, so allowing one system
        # command allows that kind of action, and the prompt always shows the detail.
        tier = int(req.tier) if req.tier is not None else "rule"
        return f"{req.action}:{tier}"

    def allowed_without_asking(self, req: Request) -> bool:
        if self._key(req) in self._session:
            return True
        return req.tier is not None and req.tier <= self.granted

    def require(self, req: Request) -> None:
        """Return if the action may proceed. Ask the user if needed. Raise Denied otherwise."""
        if self.allowed_without_asking(req):
            return
        decision = self._approver(req)
        if decision is Decision.ALLOW_SESSION:
            self._session.add(self._key(req))
            return
        if decision is Decision.ALLOW_ONCE:
            return
        raise Denied(f"{req.action} was denied")

    @property
    def session_grants(self) -> list[str]:
        return sorted(self._session)
