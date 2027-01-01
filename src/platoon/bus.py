"""Message bus between subagents. Every message passes through the Planner.

Agents never deliver messages to each other directly. `send_message`
calls land in a Planner-owned queue; the Planner decides what is relevant,
records decisions and open questions in the shared state, and injects
the result into the recipient's next turn.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from itertools import count

MAX_MESSAGES_PER_AGENT = 5  # circuit breaker against chatty agent loops


class BusError(RuntimeError):
    pass


@dataclass(frozen=True)
class Message:
    id: int
    sender: str
    to: str
    subject: str
    body: str


@dataclass
class MessageBus:
    """In-memory, Planner-mediated queue with a per-sender send budget."""

    agent_ids: set[str]
    max_messages_per_agent: int = MAX_MESSAGES_PER_AGENT
    _ids: count = field(default_factory=lambda: count(1))
    _pending: deque[Message] = field(default_factory=deque)
    _sent: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))

    def send(self, sender: str, to: str, subject: str, body: str) -> Message:
        if sender not in self.agent_ids:
            raise BusError(f"unknown sender {sender!r}")
        if to not in self.agent_ids and to != "planner":
            raise BusError(f"unknown recipient {to!r}")
        if self._sent[sender] >= self.max_messages_per_agent:
            raise BusError(
                f"{sender} exceeded max_messages_per_agent={self.max_messages_per_agent}"
            )
        self._sent[sender] += 1
        msg = Message(next(self._ids), sender, to, subject, body)
        self._pending.append(msg)
        return msg

    def drain(self) -> list[Message]:
        """Planner takes everything queued so far, in arrival order."""
        out = list(self._pending)
        self._pending.clear()
        return out

    def remaining_budget(self, agent: str) -> int:
        return max(0, self.max_messages_per_agent - self._sent[agent])
