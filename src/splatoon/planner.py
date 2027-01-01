"""The Qwen Planner: splits a task into subtasks and routes team messages.

Stage 1 scope: plan generation, the message-bus loop, and state updates.
Subagent tool execution (read_file, write_file, run_command) arrives in
Stage 2; the loop here takes agent turns through a callable so the routing
logic can be tested without a model.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from splatoon.bus import BusError, Message, MessageBus
from splatoon.model import Generator
from splatoon.state import TeamState

PLANNER_SYSTEM = (
    "You are the Planner for a team of coding agents. Split the user's task "
    "into exactly {n} subtasks with distinct roles and disjoint file boundaries. "
    'Reply with JSON only, shaped like {{"subtasks": [{{"agent": "agent-1", '
    '"role": "...", "files": ["relative/path.py"], "instructions": "..."}}]}}.'
)


@dataclass(frozen=True)
class Subtask:
    agent: str
    role: str
    files: tuple[str, ...]
    instructions: str


class PlanError(ValueError):
    pass


def parse_plan(raw: str, n: int) -> list[Subtask]:
    """Extract and validate the Planner's JSON. Tolerates prose around it."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise PlanError("planner reply contained no JSON object")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise PlanError(f"planner reply was not valid JSON: {exc}") from exc

    items = data.get("subtasks")
    if not isinstance(items, list) or len(items) != n:
        raise PlanError(f"planner must return exactly {n} subtasks")

    seen_files: dict[str, str] = {}
    plan: list[Subtask] = []
    for item in items:
        files = tuple(str(f) for f in item.get("files", []))
        for f in files:
            if f in seen_files:
                raise PlanError(f"file {f!r} assigned to both {seen_files[f]} and {item['agent']}")
            seen_files[f] = item["agent"]
        plan.append(
            Subtask(
                agent=str(item["agent"]),
                role=str(item.get("role", "")),
                files=files,
                instructions=str(item.get("instructions", "")),
            )
        )
    return plan


# An agent turn takes the agent's inbox and returns the agent's outbound
# messages as (to, subject, body) tuples. Stage 2 implements this with the
# model plus tool calls; tests provide a scripted version.
AgentTurn = Callable[[Subtask, list[Message]], list[tuple[str, str, str]]]


class Planner:
    def __init__(self, generator: Generator, workspace: Path, max_rounds: int = 20) -> None:
        self._gen = generator
        self._workspace = workspace
        self._max_rounds = max_rounds

    def plan(self, task: str, n: int) -> list[Subtask]:
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM.format(n=n)},
            {"role": "user", "content": task},
        ]
        raw = "".join(self._gen.stream(messages, max_tokens=2048))
        return parse_plan(raw, n)

    def run_team(
        self,
        task: str,
        n: int,
        agent_turn: AgentTurn,
        plan: list[Subtask] | None = None,
    ) -> TeamState:
        """Plan (unless a plan is supplied), then loop: run each agent's turn,
        route its messages through the Planner, and deliver filtered updates
        on the next round."""
        if plan is None:
            plan = self.plan(task, n)
        state = TeamState(task=task)
        for sub in plan:
            for f in sub.files:
                state.file_locks[f] = sub.agent
        state.save(self._workspace)

        bus = MessageBus(agent_ids={s.agent for s in plan})
        inboxes: dict[str, list[Message]] = {s.agent: [] for s in plan}

        for _ in range(self._max_rounds):
            for sub in plan:
                for to, subject, body in agent_turn(sub, inboxes[sub.agent]):
                    try:
                        bus.send(sub.agent, to, subject, body)
                    except BusError as exc:
                        state.open_questions.append(f"[bus] {exc}")

            inboxes = {s.agent: [] for s in plan}
            routed = self._route(bus.drain(), state)
            for msg in routed:
                inboxes[msg.to].append(msg)

            state.save(self._workspace)
            if not any(inboxes.values()):
                break
        return state

    def _route(self, messages: list[Message], state: TeamState) -> list[Message]:
        """Planner relevance filter. Stage 1 forwards everything addressed to
        an agent and records the rest as decisions or open questions.
        Stage 2 asks the model to judge relevance and resolve questions."""
        forwarded: list[Message] = []
        for msg in messages:
            if msg.to == "planner":
                state.open_questions.append(f"{msg.sender}: {msg.subject}")
                continue
            forwarded.append(msg)
        return forwarded
