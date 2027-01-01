"""Tests for the Planner and message bus. No model or GPU required.

SPDX-License-Identifier: GPL-3.0-or-later
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from splatoon.bus import BusError, MessageBus
from splatoon.planner import PlanError, Planner, parse_plan
from splatoon.platform_utils import resolve_in_workspace
from splatoon.state import STATE_FILENAME, TeamState


class FakeGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def stream(self, messages, max_tokens) -> Iterator[str]:
        yield self.reply


PLAN_JSON = json.dumps(
    {
        "subtasks": [
            {"agent": "agent-1", "role": "auth", "files": ["src/auth.py"], "instructions": "x"},
            {"agent": "agent-2", "role": "tests", "files": ["tests/test_auth.py"], "instructions": "y"},
        ]
    }
)


def test_parse_plan_accepts_prose_wrapped_json():
    plan = parse_plan("Sure!\n" + PLAN_JSON + "\nDone.", 2)
    assert [s.agent for s in plan] == ["agent-1", "agent-2"]


def test_parse_plan_rejects_wrong_count():
    with pytest.raises(PlanError):
        parse_plan(PLAN_JSON, 3)


def test_parse_plan_rejects_overlapping_files():
    bad = json.dumps(
        {
            "subtasks": [
                {"agent": "a", "files": ["x.py"]},
                {"agent": "b", "files": ["x.py"]},
            ]
        }
    )
    with pytest.raises(PlanError, match="assigned to both"):
        parse_plan(bad, 2)


def test_bus_enforces_send_budget():
    bus = MessageBus(agent_ids={"a", "b"}, max_messages_per_agent=5)
    for _ in range(5):
        bus.send("a", "b", "hi", "body")
    with pytest.raises(BusError, match="max_messages_per_agent"):
        bus.send("a", "b", "one more", "body")
    assert bus.remaining_budget("a") == 0


def test_bus_rejects_unknown_endpoints():
    bus = MessageBus(agent_ids={"a"})
    with pytest.raises(BusError):
        bus.send("a", "ghost", "s", "b")
    with pytest.raises(BusError):
        bus.send("ghost", "a", "s", "b")


def test_bus_allows_messages_to_planner():
    bus = MessageBus(agent_ids={"a"})
    msg = bus.send("a", "planner", "question", "which schema?")
    assert bus.drain() == [msg]


def test_run_team_routes_messages_and_terminates(tmp_path: Path):
    planner = Planner(FakeGenerator(PLAN_JSON), tmp_path, max_rounds=5)
    received: dict[str, list[str]] = {"agent-1": [], "agent-2": []}
    spoke: set[str] = set()

    def turn(sub, inbox):
        received[sub.agent].extend(m.subject for m in inbox)
        if sub.agent in spoke:
            return []  # each scripted agent speaks once, then goes quiet
        spoke.add(sub.agent)
        if sub.agent == "agent-1":
            return [("agent-2", "iface", "login(user) -> token")]
        return [("planner", "question", "token format?")]

    state = planner.run_team("add login", 2, turn)

    assert received["agent-2"] == ["iface"]  # routed through the Planner
    assert state.file_locks == {"src/auth.py": "agent-1", "tests/test_auth.py": "agent-2"}
    assert "agent-2: question" in state.open_questions  # Planner recorded it
    saved = json.loads((tmp_path / STATE_FILENAME).read_text())
    assert saved["task"] == "add login"


def test_run_team_respects_send_budget(tmp_path: Path):
    planner = Planner(FakeGenerator(PLAN_JSON), tmp_path, max_rounds=10)

    def chatty(sub, inbox):
        return [("agent-2" if sub.agent == "agent-1" else "agent-1", "ping", "x")]

    state = planner.run_team("loop", 2, chatty)
    assert any("max_messages_per_agent" in q for q in state.open_questions)


def test_state_roundtrip(tmp_path: Path):
    s = TeamState(task="t", decisions=["use JWT"], file_locks={"a.py": "agent-1"})
    s.save(tmp_path)
    assert TeamState.load(tmp_path) == s


def test_resolve_in_workspace_blocks_escape(tmp_path: Path):
    inside = resolve_in_workspace(tmp_path, "src/app.py")
    assert inside == (tmp_path / "src" / "app.py").resolve()
    with pytest.raises(ValueError):
        resolve_in_workspace(tmp_path, "../outside.txt")
