from pathlib import Path

from platoon.agent import run_agent


class FakeTools:
    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        return "completed: test output"


def test_agent_reports_model_and_tool_activity_without_typed_content():
    tools = FakeTools()
    events = []
    replies = iter([
        '{"tool": "type_text", "args": {"text": "private text", "target": "editor"}}',
        "DONE: Finished the task.",
    ])

    result = run_agent(
        "Complete a small task",
        lambda messages: next(replies),
        tools,
        Path("."),
        lambda message: None,
        on_activity=events.append,
    )

    assert result == "Finished the task."
    assert [event["event"] for event in events] == [
        "task_started",
        "model_started",
        "model_finished",
        "tool_started",
        "tool_finished",
        "model_started",
        "model_finished",
        "task_completed",
    ]
    tool_started = next(event for event in events if event["event"] == "tool_started")
    assert tool_started["args"]["text"] == "[12 characters]"
    assert tools.calls == [("type_text", {"text": "private text", "target": "editor"})]


def test_activity_observer_failure_does_not_interrupt_agent():
    tools = FakeTools()

    def broken_observer(event):
        raise RuntimeError("display disconnected")

    replies = iter(["DONE: Still completed."])
    result = run_agent(
        "Complete a small task",
        lambda messages: next(replies),
        tools,
        Path("."),
        lambda message: None,
        on_activity=broken_observer,
    )

    assert result == "Still completed."
    assert tools.calls == []
