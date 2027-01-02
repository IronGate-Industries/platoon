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


def test_session_routes_activity_events_to_cli_output(tmp_path):
    from platoon.session import IO, Session

    output = []
    session = Session(
        IO(write=output.append, ask=lambda prompt: ""),
        loader=lambda path: None,
        workspace=tmp_path,
    )

    session._activity_event({
        "event": "model_finished",
        "step": 2,
        "duration": 1.25,
        "response_kind": "tool",
        "requested_tool": "find_window",
    })
    session._activity_event({
        "event": "tool_finished",
        "step": 2,
        "tool": "find_window",
        "status": "completed",
        "duration": 0.1,
        "result": "FOUND_FOCUSED",
    })

    rendered = "".join(output)
    assert "[2] Model selected tool: find_window (1.2s)" in rendered
    assert "[2] find_window completed in 0.1s" in rendered
    assert "Result: FOUND_FOCUSED" in rendered
