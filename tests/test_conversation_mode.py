"""Conversation-mode regression tests for the CLI."""

from platoon.session import IO, Session


class Output:
    def __init__(self):
        self.parts = []

    def __call__(self, value):
        self.parts.append(value)

    @property
    def text(self):
        return "".join(self.parts)


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def complete(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        return "Hello! How can I help?"


def make_session():
    output = Output()
    session = Session(IO(write=output, ask=lambda _prompt: ""), loader=lambda _path: None)
    runtime = FakeRuntime()
    session.runtime = runtime
    return session, runtime, output


def test_greeting_is_conversation_not_agent_task():
    session, runtime, output = make_session()

    session.request("hello")

    assert len(runtime.calls) == 1
    messages, _ = runtime.calls[0]
    assert messages[-1] == {"role": "user", "content": "hello"}
    assert "Hello! How can I help?" in output.text
    assert "Thinking..." in output.text
    assert not session.control.ai_enabled


def test_information_question_is_conversation():
    assert not Session._needs_tools("What is a Python virtual environment?")
    assert not Session._needs_tools("Who are you?")
    assert not Session._needs_tools("hello")


def test_explicit_computer_actions_use_agent_tools():
    assert Session._needs_tools("Open Notepad and type hello")
    assert Session._needs_tools("Create a file named main.py")
    assert Session._needs_tools("Run the test suite")
