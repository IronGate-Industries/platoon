"""Tests for deterministic, permission-gated desktop actions."""

import os
import subprocess

import pytest

from platoon.permissions import Decision, Permissions, Tier
from platoon.rules import load_rules
from platoon.tools import ToolRunner


@pytest.fixture
def tools(tmp_path):
    runner = ToolRunner(
        tmp_path,
        Permissions(Tier.SYSTEM, approver=lambda _request: Decision.DENY),
        load_rules(),
    )
    # Isolate these unit tests from desktop permissions and real input devices.
    runner._screen_gate = lambda *_args: None
    return runner


def test_launch_app_uses_a_fixed_allowlist_and_direct_process_launch(tools, monkeypatch):
    calls = []

    class Process:
        pid = 2468

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: calls.append((argv, kwargs)) or Process())

    result = tools.launch_app("  Notepad  ")
    assert result == "launched notepad (process 2468)"
    assert calls == [(["notepad.exe"], {"close_fds": True})]


def test_launch_app_rejects_arbitrary_commands_before_launch(tools, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("must not launch"))
    with pytest.raises(Exception, match="unsupported app"):
        tools.launch_app("notepad & del important.txt")


def test_desktop_batch_runs_actions_in_order(tools):
    seen = []
    tools._table["launch_app"] = lambda app: seen.append(("launch_app", app)) or "launched"
    tools._table["wait_for_window"] = lambda title, timeout=5.0: seen.append(("wait_for_window", title)) or "FOUND_FOCUSED: Notepad"
    tools._table["type_text"] = lambda text: seen.append(("type_text", text)) or f"pasted {len(text)}"

    result = tools.desktop_batch([
        {"tool": "launch_app", "args": {"app": "notepad"}},
        {"tool": "wait_for_window", "args": {"title": "Notepad"}},
        {"tool": "type_text", "args": {"text": "hello"}},
    ])
    assert [item[0] for item in seen] == ["launch_app", "wait_for_window", "type_text"]
    assert "3. type_text: pasted 5" in result


def test_desktop_batch_stops_if_window_does_not_appear(tools):
    seen = []
    tools._table["launch_app"] = lambda app: "launched"
    tools._table["wait_for_window"] = lambda title, timeout=5.0: "NOT_OPEN"
    tools._table["type_text"] = lambda text: seen.append(text) or "pasted"

    result = tools.desktop_batch([
        {"tool": "launch_app", "args": {"app": "notepad"}},
        {"tool": "wait_for_window", "args": {"title": "Notepad"}},
        {"tool": "type_text", "args": {"text": "must not be typed"}},
    ])
    assert "batch stopped after action 2" in result
    assert seen == []


def test_desktop_batch_rejects_shell_or_project_tools(tools):
    with pytest.raises(Exception, match="unsupported tool"):
        tools.desktop_batch([{"tool": "run_command", "args": {"command": "echo unsafe"}}])


def test_desktop_batch_checks_user_stop_between_actions(tools):
    class Stopped:
        stop_requested = True

    tools.control = Stopped()
    tools._table["type_text"] = lambda text: pytest.fail("must not type after user stop")
    result = tools.desktop_batch([{"tool": "type_text", "args": {"text": "hello"}}])
    assert "stopped before action 1" in result


def test_type_text_refuses_to_paste_without_a_verified_target_window(tools, monkeypatch):
    tools._input_controllers = lambda: (None, object(), None, object())
    monkeypatch.setattr(os, "name", "nt")
    tools._set_windows_clipboard_text = lambda _text: pytest.fail("clipboard must not be touched")
    with pytest.raises(Exception, match="no verified target window"):
        tools.type_text("public class Main {}")


def test_type_text_refuses_to_paste_if_target_loses_focus(tools, monkeypatch):
    tools._target_window_handle = 123
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(ToolRunner, "_foreground_window_handle", staticmethod(lambda: 456))
    tools._input_controllers = lambda: (None, object(), None, object())
    tools._set_windows_clipboard_text = lambda _text: pytest.fail("clipboard must not be touched")
    with pytest.raises(Exception, match="no longer focused"):
        tools.type_text("public class Main {}")
    assert tools._target_window_handle is None


def test_type_text_checks_focus_again_before_pasting(tools, monkeypatch):
    tools._target_window_handle = 123
    monkeypatch.setattr(os, "name", "nt")
    focus_checks = iter([123, 456])
    monkeypatch.setattr(ToolRunner, "_foreground_window_handle", staticmethod(lambda: next(focus_checks)))
    clipboard = []
    tools._set_windows_clipboard_text = lambda value: clipboard.append(value)
    pressed = []
    class Keyboard:
        def press(self, key): pressed.append(("press", key))
        def release(self, key): pressed.append(("release", key))
    class Special:
        ctrl = "ctrl"
    tools._input_controllers = lambda: (None, Keyboard(), None, Special())
    class Control:
        class Action:
            def __enter__(self): pass
            def __exit__(self, *_args): pass
        def ai_action(self): return self.Action()
    tools.control = Control()
    with pytest.raises(Exception, match="no longer focused"):
        tools.type_text("public class Main {}")
    assert clipboard == ["public class Main {}"]
    assert pressed == []
