"""Tests for screen control handoff, the escape key, and the screen tool gates.

No display, mouse or keyboard is used: the clock is fake and pynput is never
used. SPDX-License-Identifier: GPL-3.0-or-later
"""

import os
import sys
import time

import pytest

from platoon.control import Control, Owner
from platoon.permissions import Decision, Permissions, Tier
from platoon.rules import load_rules
from platoon.tools import ToolRunner


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PLATOON_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "keyring", None)
    return tmp_path / "home"


def make_control():
    clock = FakeClock()
    return Control(clock=clock), clock


def test_ai_has_control_after_enable_and_user_movement_takes_it():
    control, clock = make_control()
    control.enable_ai()
    assert control.owner is Owner.USER and not control.may_act()
    control.request_control()
    assert control.owner is Owner.AI and control.may_act()
    control.user_moved()
    assert control.owner is Owner.USER and not control.may_act()


def test_control_returns_to_ai_after_fifteen_idle_seconds():
    control, clock = make_control()
    control.enable_ai()
    control.request_control()
    control.user_moved()
    clock.now = 14.9
    control.tick()
    assert control.owner is Owner.USER
    clock.now = 15.0
    control.tick()
    assert control.owner is Owner.AI


def test_request_control_uses_remaining_idle_time():
    control, clock = make_control()
    control.enable_ai()
    control.user_moved()
    clock.now = 10.0
    control.request_control()
    assert control.owner is Owner.USER
    clock.now = 14.9
    control.tick()
    assert control.owner is Owner.USER
    clock.now = 15.0
    control.tick()
    assert control.owner is Owner.AI


def test_idle_handoff_is_not_active_until_desktop_control_is_requested():
    control, clock = make_control()
    control.enable_ai()
    control.user_moved()
    clock.now = 30.0
    control.tick()
    assert control.owner is Owner.USER
    control.request_control()
    control.tick()
    assert control.owner is Owner.AI


def test_user_movement_restarts_the_idle_count():
    control, clock = make_control()
    control.enable_ai()
    control.request_control()
    control.user_moved()
    clock.now = 10.0
    control.user_moved()  # still moving at 10 s
    clock.now = 20.0  # only 10 s since the last movement
    control.tick()
    assert control.owner is Owner.USER


def test_platform_own_movements_are_not_mistaken_for_the_user():
    control, clock = make_control()
    control.enable_ai()
    control.request_control()
    control.note_position((100, 100))
    with control.ai_action():
        control.note_position((400, 400))  # Platoon moved the mouse
    control.note_position((400, 400))  # no change since then
    assert control.owner is Owner.AI


def test_real_user_movement_is_detected():
    control, clock = make_control()
    control.enable_ai()
    control.request_control()
    control.note_position((100, 100))
    control.note_position((250, 90))  # outside any AI action
    assert control.owner is Owner.USER


def test_escape_stops_and_gives_control_to_user():
    control, clock = make_control()
    control.enable_ai()
    control.request_control()
    control.escape()
    assert control.owner is Owner.USER
    assert control.stop_requested
    assert not control.may_act()
    clock.now = 100.0
    control.tick()  # idle time does not hand control back after an escape
    assert control.owner is Owner.USER


def test_enable_ai_again_clears_the_stop():
    control, _ = make_control()
    control.escape()
    control.enable_ai()
    assert not control.may_act() and not control.stop_requested
    control.request_control()
    assert control.may_act()


def test_status_text_names_the_owner():
    control, _ = make_control()
    control.enable_ai()
    control.request_control()
    assert "Platoon is in control" in control.status
    control.user_moved()
    assert "You are in control" in control.status


def _runner(project, control, decision=Decision.ALLOW_ONCE):
    seen = []

    def approver(req):
        seen.append(req)
        return decision

    perms = Permissions(Tier.PROJECT, approver=approver)
    return ToolRunner(project, perms, load_rules(), control=control), seen


def test_screen_tools_refuse_when_user_has_control(tmp_path, monkeypatch):
    control, _ = make_control()
    control.enable_ai()
    control.user_moved()
    # This test verifies the denied handoff path without waiting 15 real seconds.
    monkeypatch.setattr(control, "wait_for_ai", lambda: False)
    tools, _ = _runner(tmp_path, control)
    assert "could not obtain desktop control" in tools.call("click", {"x": 1, "y": 2})


def test_wait_for_ai_returns_after_real_idle_period():
    control = Control(idle_seconds=0.15)
    control.enable_ai()
    control.user_moved()
    assert control.wait_for_ai(timeout=1.0)
    assert control.may_act()


def test_screen_tools_need_a_control_object(tmp_path):
    tools, _ = _runner(tmp_path, None)
    assert "not available in this session" in tools.call("screen_size", {})


def test_screen_tools_report_a_missing_mss(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mss", None)  # makes screen capture unavailable
    control, _ = make_control()
    control.enable_ai()
    tools, seen = _runner(tmp_path, control)
    result = tools.call("live_view", {})
    assert "could not capture the live screen" in result
    assert seen == []  # the screen tier is inside the project tier, so no prompt


def test_press_key_rejects_combinations_and_unlisted_keys(tmp_path):
    control, _ = make_control()
    control.enable_ai()
    tools, _ = _runner(tmp_path, control)
    assert "not allowed" in tools.call("press_key", {"key": "win+r"})
    assert "not allowed" in tools.call("press_key", {"key": "f4"})


def test_click_rejects_unknown_button(tmp_path):
    control, _ = make_control()
    control.enable_ai()
    tools, _ = _runner(tmp_path, control)
    assert "button must be" in tools.call("click", {"x": 1, "y": 1, "button": "turbo"})


def test_live_view_keeps_refreshing_frames_in_background(tmp_path, monkeypatch):
    control, _ = make_control()
    tools, _ = _runner(tmp_path, control)
    sequence = {"value": 0}

    def fake_capture():
        sequence["value"] += 1
        return f"frame-{sequence['value']}"

    monkeypatch.setattr(tools, "_capture_frame", fake_capture)
    tools.start_live_view(interval=0.01)
    try:
        time.sleep(0.06)
        with tools._live_lock:
            first = tools._live_seq
        time.sleep(0.06)
        with tools._live_lock:
            second = tools._live_seq
        assert first > 0
        assert second > first
        assert tools._live_frame == f"frame-{second}"
    finally:
        tools.stop_live_view()


def test_windows_type_text_uses_exact_clipboard_paste(tmp_path, monkeypatch):
    control, _ = make_control()
    control.enable_ai()
    control.request_control()
    tools, _ = _runner(tmp_path, control, decision=Decision.ALLOW_ONCE)
    events = []
    clipboard = []

    class FakeKey:
        ctrl = "CTRL"

    class FakeKeyboard:
        def press(self, key):
            events.append(("press", key))

        def release(self, key):
            events.append(("release", key))

        def type(self, text):
            pytest.fail("Windows must paste text instead of simulating every character")

    monkeypatch.setattr(ToolRunner, "_input_controllers", staticmethod(
        lambda: (object(), FakeKeyboard(), object(), FakeKey)
    ))
    monkeypatch.setattr(ToolRunner, "_set_windows_clipboard_text",
                        staticmethod(lambda value: clipboard.append(value)))
    monkeypatch.setattr(os, "name", "nt")
    tools._target_window_handle = 1234
    monkeypatch.setattr(ToolRunner, "_foreground_window_handle", staticmethod(lambda: 1234))
    source = 'public class Main {\\n    public static void main(String[] args) {\\n        System.out.println("Hello World");\\n    }\\n}\\n'
    result = tools.type_text(source)

    assert clipboard == [source]
    assert events == [
        ("press", "CTRL"), ("press", "v"), ("release", "v"), ("release", "CTRL")
    ]
    assert "pasted" in result
