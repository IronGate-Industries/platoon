"""Real desktop pointer actions use screenshot-relative coordinates."""

from platoon.control import Control
from platoon.permissions import Permissions, Tier
from platoon.rules import load_rules
from platoon.tools import ToolRunner


class FakeMouse:
    def __init__(self):
        self.position = (0, 0)
        self.events = []

    def press(self, button):
        self.events.append(("press", button))

    def release(self, button):
        self.events.append(("release", button))


class FakeButtons:
    left = "left"
    right = "right"
    middle = "middle"


def make_runner(tmp_path, monkeypatch):
    control = Control()
    control.enable_ai()
    control.request_control()
    mouse = FakeMouse()
    monkeypatch.setattr(
        ToolRunner,
        "_input_controllers",
        staticmethod(lambda: (mouse, object(), FakeButtons, object())),
    )
    rules = load_rules(tmp_path / "rules.json")
    runner = ToolRunner(
        tmp_path,
        Permissions(Tier.SCREEN, approver=lambda request: None),
        rules,
        control=control,
    )
    runner._screen_origin = (10, 20)
    runner._screenshot_scale = (2.0, 2.0)
    return runner, mouse


def test_move_mouse_moves_real_pointer_using_screenshot_coordinates(tmp_path, monkeypatch):
    runner, mouse = make_runner(tmp_path, monkeypatch)
    result = runner.move_mouse(3, 4)
    assert mouse.position == (16, 28)
    assert "moved mouse" in result


def test_drag_presses_moves_and_releases_mouse(tmp_path, monkeypatch):
    runner, mouse = make_runner(tmp_path, monkeypatch)
    result = runner.drag(3, 4, 5, 6)
    assert mouse.position == (20, 32)
    assert mouse.events == [("press", "left"), ("release", "left")]
    assert "dragged" in result
