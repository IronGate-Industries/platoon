"""Who controls the mouse and keyboard: Platoon or you.

Rules, as set by the user:
  - While Platoon has screen control, moving the mouse gives control back to you.
  - If you leave the mouse still for 15 seconds, control returns to Platoon.
  - Shift+Alt+R is the escape: it stops Platoon and gives you control.

Platoon's own mouse movements are ignored by the watcher, so they are not
mistaken for yours. The state machine is pure and takes its clock as a
parameter, so it can be tested without a screen.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import enum
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

IDLE_SECONDS = 15.0
ESCAPE_HOTKEY = "<shift>+<alt>+r"


class Owner(enum.Enum):
    USER = "you"
    AI = "Platoon"


class Control:
    def __init__(self, clock: Callable[[], float] = time.monotonic, idle_seconds: float = IDLE_SECONDS) -> None:
        self._clock = clock
        self._idle = idle_seconds
        self._lock = threading.Lock()
        self.owner = Owner.USER
        self.ai_enabled = False  # Platoon may take the mouse and keyboard
        self.stop_requested = False  # set by the escape key until the next run
        self._last_user_move = clock()
        self._control_requested = False
        self._ai_busy = False
        self._last_pos: tuple[int, int] | None = None

    # ---- lifecycle -------------------------------------------------------

    def enable_ai(self) -> None:
        with self._lock:
            self.ai_enabled = True
            self.stop_requested = False
            self.owner = Owner.USER
            self._last_user_move = self._clock()
            self._control_requested = False

    def request_control(self) -> None:
        """Request desktop control; wait only for the remaining user-idle interval."""
        with self._lock:
            if not self.ai_enabled or self.stop_requested:
                return
            self._control_requested = True
            if self._clock() - self._last_user_move >= self._idle:
                self.owner = Owner.AI
            else:
                self.owner = Owner.USER

    def disable_ai(self) -> None:
        with self._lock:
            self.ai_enabled = False
            self._control_requested = False
            self.owner = Owner.USER

    def escape(self) -> None:
        """Shift+Alt+R, or 'Take control' on the banner: stop Platoon and return control to you."""
        with self._lock:
            self.owner = Owner.USER
            self.ai_enabled = False
            self._control_requested = False
            self.stop_requested = True

    def wait_for_ai(self, timeout: float | None = None) -> bool:
        """Wait for the user-idle handoff instead of failing the first input."""
        # Use the real monotonic clock for the blocking timeout. The injected
        # state-machine clock may be frozen or synthetic in tests.
        wait_timeout = self._idle + 1.0 if timeout is None else max(0.0, timeout)
        deadline = time.monotonic() + wait_timeout
        while time.monotonic() <= deadline:
            self.tick()
            if self.may_act():
                return True
            with self._lock:
                if self.stop_requested or not self.ai_enabled:
                    return False
            time.sleep(0.1)
        return self.may_act()

    # ---- input events ----------------------------------------------------

    def user_moved(self) -> None:
        with self._lock:
            if self._ai_busy:
                return
            self._last_user_move = self._clock()
            if self.ai_enabled and self._control_requested:
                self.owner = Owner.USER

    def note_position(self, pos: tuple[int, int]) -> None:
        """Called by the watcher with the current mouse position."""
        with self._lock:
            if self._ai_busy:
                self._last_pos = pos
                return
            changed = self._last_pos is not None and pos != self._last_pos
            self._last_pos = pos
        if changed:
            self.user_moved()

    def tick(self) -> None:
        """Hand control back to Platoon after the idle period with no user movement."""
        with self._lock:
            if (
                self.ai_enabled
                and self._control_requested
                and self.owner is Owner.USER
                and self._clock() - self._last_user_move >= self._idle
            ):
                self.owner = Owner.AI

    @contextmanager
    def ai_action(self) -> Iterator[None]:
        """Wrap Platoon's own mouse or keyboard events so they are not read as yours."""
        with self._lock:
            self._ai_busy = True
        try:
            yield
        finally:
            with self._lock:
                self._ai_busy = False

    # ---- queries ---------------------------------------------------------

    def may_act(self) -> bool:
        with self._lock:
            return self.ai_enabled and self.owner is Owner.AI and not self.stop_requested

    @property
    def status(self) -> str:
        with self._lock:
            if self.stop_requested:
                return "stopped: you have control"
            if not self.ai_enabled:
                return "Platoon is not using the screen"
            if self.owner is Owner.AI:
                return "Platoon is in control. Move the mouse or press Shift+Alt+R to take over."
            return "You are in control. Platoon resumes after 15 seconds without mouse movement."


class Watcher:
    """Polls the mouse position and listens for the escape hotkey in background threads."""

    def __init__(self, control: Control, position: Callable[[], tuple[int, int]], interval: float = 0.1) -> None:
        self._control = control
        self._position = position
        self._interval = interval
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._hotkey = None

    def start(self) -> None:
        poller = threading.Thread(target=self._poll, daemon=True)
        poller.start()
        self._threads.append(poller)
        try:
            from pynput import keyboard

            self._hotkey = keyboard.GlobalHotKeys({"<shift>+<alt>+r": self._control.escape})
            self._hotkey.start()
        except Exception:
            self._hotkey = None  # pynput missing or no desktop: the banner button still works

    def stop(self) -> None:
        self._stop.set()
        if self._hotkey is not None:
            self._hotkey.stop()

    def _poll(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._control.note_position(self._position())
            except Exception:
                pass
            self._control.tick()
