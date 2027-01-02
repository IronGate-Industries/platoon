"""Tools the AI can call. Each one checks the permission tier and the rules first.

File and command tools work inside the project folder at the project tier.
Commands outside the rules' project allowlist, and anything beyond the project
folder, need the system tier. GitHub actions follow the rules: "allow", "ask"
or "deny" per kind.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import base64
import subprocess
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from platoon import github
from platoon.control import Control
from platoon.permissions import Denied, Permissions, Request, Tier
from platoon.platform_utils import resolve_in_workspace, shell_argv
from platoon.rules import Rules

MAX_OUTPUT = 4000
COMMAND_TIMEOUT = 120
MAX_LIST = 200


class ToolError(RuntimeError):
    pass


def _clip(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + "\n...[truncated]"


class ToolRunner:
    def __init__(self, workspace: Path, permissions: Permissions, rules: Rules, control: Control | None = None) -> None:
        self.workspace = workspace.resolve()
        self.perm = permissions
        self.rules = rules
        self.control = control
        self._screenshot_scale = (1.0, 1.0)
        self._requested_screen_control = False
        # A typing target is established only by a successfully focused window.
        self._target_window_handle: int | None = None
        self._live_stop = threading.Event()
        self._live_thread = None
        self._live_lock = threading.Lock()
        self._live_frame = None
        self._live_seq = 0
        self._table: dict[str, Callable[..., str]] = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "list_files": self.list_files,
            "run_command": self.run_command,
            "open_url": self.open_url,
            "live_view": self.live_view,
            "find_window": self.find_window,
            "launch_app": self.launch_app,
            "wait_for_window": self.wait_for_window,
            "desktop_batch": self.desktop_batch,
            "screen_size": self.screen_size,
            "click": self.click,
            "move_mouse": self.move_mouse,
            "drag": self.drag,
            "type_text": self.type_text,
            "press_key": self.press_key,
            "hotkey": self.hotkey,
            "scroll": self.scroll,
            "github_issues": self.github_issues,
            "github_read_file": self.github_read_file,
            "github_push": self.github_push,
            "github_open_pr": self.github_open_pr,
            "github_merge": self.github_merge,
        }

    def call(self, name: str, args: dict[str, Any]) -> str:
        fn = self._table.get(name)
        if fn is None:
            return f"error: unknown tool {name!r}"
        try:
            result = fn(**args)
            # Preserve image payloads; clipping base64 would corrupt them.
            return result if name == "live_view" else _clip(result)
        except Denied as exc:
            return f"denied: {exc}"
        except (ToolError, ValueError, OSError, TypeError, github.GitHubError) as exc:
            return f"error: {exc}"

    # ---- project files -------------------------------------------------

    def _project_path(self, path: str) -> Path:
        target = resolve_in_workspace(self.workspace, path)
        if self.rules.is_sensitive(target.name):
            raise ToolError(f"{target.name} is protected by the rules")
        return target

    def _rel(self, target: Path) -> str:
        return target.relative_to(self.workspace).as_posix() or "."

    def read_file(self, path: str) -> str:
        target = self._project_path(path)
        self.perm.require(Request("read_file", Tier.PROJECT, self._rel(target)))
        if not target.is_file():
            raise ToolError(f"{path} is not a file")
        return target.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str, content: str) -> str:
        target = self._project_path(path)
        self.perm.require(Request("write_file", Tier.PROJECT, self._rel(target)))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {self._rel(target)}"

    def list_files(self, path: str = ".") -> str:
        target = self._project_path(path)
        self.perm.require(Request("list_files", Tier.PROJECT, self._rel(target)))
        if not target.is_dir():
            raise ToolError(f"{path} is not a folder")
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries[:MAX_LIST]]
        if len(entries) > MAX_LIST:
            lines.append(f"...and {len(entries) - MAX_LIST} more")
        return "\n".join(lines) or "(empty)"

    # ---- commands and browser ----------------------------------------

    def run_command(self, command: str) -> str:
        if self.rules.is_blocked(command):
            raise ToolError("this command is blocked by the rules and cannot be run")
        tier = Tier.PROJECT if self.rules.project_safe(command, self.workspace) else Tier.SYSTEM
        self.perm.require(Request("run_command", tier, command))
        try:
            proc = subprocess.run(
                shell_argv(command), cwd=self.workspace, capture_output=True,
                text=True, timeout=COMMAND_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"command timed out after {COMMAND_TIMEOUT}s") from exc
        return f"exit {proc.returncode}\n{proc.stdout}{proc.stderr}".rstrip()

    def open_url(self, url: str) -> str:
        if not url.startswith(("https://", "http://")):
            raise ToolError("only http and https links can be opened")
        self.perm.require(Request("open_url", Tier.SYSTEM, url))
        webbrowser.open(url)
        return f"opened {url}"

    # ---- screen, mouse and keyboard -----------------------------------

    _ALLOWED_KEYS = {"enter", "tab", "esc", "backspace", "delete", "space", "up", "down", "left", "right",
                     "home", "end", "pageup", "pagedown"}

    def _screen_gate(self, action: str, detail: str) -> None:
        if self.control is None:
            raise ToolError("screen control is not available in this session")
        self.perm.require(Request(action, Tier.SCREEN, detail))
        # Viewing the display is read-only. Only request mouse/keyboard control
        # when the model has actually chosen an input action.
        if action not in ("screen_screenshot", "screen_size"):
            if not self._requested_screen_control:
                self.control.request_control()
                self._requested_screen_control = True
            if not self.control.may_act() and not self.control.wait_for_ai():
                if self.control.stop_requested:
                    raise ToolError("you took control and stopped Platoon")
                raise ToolError(
                    "could not obtain desktop control; make sure the mouse is idle for 15 seconds"
                )

    @staticmethod
    def _input_controllers():
        try:
            from pynput import keyboard, mouse
            return mouse.Controller(), keyboard.Controller(), mouse.Button, keyboard.Key
        except Exception as exc:
            raise ToolError(f"screen control is not available here: {exc}") from exc

    @staticmethod
    def _monitor():
        try:
            import mss
            with mss.mss() as capture:
                return dict(capture.monitors[1])
        except Exception as exc:
            raise ToolError(f"live screen view is not available here: {exc}") from exc

    def start_live_view(self, interval: float = 0.5) -> None:
        """Continuously sample the primary display; consumers read the newest frame."""
        if self._live_thread and self._live_thread.is_alive():
            return
        self._live_stop.clear()
        def capture_loop() -> None:
            while not self._live_stop.is_set():
                try:
                    frame = self._capture_frame()
                    with self._live_lock:
                        self._live_frame = frame
                        self._live_seq += 1
                except Exception:
                    pass
                self._live_stop.wait(interval)
        self._live_thread = threading.Thread(target=capture_loop, name="platoon-live-view", daemon=True)
        self._live_thread.start()

    def stop_live_view(self) -> None:
        self._live_stop.set()
        thread = self._live_thread
        if thread and thread.is_alive():
            thread.join(timeout=1.0)
        self._live_thread = None

    def _capture_frame(self) -> str:
        import mss
        from PIL import Image
        from io import BytesIO
        with mss.mss() as capture:
            monitor = capture.monitors[1]
            shot = capture.grab(monitor)
            self._screen_origin = (monitor["left"], monitor["top"])
            image = Image.frombytes("RGB", shot.size, shot.rgb)
            original_width, original_height = image.size
            image.thumbnail((768, 432), Image.Resampling.LANCZOS)
            self._screenshot_scale = (original_width / image.width, original_height / image.height)
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=65, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def live_view(self) -> str:
        """Return the newest frame from the continuously refreshed desktop view."""
        self._screen_gate("screen_screenshot", "read the continuously refreshed live desktop view")
        self.start_live_view()
        with self._live_lock:
            previous_seq = self._live_seq
        # Wait for the next sampled frame so callers never verify an old
        # pre-action image. The background feed itself continues at 2 FPS.
        deadline = time.monotonic() + 1.25
        while time.monotonic() < deadline:
            with self._live_lock:
                if self._live_frame and self._live_seq > previous_seq:
                    return self._live_frame
            time.sleep(0.02)
        try:
            frame = self._capture_frame()
            with self._live_lock:
                self._live_frame = frame
                self._live_seq += 1
            return frame
        except Exception as exc:
            raise ToolError(f"could not capture the live screen: {exc}") from exc

    def find_window(self, title: str) -> str:
        """Find and foreground an existing visible Windows window by title text."""
        self._screen_gate("screen_find_window", f"find and focus window containing {title!r}")
        if not title.strip():
            raise ToolError("window title cannot be empty")
        import os
        if os.name != "nt":
            raise ToolError("window discovery is currently supported on Windows only")
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
        ]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        matches: list[tuple[int, str]] = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        needle = title.casefold()

        def handle_value(handle) -> int:
            return int(handle if isinstance(handle, int) else (handle.value or 0))

        def is_requested_process(hwnd) -> bool:
            # Avoid confusing Notepad++ or another window mentioning Notepad
            # with the actual Windows Notepad application.
            if needle != "notepad":
                return True
            process_id = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
            process = kernel32.OpenProcess(0x1000, False, process_id.value)
            if not process:
                return False
            try:
                path_buffer = ctypes.create_unicode_buffer(32768)
                path_length = wintypes.DWORD(len(path_buffer))
                if not kernel32.QueryFullProcessImageNameW(
                    process, 0, path_buffer, ctypes.byref(path_length)
                ):
                    return False
                return Path(path_buffer.value).name.casefold() == "notepad.exe"
            finally:
                kernel32.CloseHandle(process)

        def visit(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length:
                    buffer = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buffer, length + 1)
                    caption = buffer.value
                    if needle in caption.casefold() and is_requested_process(hwnd):
                        matches.append((handle_value(hwnd), caption))
            return True
        user32.EnumWindows(callback_type(visit), 0)
        if not matches:
            self._target_window_handle = None
            return "NOT_OPEN"
        hwnd, caption = matches[0]
        user32.ShowWindow(hwnd, 9)
        user32.SetForegroundWindow(hwnd)
        if handle_value(user32.GetForegroundWindow()) != hwnd:
            self._target_window_handle = None
            return f"FOUND_NOT_FOCUSED: {caption}"
        self._target_window_handle = hwnd
        return f"FOUND_FOCUSED: {caption}"

    _APP_EXECUTABLES = {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "paint": "mspaint.exe",
        "file explorer": "explorer.exe",
    }

    def launch_app(self, app: str) -> str:
        """Launch one of the explicitly supported Windows desktop apps directly."""
        import os

        normalized = " ".join(app.casefold().split())
        executable = self._APP_EXECUTABLES.get(normalized)
        if executable is None:
            raise ToolError(
                f"unsupported app {app!r}; allowed apps: {', '.join(self._APP_EXECUTABLES)}"
            )
        if os.name != "nt":
            raise ToolError("direct app launching is currently supported on Windows only")
        self._screen_gate("screen_launch_app", f"launch {normalized}")
        try:
            process = subprocess.Popen([executable], close_fds=True)
        except OSError as exc:
            raise ToolError(f"could not launch {normalized}: {exc}") from exc
        return f"launched {normalized} (process {process.pid})"

    def wait_for_window(self, title: str, timeout: float = 5.0) -> str:
        """Wait briefly for a matching window, checking at deterministic intervals."""
        timeout = float(timeout)
        if not 0.1 <= timeout <= 10.0:
            raise ToolError("window wait timeout must be between 0.1 and 10 seconds")
        deadline = time.monotonic() + timeout
        while True:
            if self.control is not None and self.control.stop_requested:
                raise ToolError("you took control and stopped Platoon")
            result = self.find_window(title)
            if result.startswith(("FOUND_FOCUSED:", "FOUND_NOT_FOCUSED:")):
                return result
            if result.startswith(("error:", "denied:")):
                raise ToolError(result)
            if time.monotonic() >= deadline:
                return "NOT_OPEN"
            time.sleep(0.1)

    def desktop_batch(self, actions: list[dict[str, Any]]) -> str:
        """Execute a short, ordered batch of explicitly allowed desktop actions."""
        allowed = {
            "launch_app", "wait_for_window", "find_window", "click", "move_mouse",
            "drag", "type_text", "press_key", "hotkey", "scroll",
        }
        if not isinstance(actions, list) or not 1 <= len(actions) <= 12:
            raise ToolError("desktop_batch requires between 1 and 12 actions")
        results: list[str] = []
        for index, action in enumerate(actions, 1):
            if self.control is not None and self.control.stop_requested:
                results.append(f"stopped before action {index}: user took control")
                break
            if not isinstance(action, dict) or set(action) - {"tool", "args"}:
                raise ToolError(f"action {index} must contain only 'tool' and 'args'")
            name = action.get("tool")
            args = action.get("args", {})
            if name not in allowed or not isinstance(args, dict):
                raise ToolError(f"action {index} has an unsupported tool or invalid arguments")
            result = self.call(name, args)
            results.append(f"{index}. {name}: {result}")
            if result.startswith(("error:", "denied:", "FOUND_NOT_FOCUSED:")) or result == "NOT_OPEN":
                results.append(f"batch stopped after action {index}")
                break
        return "\n".join(results)

    def screen_size(self) -> str:
        self._screen_gate("screen_size", "read the screen dimensions")
        monitor = self._monitor()
        return f"{monitor['width']}x{monitor['height']}"

    def click(self, x: int, y: int, button: str = "left") -> str:
        if button not in ("left", "right", "middle"):
            raise ToolError("button must be left, right or middle")
        self._screen_gate("screen_click", f"click at {x},{y} with the {button} button")
        mouse, _, buttons, _ = self._input_controllers()
        origin_x, origin_y = getattr(self, "_screen_origin", (0, 0))
        scale_x, scale_y = self._screenshot_scale
        desktop_x = origin_x + round(int(x) * scale_x)
        desktop_y = origin_y + round(int(y) * scale_y)
        with self.control.ai_action():
            mouse.position = (desktop_x, desktop_y)
            mouse.click({"left": buttons.left, "right": buttons.right, "middle": buttons.middle}[button])
        return f"clicked at screen position {x},{y}"

    def move_mouse(self, x: int, y: int) -> str:
        """Move the real desktop pointer to screenshot-relative coordinates."""
        self._screen_gate("screen_move_mouse", f"move pointer to {x},{y}")
        mouse, _, _, _ = self._input_controllers()
        origin_x, origin_y = getattr(self, "_screen_origin", (0, 0))
        scale_x, scale_y = self._screenshot_scale
        desktop_x = origin_x + round(int(x) * scale_x)
        desktop_y = origin_y + round(int(y) * scale_y)
        with self.control.ai_action():
            mouse.position = (desktop_x, desktop_y)
        return f"moved mouse to screen position {x},{y}"

    def drag(self, x: int, y: int, to_x: int, to_y: int, button: str = "left") -> str:
        """Drag a desktop control from one screenshot-relative point to another."""
        if button not in ("left", "right", "middle"):
            raise ToolError("button must be left, right or middle")
        self._screen_gate("screen_drag", f"drag from {x},{y} to {to_x},{to_y}")
        mouse, _, buttons, _ = self._input_controllers()
        origin_x, origin_y = getattr(self, "_screen_origin", (0, 0))
        scale_x, scale_y = self._screenshot_scale
        start = (origin_x + round(int(x) * scale_x), origin_y + round(int(y) * scale_y))
        end = (origin_x + round(int(to_x) * scale_x), origin_y + round(int(to_y) * scale_y))
        selected = {"left": buttons.left, "right": buttons.right, "middle": buttons.middle}[button]
        with self.control.ai_action():
            mouse.position = start
            mouse.press(selected)
            try:
                mouse.position = end
            finally:
                mouse.release(selected)
        return f"dragged from screen position {x},{y} to {to_x},{to_y}"

    @staticmethod
    def _set_windows_clipboard_text(text: str) -> None:
        """Put Unicode text on the Windows clipboard for reliable paste-based typing."""
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.restype = wintypes.BOOL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL

        payload = text.encode("utf-16-le") + b"\x00\x00"
        handle = kernel32.GlobalAlloc(0x0002, len(payload))  # GMEM_MOVEABLE
        if not handle:
            raise ToolError(f"could not allocate Windows clipboard memory: {ctypes.get_last_error()}")
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            kernel32.GlobalFree(handle)
            raise ToolError(f"could not lock Windows clipboard memory: {ctypes.get_last_error()}")
        ctypes.memmove(pointer, payload, len(payload))
        kernel32.GlobalUnlock(handle)

        opened = False
        try:
            for _ in range(20):
                if user32.OpenClipboard(None):
                    opened = True
                    break
                time.sleep(0.05)
            if not opened:
                raise ToolError(f"could not open the Windows clipboard: {ctypes.get_last_error()}")
            if not user32.EmptyClipboard():
                raise ToolError(f"could not clear the Windows clipboard: {ctypes.get_last_error()}")
            if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT
                raise ToolError(f"could not set Windows clipboard text: {ctypes.get_last_error()}")
            handle = None  # Windows owns the HGLOBAL after SetClipboardData succeeds.
        finally:
            if opened:
                user32.CloseClipboard()
            if handle:
                kernel32.GlobalFree(handle)

    @staticmethod
    def _foreground_window_handle() -> int:
        import ctypes
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)

    def _assert_target_window_focused(self) -> None:
        """Fail closed unless the last verified target window is still foreground."""
        target = self._target_window_handle
        if not target:
            raise ToolError(
                "no verified target window; find_window or wait_for_window must "
                "successfully focus the intended application before typing"
            )
        if self._foreground_window_handle() != target:
            self._target_window_handle = None
            raise ToolError(
                "the intended application is no longer focused; refusing to paste "
                "into another window. Refocus and verify the target with find_window"
            )

    def type_text(self, text: str) -> str:
        self._screen_gate("screen_type", f"paste {len(text)} characters")
        _, keyboard, _, special = self._input_controllers()
        is_windows = __import__("os").name == "nt"
        if is_windows:
            self._assert_target_window_focused()
        with self.control.ai_action():
            if is_windows:
                # pynput's character-by-character typing can drop/reorder
                # keystrokes on Windows, especially for multiline source code.
                # Clipboard paste preserves the exact Unicode text and newlines.
                self._set_windows_clipboard_text(text)
                # Recheck after preparing the clipboard in case focus changed.
                self._assert_target_window_focused()
                keyboard.press(special.ctrl)
                try:
                    keyboard.press("v")
                    keyboard.release("v")
                finally:
                    keyboard.release(special.ctrl)
            else:
                keyboard.type(text)
        return f"pasted {len(text)} characters"

    def press_key(self, key: str) -> str:
        key = key.lower()
        if key not in self._ALLOWED_KEYS:
            raise ToolError(f"key {key!r} is not allowed. Allowed keys: {', '.join(sorted(self._ALLOWED_KEYS))}")
        self._screen_gate("screen_key", f"press {key}")
        _, keyboard, _, special = self._input_controllers()
        key_value = {"enter": special.enter, "tab": special.tab, "esc": special.esc,
                     "backspace": special.backspace, "delete": special.delete, "space": special.space,
                     "up": special.up, "down": special.down, "left": special.left, "right": special.right,
                     "home": special.home, "end": special.end, "pageup": special.page_up,
                     "pagedown": special.page_down}[key]
        with self.control.ai_action():
            keyboard.press(key_value)
            keyboard.release(key_value)
        return f"pressed {key}"

    def hotkey(self, keys: list[str]) -> str:
        """Press a keyboard shortcut such as Ctrl+T or Alt+Tab."""
        if not isinstance(keys, list) or not 2 <= len(keys) <= 4:
            raise ToolError("keys must be a list containing 2 to 4 keys")
        normalized = [str(key).lower() for key in keys]
        allowed = {"ctrl", "alt", "shift", "win", "tab", "enter", "esc", "space",
                   "backspace", "delete", "up", "down", "left", "right"}
        if any(key not in allowed and not (len(key) == 1 and key.isalnum()) for key in normalized):
            raise ToolError("hotkey contains an unsupported key")
        _, keyboard, _, special = self._input_controllers()
        mapping = {"ctrl": special.ctrl, "alt": special.alt, "shift": special.shift,
                   "win": special.cmd, "tab": special.tab, "enter": special.enter,
                   "esc": special.esc, "space": special.space, "backspace": special.backspace,
                   "delete": special.delete, "up": special.up, "down": special.down,
                   "left": special.left, "right": special.right}
        pressed = [mapping.get(key, key) for key in normalized]
        self._screen_gate("screen_hotkey", "+".join(normalized))
        with self.control.ai_action():
            try:
                for key in pressed:
                    keyboard.press(key)
                for key in reversed(pressed):
                    keyboard.release(key)
            except Exception:
                for key in reversed(pressed):
                    try:
                        keyboard.release(key)
                    except Exception:
                        pass
                raise
        return f"pressed {'+'.join(normalized)}"

    def scroll(self, amount: int) -> str:
        self._screen_gate("screen_scroll", f"scroll {amount}")
        mouse, _, _, _ = self._input_controllers()
        with self.control.ai_action():
            mouse.scroll(0, int(amount))
        return f"scrolled {amount}"

    # ---- GitHub --------------------------------------------------------

    def _github_gate(self, kind: str, detail: str) -> None:
        mode = self.rules.github.get(kind, "ask")
        if mode == "deny":
            raise Denied(f"GitHub {kind.replace('_', ' ')} is turned off by the rules")
        if mode == "ask":
            self.perm.require(Request(f"github_{kind}", None, detail))

    def _github_context(self) -> tuple[str, str, str]:
        token = github.load_token()
        if not token:
            raise ToolError("not connected to GitHub. Type `github login` first")
        owner, repo = github.repo_from_workspace(self.workspace)
        return owner, repo, token

    def github_issues(self) -> str:
        self._github_gate("read", "list issues")
        owner, repo, token = self._github_context()
        issues = github.list_open_issues(owner, repo, token)
        if not issues:
            return "no open issues"
        return "\n".join(f"#{i['number']} {i['title']}" for i in issues)

    def github_read_file(self, path: str) -> str:
        self._github_gate("read", f"read {path}")
        owner, repo, token = self._github_context()
        return github.read_repo_file(owner, repo, path, token)

    def github_push(self, branch: str) -> str:
        self._github_gate("push", f"push branch {branch} to GitHub")
        _, _, token = self._github_context()
        return github.push_branch(self.workspace, branch, token)

    def github_open_pr(self, title: str, head: str, base: str = "main", body: str = "") -> str:
        self._github_gate("pull_request", f"open pull request '{title}' from {head} into {base}")
        owner, repo, token = self._github_context()
        pr = github.open_pull_request(owner, repo, token, title, head, base, body)
        return f"opened pull request #{pr.get('number')}: {pr.get('html_url', '')}"

    def github_merge(self, number: int) -> str:
        self._github_gate("merge", f"merge pull request #{number}")
        owner, repo, token = self._github_context()
        github.merge_pull_request(owner, repo, number, token)
        return f"merged pull request #{number}"
