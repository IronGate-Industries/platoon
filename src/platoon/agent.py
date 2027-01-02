"""Agent loop: the model proposes one tool call per turn, the runner carries it out.

The model replies either with one JSON tool call, or with `DONE:` and a short
summary. Results go back to the model until it finishes or runs out of steps.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from platoon.tools import ToolRunner

TOOL_HELP = """\
read_file      {"path": "src/app.py"}                 read a file in the project
write_file     {"path": "src/app.py", "content": "…"}   create or overwrite a file in the project
list_files     {"path": "."}                          list a folder in the project
run_command    {"command": "pytest -q"}               run a shell command in the project folder
open_url       {"url": "https://example.com"}         open a web page in the browser
live_view     {}                                   read the newest frame from the live desktop feed
find_window   {"title": "Notepad"}                find and focus an existing app window
launch_app    {"app": "notepad"}                   launch a supported app directly
wait_for_window {"title": "Notepad"}                wait for a window to appear
desktop_batch {"actions": [{"tool": "type_text", "args": {"text": "hello"}}]} run ordered desktop actions in one model turn
screen_size    {}                                   the screen size, for example 1920x1080
click         {"x": 500, "y": 300, "button": "left"}
move_mouse    {"x": 500, "y": 300}             move the real mouse pointer
drag          {"x": 300, "y": 200, "to_x": 600, "to_y": 400} drag with the mouse
type_text     {"text": "hello"}                    type text where the cursor is
press_key     {"key": "enter"}                    press one key
hotkey         {"keys": ["ctrl", "t"]}             press a key combination
scroll        {"amount": -5}                       negative scrolls down
github_issues  {}                                     list open issues in this repository
github_read_file {"path": "README.md"}                read a file from the repository on GitHub
github_push    {"branch": "feature-x"}                push a branch to GitHub
github_open_pr {"title": "…", "head": "feature-x", "base": "main", "body": "…"}
github_merge   {"number": 12}                         merge a pull request
"""

MAX_STEPS = 8
DESKTOP_TOOLS = {"live_view", "screen_size", "find_window", "launch_app", "wait_for_window", "desktop_batch", "click", "move_mouse", "drag", "type_text", "press_key", "hotkey", "scroll"}
DESKTOP_TOOL_HELP = """\
live_view     {}                                      get the newest frame from the live desktop feed
find_window    {"title": "Notepad"}                    find and focus an existing window by title
launch_app     {"app": "notepad"}                      launch an allowlisted Windows app directly
wait_for_window {"title": "Notepad", "timeout": 5}      wait for a matching window
desktop_batch {"actions": [{"tool": "launch_app", "args": {"app": "notepad"}}, {"tool": "wait_for_window", "args": {"title": "Notepad"}}, {"tool": "type_text", "args": {"text": "hello"}}]} batch ordered actions safely
screen_size    {}                                      read desktop dimensions
click          {"x": 500, "y": 300, "button": "left"}   click at image coordinates
move_mouse     {"x": 500, "y": 300}                    move the real pointer
drag           {"x": 300, "y": 200, "to_x": 600, "to_y": 400}
type_text      {"text": "hello"}                       type at the focused control
press_key      {"key": "enter"}                        press one key
hotkey         {"keys": ["win", "r"]}                  press a shortcut
scroll         {"amount": -5}                          scroll down
"""


def system_prompt(workspace: Path, *, screen_inspection: bool = False, desktop_task: bool = False) -> str:
    if screen_inspection:
        return (
            f"You are Platoon, a visual assistant. The project folder is {workspace}.\n"
            "The user asked what is visible on their screen. Describe ONLY what can actually be seen in the supplied image. "
            "Do not guess about hidden windows, background applications, or activity. "
            "Answer directly in plain language in 1 to 3 concise sentences. "
            "Do not call tools, do not output JSON, and do not use DONE or any other protocol marker. "
            "If the image is unclear, say what is unclear instead of inventing details."
        )
    if desktop_task:
        return (
            f"You are Platoon, a desktop automation assistant. The project folder is {workspace}.\n"
            "The user explicitly asked you to operate a desktop application. Use desktop tools only; never inspect project files or use GitHub tools. "
            "Use only live_view, screen_size, find_window, launch_app, wait_for_window, desktop_batch, click, move_mouse, drag, type_text, press_key, hotkey, and scroll. "
            "Before opening an app, call find_window. If it returns FOUND_FOCUSED, reuse that window without repeating completed work. If it returns NOT_OPEN, use launch_app for an allowlisted app, then wait_for_window; do not simulate Run, Start-menu searches, PowerShell, or Command Prompt when direct launching is available. If the app is FOUND_NOT_FOCUSED, stop without typing into another window. "
            "Prefer launch_app for supported apps instead of simulating Run or Start-menu typing. Use wait_for_window to confirm the app is ready. Batch deterministic sequences with desktop_batch so the model is not called between every keystroke. The batch is limited to allowlisted desktop actions and still enforces permissions and user-control checks for every action. Inspect one fresh frame after a batch when visual state matters. "
            "Inspect state before modifying it. Do not repeat completed actions or overwrite existing content blindly. If a document is already open and its contents are unknown, preserve it; create a new document/tab rather than clearing it. Never use Ctrl+A to erase content unless the user explicitly asked to replace that content. "
            "Before ANY type_text call, a successful find_window or wait_for_window must have confirmed and focused the exact intended application. Never paste code while an app is still launching, when a window is NOT_OPEN or FOUND_NOT_FOCUSED, or when target focus is uncertain. Platoon independently enforces this focus lock and rejects typing without it. If focus is lost, stop and re-find the target before trying again. " 
            "For code-entry tasks, launch the editor, wait for its window, verify focus, and only then paste the complete code in one type_text call. Do not prepare or paste code before the editor is ready. Do not repeatedly retype content because a vision model is uncertain; report exactly what was confirmed and what was not. "
            "Use one JSON tool call per reply. When verified complete, reply DONE: with a short confirmation.\n"
            "Tools:\n" + DESKTOP_TOOL_HELP
        )
    return (
        f"You are Platoon, a local computer-use assistant. The project folder is {workspace}.\n"
        "You can operate any visible desktop application, not just a browser. For EVERY request, first internally "
        "assess both whether the request can be handled without computer access and whether a tool would materially help. Do not use tools merely because they are available. "
        "The primary display is continuously sampled in the background while a task runs; use the newest LIVE SCREEN VIEW frame, not an assumed or stale image. "
        "For questions asking what is visible, open, displayed, or happening on the user's screen, answer from the supplied CURRENT LIVE SCREEN VIEW image. "
        "For those screen-inspection questions, do not call list_files, read_file, or any project/GitHub tools; the desktop image is the source of truth. "
        "If no image is supplied and the task genuinely depends on the current desktop state, call live_view to obtain one; do not guess or inspect unrelated project files. "
        "If the request can be answered or completed without interacting with the computer, answer directly with DONE. "
        "If computer interaction is necessary, use the current live screen image when available. Prefer direct launch_app for supported applications and desktop_batch for short, deterministic action sequences; this avoids unnecessary model round-trips. Every batched action still passes through the same permission and user-control checks. Inspect current state before modifying it, skip completed work, and never overwrite existing content blindly. After a batch, request one fresh live_view when visual verification materially matters instead of capturing after each sub-action. Coordinates are pixels from the top-left of the image. "
        "Check results using the strongest available evidence. Clearly distinguish an action being accepted from the final content being independently verified. Do not repeatedly retype, undo, or overwrite content because the vision model is uncertain; report uncertainty instead. "
        "Do not send messages, delete data, or make purchases without explicit user authorization.\n"
        "To use a tool, reply with ONLY one JSON object, for example:\n"
        '{"tool": "read_file", "args": {"path": "README.md"}}\n'
        "Tools:\n" + TOOL_HELP +
        "Use one tool per reply. After each tool result you will get the next turn.\n"
        "When the task is finished, reply with: DONE: <one or two sentences summarising what you did>."
    )


def parse_reply(text: str):
    """Return ("done", summary), ("tool", name, args), or ("invalid", text)."""
    stripped = text.strip()
    if stripped.upper().startswith("DONE"):
        return ("done", stripped.split(":", 1)[1].strip() if ":" in stripped else stripped)
    for m in re.finditer(r"\{.*\}", stripped, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("args") or {}
            if isinstance(args, dict):
                return ("tool", obj["tool"], args)
    return ("invalid", stripped)


def _activity(observer: Callable[[dict[str, Any]], None] | None, event: str, **details: Any) -> None:
    """Send structured, user-visible activity without exposing private model reasoning."""
    if observer is None:
        return
    try:
        observer({"event": event, "time": time.time(), **details})
    except Exception:
        # Observability must never interrupt or change the agent's work.
        pass


def _safe_tool_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Return display-safe arguments; never put credentials or typed content in the feed."""
    safe: dict[str, Any] = {}
    for key, value in args.items():
        lowered = key.lower()
        if any(word in lowered for word in ("password", "token", "secret", "credential", "api_key")):
            safe[key] = "[redacted]"
        elif (name == "type_text" and key == "text") or (name == "run_command" and key == "command"):
            safe[key] = f"[{len(str(value))} characters]"
        elif key in {"content", "body"}:
            safe[key] = f"[{len(str(value))} characters]"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value if not isinstance(value, str) or len(value) <= 240 else value[:237] + "..."
        elif isinstance(value, list):
            safe[key] = f"[{len(value)} items]"
        elif isinstance(value, dict):
            safe[key] = "[object]"
        else:
            safe[key] = type(value).__name__
    return safe


def run_agent(
    task: str,
    generate: Callable[[list[dict[str, Any]]], str],
    tools: ToolRunner,
    workspace: Path,
    say: Callable[[str], None],
    max_steps: int = MAX_STEPS,
    should_stop: Callable[[], bool] | None = None,
    initial_image: str | None = None,
    on_activity: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    user_content: Any = task
    if initial_image and initial_image.startswith("data:image/"):
        user_content = [
            {"type": "text", "text": ("SCREEN INSPECTION REQUEST: answer what is visible using this image only. Do not inspect project files.\n\n" if re.search(r"\b(what|describe|see|show|visible|displayed|screen)\b", task, re.I) else "") + task + "\n\nCURRENT LIVE SCREEN VIEW:"},
            {"type": "image_url", "image_url": {"url": initial_image}},
        ]
    screen_inspection = bool(initial_image and re.search(r"\b(what|describe|see|show|visible|displayed|screen)\b", task, re.I))
    desktop_task = bool(re.search(r"\b(open|launch|start|type|write|enter)\b.*\b(notepad|editor|text editor|chrome|firefox|application|app|code|program)\b", task, re.I))
    # Execute this explicit, common task deterministically. Small local models can
    # waste the entire step budget planning individual keystrokes. ToolRunner
    # still enforces screen permissions and user-control handoff for every action.
    messages = [
        {"role": "system", "content": system_prompt(workspace, screen_inspection=screen_inspection, desktop_task=desktop_task)},
        {"role": "user", "content": user_content},
    ]
    step_limit = max(max_steps, 64) if desktop_task else max_steps
    task_started = time.monotonic()
    _activity(on_activity, "task_started", task=task[:240], step_limit=step_limit)
    for step in range(1, step_limit + 1):
        if should_stop and should_stop():
            _activity(on_activity, "task_stopped", reason="User took control", step=step)
            return "stopped by you (Shift+Alt+R)"
        _activity(on_activity, "model_started", step=step)
        inference_started = time.monotonic()
        try:
            reply = generate(messages)
        except Exception as exc:
            _activity(on_activity, "model_failed", step=step, duration=round(time.monotonic() - inference_started, 3), error=f"{type(exc).__name__}: {exc}"[:500])
            raise
        kind = parse_reply(reply)
        _activity(on_activity, "model_finished", step=step, duration=round(time.monotonic() - inference_started, 3), response_kind=kind[0], requested_tool=kind[1] if kind[0] == "tool" else None)

        # A screen-inspection request is a vision question, not an agent task.
        # Accept ordinary prose as the final answer and never enter the tool
        # protocol loop: malformed output previously caused repeated prompts
        # and live_view captures instead of describing the image.
        if screen_inspection:
            if kind[0] == "done":
                _activity(on_activity, "task_completed", step=step, summary=kind[1][:500], duration=round(time.monotonic() - task_started, 3))
                return kind[1]
            if kind[0] == "invalid" and reply.strip():
                _activity(on_activity, "task_completed", step=step, summary=reply.strip()[:500], duration=round(time.monotonic() - task_started, 3))
                return reply.strip()
            _activity(on_activity, "task_failed", step=step, reason="Model returned a tool call instead of a screen description")
            return (
                "I couldn't describe the screen: the model returned a tool request "
                "instead of a visual description. No desktop or project tools were run."
            )

        messages.append({"role": "assistant", "content": reply})
        if kind[0] == "done":
            _activity(on_activity, "task_completed", step=step, summary=kind[1][:500], duration=round(time.monotonic() - task_started, 3))
            return kind[1]
        if kind[0] == "invalid":
            _activity(on_activity, "invalid_response", step=step, response=reply.strip()[:500])
            messages.append({
                "role": "user",
                "content": "That was not a tool call or DONE. Reply with one JSON tool call, "
                           "or with DONE: <summary>.",
            })
            continue
        _, name, args = kind
        _activity(on_activity, "tool_started", step=step, tool=name, args=_safe_tool_args(name, args))
        tool_started = time.monotonic()
        if screen_inspection and name in {"read_file", "write_file", "list_files", "run_command", "github_issues", "github_read_file", "github_push", "github_open_pr", "github_merge"}:
            return "I could not interpret the live screen image, so I stopped rather than inspect unrelated project files. Check that the selected Qwen3-VL model has its matching mmproj vision projector installed."
        if desktop_task and name not in DESKTOP_TOOLS:
            reason = f"Desktop task blocked non-desktop tool {name!r}"
            _activity(on_activity, "task_failed", step=step, reason=reason)
            return f"stopped: the model requested non-desktop tool {name!r}; no project or GitHub action was run"
        result = tools.call(name, args)
        _activity(on_activity, "tool_finished", step=step, tool=name, duration=round(time.monotonic() - tool_started, 3), status="denied" if result.startswith("denied:") else "error" if result.startswith("error:") else "completed", result="[image received]" if result.startswith("data:image/") else result[:700])
        if name in {"click", "move_mouse", "drag", "type_text", "press_key", "hotkey", "scroll"}:
            # Always feed the model a fresh frame after desktop input so it can
            # verify what changed before deciding on its next step.
            refreshed = tools.call("live_view", {})
            if refreshed.startswith("data:image/"):
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"TOOL RESULT ({name}):\n{result}\n\nLIVE SCREEN AFTER ACTION:"},
                        {"type": "image_url", "image_url": {"url": refreshed}},
                    ],
                })
                continue
        if name == "live_view" and result.startswith("data:image/"):
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "TOOL RESULT (live_view): current desktop live_view."},
                    {"type": "image_url", "image_url": {"url": result}},
                ],
            })
        else:
            messages.append({"role": "user", "content": f"TOOL RESULT ({name}):\n{result}"})
    _activity(on_activity, "task_failed", reason=f"Reached the {step_limit}-step limit", duration=round(time.monotonic() - task_started, 3))
    return f"stopped after {step_limit} steps without finishing"
