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
DESKTOP_TOOLS = {"live_view", "screen_size", "find_window", "click", "move_mouse", "drag", "type_text", "press_key", "hotkey", "scroll"}
DESKTOP_TOOL_HELP = """\
live_view     {}                                      get the newest frame from the live desktop feed
find_window    {"title": "Notepad"}                    find and focus an existing window by title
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
            "Use only live_view, screen_size, find_window, click, move_mouse, drag, type_text, press_key, hotkey, and scroll. "
            "Before opening any named app, call find_window with its title. If it returns FOUND_FOCUSED, reuse that window; if NOT_FOUND, open it with Win+R, type its name, and press Enter. If it returns FOUND_NOT_FOCUSED, stop without typing. "
            "The desktop view is continuously refreshed in the background; live_view returns the newest frame. After opening an app, inspect the live frame before typing. To enter code, send the complete code in one type_text call, then inspect a newer frame to verify. "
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
        "If no image is supplied, say that screen viewing is unavailable rather than guessing or inspecting project files. "
        "If the request can be answered or completed without interacting with the computer, answer directly with DONE. "
        "If computer interaction is necessary, use the current live screen image when available, then use tools and "
        "verify the result with a fresh live_view after actions. Coordinates are pixels from the top-left of the image. "
        "Never claim success before checking the result. "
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


def run_agent(
    task: str,
    generate: Callable[[list[dict[str, Any]]], str],
    tools: ToolRunner,
    workspace: Path,
    say: Callable[[str], None],
    max_steps: int = MAX_STEPS,
    should_stop: Callable[[], bool] | None = None,
    initial_image: str | None = None,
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
    hello_java = desktop_task and bool(
        re.search(r"\bnotepad\b", task, re.I)
        and re.search(r"\bjava\b", task, re.I)
        and re.search(r"hello\s*world", task, re.I)
    )
    if hello_java:
        source = 'public class Main {\n    public static void main(String[] args) {\n        System.out.println("Hello World");\n    }\n}\n'
        def stopped() -> bool:
            return bool(should_stop and should_stop())

        def capture() -> str:
            if stopped():
                return ""
            return tools.call("live_view", {})

        def verify_screen(question: str) -> tuple[bool, str]:
            frame = capture()
            if not frame.startswith("data:image/"):
                return False, frame or "stopped by you"
            check = parse_reply(generate([
                {"role": "system", "content": (
                    "You are verifying the current live Windows desktop frame. Answer only in this format: "
                    "DONE: YES - <brief visible evidence> or DONE: NO - <what is actually visible>. "
                    "Never request tools or suggest actions."
                )},
                {"role": "user", "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": frame}},
                ]},
            ]))
            if check[0] != "done":
                return False, "the live view could not be verified"
            answer = check[1].strip()
            return answer.upper().startswith("YES"), answer

        if stopped():
            return "stopped by you (Shift+Alt+R)"

        # First inspect the real window list. Reuse an existing Notepad window
        # rather than blindly sending a second launch command.
        window = tools.call("find_window", {"title": "Notepad"})
        if window.startswith(("error:", "denied:")):
            return f"could not check whether Notepad is open: {window}"
        if window.startswith("FOUND_NOT_FOCUSED:"):
            return (
                "Notepad is already open, but Windows did not allow Platoon to focus it. "
                "No keystrokes were sent; bring Notepad to the foreground and try again."
            )
        if window == "NOT_FOUND":
            result = tools.call("hotkey", {"keys": ["win", "r"]})
            if result.startswith(("error:", "denied:")):
                return f"could not open the Windows Run dialog: {result}"
            time.sleep(0.5)
            run_ok, run_evidence = verify_screen(
                "Is the Windows Run dialog visibly open and focused, ready for a command? "
                "Answer YES only if the Run dialog is clearly visible."
            )
            if not run_ok:
                return f"I stopped before typing because the Windows Run dialog was not verified: {run_evidence}"

            if stopped():
                return "stopped by you (Shift+Alt+R)"
            result = tools.call("type_text", {"text": "notepad"})
            if result.startswith(("error:", "denied:")):
                return f"could not enter Notepad in the Run dialog: {result}"
            typed_ok, typed_evidence = verify_screen(
                "Does the Windows Run dialog visibly contain the command 'notepad'? "
                "Answer YES only if that exact command is visible in the Run input."
            )
            if not typed_ok:
                return f"I stopped because I could not verify the Notepad command in Run: {typed_evidence}"

            if stopped():
                return "stopped by you (Shift+Alt+R)"
            result = tools.call("press_key", {"key": "enter"})
            if result.startswith(("error:", "denied:")):
                return f"could not launch Notepad: {result}"
            time.sleep(1.2)
            window = tools.call("find_window", {"title": "Notepad"})
            if not window.startswith("FOUND_FOCUSED:"):
                return f"Notepad did not open and take focus: {window}"

        app_ok, app_evidence = verify_screen(
            "Is a Notepad editing window visibly open and focused? "
            "Answer YES only if Notepad's text-editing area is visible."
        )
        if not app_ok:
            return f"I stopped before entering code because Notepad was not verified: {app_evidence}"

        if stopped():
            return "stopped by you (Shift+Alt+R)"
        result = tools.call("type_text", {"text": source})
        if result.startswith(("error:", "denied:")):
            return f"Notepad is open, but I could not enter the Java program: {result}"
        verified, evidence = verify_screen(
            "Carefully read the actual text visible in the Notepad editor. Is the entire Java source "
            "present exactly, including the lines 'public class Main {', "
            "'public static void main(String[] args) {', "
            "'System.out.println(\\\"Hello World\\\");', and both closing braces? "
            "Do not repeat this question. Reply exactly 'DONE: YES - exact source is visible' "
            "or 'DONE: NO - <quote the visible text and identify what is missing>'."
        )
        if not verified:
            # A single corrective paste is safe here because this task explicitly
            # requested replacing the editor contents with this generated program.
            if stopped():
                return "stopped by you (Shift+Alt+R)"
            tools.call("hotkey", {"keys": ["ctrl", "a"]})
            result = tools.call("type_text", {"text": source})
            if result.startswith(("error:", "denied:")):
                return f"Notepad is open, but the corrective paste failed: {result}"
            verified, evidence = verify_screen(
                "Read the visible Notepad text. Confirm whether the complete Java program is now present: "
                "'public class Main {', 'public static void main(String[] args) {', "
                "'System.out.println(\\\"Hello World\\\");', and both closing braces. "
                "Answer exactly 'DONE: YES - complete source is visible' or "
                "'DONE: NO - <briefly quote what is visible>'."
            )
        if verified:
            return f"Java Hello World program entered in Notepad. {evidence}"
        return f"The Java source was pasted, but visual verification still disagreed: {evidence}"

    messages = [
        {"role": "system", "content": system_prompt(workspace, screen_inspection=screen_inspection, desktop_task=desktop_task)},
        {"role": "user", "content": user_content},
    ]
    for step in range(1, max_steps + 1):
        if should_stop and should_stop():
            return "stopped by you (Shift+Alt+R)"
        reply = generate(messages)
        kind = parse_reply(reply)

        # A screen-inspection request is a vision question, not an agent task.
        # Accept ordinary prose as the final answer and never enter the tool
        # protocol loop: malformed output previously caused repeated prompts
        # and live_view captures instead of describing the image.
        if screen_inspection:
            if kind[0] == "done":
                return kind[1]
            if kind[0] == "invalid" and reply.strip():
                return reply.strip()
            return (
                "I couldn't describe the screen: the model returned a tool request "
                "instead of a visual description. No desktop or project tools were run."
            )

        messages.append({"role": "assistant", "content": reply})
        if kind[0] == "done":
            return kind[1]
        if kind[0] == "invalid":
            messages.append({
                "role": "user",
                "content": "That was not a tool call or DONE. Reply with one JSON tool call, "
                           "or with DONE: <summary>.",
            })
            continue
        _, name, args = kind
        if screen_inspection and name in {"read_file", "write_file", "list_files", "run_command", "github_issues", "github_read_file", "github_push", "github_open_pr", "github_merge"}:
            return "I could not interpret the live screen image, so I stopped rather than inspect unrelated project files. Check that the selected Qwen3-VL model has its matching mmproj vision projector installed."
        if desktop_task and name not in DESKTOP_TOOLS:
            return f"stopped: the model requested non-desktop tool {name!r}; no project or GitHub action was run"
        result = tools.call(name, args)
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
    return f"stopped after {max_steps} steps without finishing"
