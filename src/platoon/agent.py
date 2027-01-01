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
            "Before opening any named app, call find_window with its title. If it returns FOUND_FOCUSED, reuse that window. If it returns NOT_OPEN, do not give up after a failed dialog: attempt these methods in order, up to THREE complete attempts per method: (1) Win+R / Run; (2) Windows key or Win+S Start/Search; (3) PowerShell; (4) Command Prompt. "
            "For Run and Start/Search, inspect live_view and only type when that interface is visibly open; if it is not visible, press Esc and count that as a failed attempt. For PowerShell and CMD, open the shell through Start/Search, verify its window with find_window, then enter the command to launch the requested app. After each attempt, use find_window to check whether the requested app opened. If one method fails, continue to the next method. Stop only after all four methods have had three attempts, the user cancels, or a permission/tool error prevents further input. If the app is FOUND_NOT_FOCUSED, stop without typing into another window. "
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
        if window == "NOT_OPEN":
            launch_failures: list[str] = []

            def check_notepad() -> bool:
                if stopped():
                    return False
                found = tools.call("find_window", {"title": "Notepad"})
                return found.startswith("FOUND_FOCUSED:")

            def start_menu_search(term: str) -> bool:
                """Open Windows Search, confirm it is visible, then search for an app."""
                result = tools.call("hotkey", {"keys": ["win", "s"]})
                if result.startswith(("error:", "denied:")):
                    launch_failures.append(f"Windows Search shortcut: {result}")
                    return False
                time.sleep(0.4)
                visible, evidence = verify_screen(
                    "Is the Windows Start/Search interface visibly open and ready for typing? "
                    "Answer YES only if Windows Search is clearly visible."
                )
                if not visible:
                    launch_failures.append(f"Windows Search was not visible: {evidence}")
                    tools.call("press_key", {"key": "esc"})
                    return False
                result = tools.call("type_text", {"text": term})
                if result.startswith(("error:", "denied:")):
                    launch_failures.append(f"could not type {term!r} into Windows Search: {result}")
                    return False
                tools.call("press_key", {"key": "enter"})
                time.sleep(1.2)
                return True

            # Method 1: Windows Run. A missing Run dialog is a failed attempt,
            # not a reason to abandon the launch task.
            for attempt in range(1, 4):
                if stopped():
                    return "stopped by you (Shift+Alt+R)"
                result = tools.call("hotkey", {"keys": ["win", "r"]})
                if result.startswith(("error:", "denied:")):
                    launch_failures.append(f"Run attempt {attempt}: {result}")
                    continue
                time.sleep(0.4)
                run_visible, evidence = verify_screen(
                    "Is the Windows Run dialog visibly open and focused, ready for a command? "
                    "Answer YES only if the Run dialog is clearly visible."
                )
                if not run_visible:
                    launch_failures.append(f"Run attempt {attempt}: dialog not visible ({evidence})")
                    tools.call("press_key", {"key": "esc"})
                    continue
                result = tools.call("type_text", {"text": "notepad"})
                if result.startswith(("error:", "denied:")):
                    launch_failures.append(f"Run attempt {attempt}: could not type command ({result})")
                    continue
                tools.call("press_key", {"key": "enter"})
                time.sleep(1.2)
                if check_notepad():
                    break
                launch_failures.append(f"Run attempt {attempt}: Notepad did not appear")
            else:
                # Method 2: Start menu / Windows Search.
                for attempt in range(1, 4):
                    if stopped():
                        return "stopped by you (Shift+Alt+R)"
                    if start_menu_search("notepad") and check_notepad():
                        break
                    launch_failures.append(f"Start menu attempt {attempt}: Notepad did not appear")
                else:
                    # Methods 3 and 4: launch a shell from Windows Search, then
                    # issue only the fixed, harmless command that starts Notepad.
                    shell_methods = (
                        ("PowerShell", "powershell", "Start-Process notepad"),
                        ("Command Prompt", "cmd", "start notepad"),
                    )
                    launched = False
                    for shell_title, search_term, command in shell_methods:
                        for attempt in range(1, 4):
                            if stopped():
                                return "stopped by you (Shift+Alt+R)"
                            if not start_menu_search(search_term):
                                launch_failures.append(
                                    f"{shell_title} attempt {attempt}: could not open shell from Search"
                                )
                                continue
                            shell_window = tools.call("find_window", {"title": shell_title})
                            if not shell_window.startswith("FOUND_FOCUSED:"):
                                launch_failures.append(
                                    f"{shell_title} attempt {attempt}: shell not focused ({shell_window})"
                                )
                                continue
                            result = tools.call("type_text", {"text": command})
                            if result.startswith(("error:", "denied:")):
                                launch_failures.append(
                                    f"{shell_title} attempt {attempt}: command entry failed ({result})"
                                )
                                continue
                            tools.call("press_key", {"key": "enter"})
                            time.sleep(1.2)
                            if check_notepad():
                                launched = True
                                break
                            launch_failures.append(
                                f"{shell_title} attempt {attempt}: Notepad did not appear"
                            )
                        if launched:
                            break
                    if not launched:
                        details = "; ".join(launch_failures[-12:])
                        return (
                            "I tried all four launch methods (Run, Start menu, PowerShell, "
                            "and Command Prompt), three attempts each, but Notepad did not "
                            f"open. Last results: {details}"
                        )

            if not check_notepad():
                details = "; ".join(launch_failures[-6:])
                return f"Notepad launch could not be confirmed. {details}"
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
    step_limit = max(max_steps, 64) if desktop_task else max_steps
    for step in range(1, step_limit + 1):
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
    return f"stopped after {step_limit} steps without finishing"
