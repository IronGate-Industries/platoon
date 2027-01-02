"""Interactive session: model switching, downloads, GitHub login, reasoning amount.

I/O, the model loader and the task reporter are injected, so the flow is
testable without a terminal or a GPU.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import getpass
import re
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from platoon import github
from platoon.catalog import CATALOG, ModelSpec, find_spec, model_file
from platoon.config import load_config, save_config
from platoon.downloader import DownloadError, download, is_installed
from platoon.reasoning import (
    DEFAULT_LEVEL,
    LEVELS,
    is_valid_level,
    max_tokens,
    thinking_directive,
)
from platoon import ui
from platoon.agent import run_agent
from platoon.control import Control, Watcher
from platoon.permissions import Decision, Permissions, Request, Tier
from platoon.rules import load_rules, rules_path
from platoon.tasks import Tasks
from platoon.tools import ToolRunner

LoaderFn = Callable[[Path], Any]  # path -> runtime with .stream(messages, max_tokens)


@dataclass
class IO:
    write: Callable[[str], None]  # print without newline (used for progress)
    ask: Callable[[str], str]  # prompt and read one line
    secret: Callable[[str], str] = getpass.getpass  # prompt with hidden input

    def say(self, text: str = "") -> None:
        self.write(text + "\n")


def qwen_models() -> list[ModelSpec]:
    """Every catalog entry is a Qwen model; `switch qwen` lists them all."""
    return list(CATALOG)


class Session:
    def __init__(
        self,
        io: IO,
        loader: LoaderFn,
        download_fn: Callable[..., None] = download,
        tasks: Tasks | None = None,
        workspace: Path | None = None,
    ) -> None:
        self.io = io
        self.workspace = (workspace or Path.cwd()).resolve()
        self.control = Control()
        self._loader = loader
        self._download = download_fn
        self.tasks = tasks or Tasks(io.write, interactive=False)
        self.runtime: Any | None = None
        self.active: ModelSpec | None = None
        saved = load_config().get("reasoning", DEFAULT_LEVEL)
        self.reasoning: str = saved if is_valid_level(saved) else DEFAULT_LEVEL

    # ---- startup -------------------------------------------------------

    def load_path(self, path: Path) -> None:
        """Load an arbitrary .gguf file given with --model (not in the catalog)."""
        self.runtime = None
        self.active = None
        with self.tasks.run(f"Loading {path.name}", live=True):
            self.runtime = self._loader(path)
        self._announce_vision_status()

    def _announce_vision_status(self) -> None:
        if getattr(self.runtime, "vision_enabled", False):
            self.io.say("Vision: enabled (MTMD projector loaded).")
        else:
            self.io.say("Vision: unavailable (no matching mmproj projector found).")

    def restore_last_model(self) -> None:
        """Load the model chosen last time, if it is still installed."""
        spec = find_spec(str(load_config().get("active_model", "")))
        if spec and is_installed(spec):
            self._load(spec)

    # ---- replies -------------------------------------------------------

    @property
    def reply_max_tokens(self) -> int:
        return max_tokens(self.reasoning)

    def prepare_messages(self, history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Copy the history, adding the thinking switch to the last user turn.
        The stored history is not changed."""
        directive = thinking_directive(self.active.id if self.active else "", self.reasoning)
        messages = [dict(m) for m in history]
        if directive:
            for m in reversed(messages):
                if m["role"] == "user":
                    m["content"] += directive
                    break
        return messages

    # ---- reasoning command ----------------------------------------------

    def reasoning_command(self, args: list[str]) -> None:
        if not args:
            self.io.say(
                f"Reasoning amount: {self.reasoning} (up to {self.reply_max_tokens} tokens per reply). "
                "Options: low, medium, high."
            )
            return
        level = args[0].lower()
        if not is_valid_level(level):
            self.io.say("Choose low, medium or high.")
            return
        self.reasoning = level
        save_config({"reasoning": level})
        self.io.say(f"Reasoning amount set to {level} (up to {LEVELS[level]} tokens per reply).")

    def _activity_event(self, event: dict[str, Any]) -> None:
        """Render the agent's observable work; model-private reasoning is not logged."""
        kind = event.get("event")
        step = event.get("step")
        prefix = f"  [{step}] " if step is not None else "  "
        if kind == "task_started":
            self.io.say(f"Activity: {event.get('task', 'Task started')}")
        elif kind == "model_started":
            self.io.say(f"{prefix}Model is processing the task...")
        elif kind == "model_finished":
            detail = f"{event.get('duration', 0):.1f}s"
            if event.get("response_kind") == "tool":
                self.io.say(f"{prefix}Model selected tool: {event.get('requested_tool')} ({detail})")
            else:
                self.io.say(f"{prefix}Model returned {event.get('response_kind')} ({detail})")
        elif kind == "invalid_response":
            self.io.say(f"{prefix}Model response needs correction: {event.get('response', '')}")
        elif kind == "tool_started":
            self.io.say(f"{prefix}Running {event.get('tool')} {event.get('args', {})}")
        elif kind == "tool_finished":
            self.io.say(
                f"{prefix}{event.get('tool')} {event.get('status')} "
                f"in {event.get('duration', 0):.1f}s"
            )
            result = event.get("result", "")
            if result:
                self.io.say(f"      Result: {result}")
        elif kind == "model_failed":
            self.io.say(f"{prefix}Model failed: {event.get('error', 'unknown error')}")
        elif kind == "task_completed":
            self.io.say(f"  Task completed in {event.get('duration', 0):.1f}s")
        elif kind == "task_failed":
            self.io.say(f"  Task stopped: {event.get('reason', 'unknown reason')}")
        elif kind == "task_stopped":
            self.io.say(f"  {event.get('reason', 'Task stopped')}")

    # ---- permissions, rules and the agent ------------------------------

    @staticmethod
    def _needs_tools(task: str) -> bool:
        """Recognize requests that explicitly ask Platoon to take an action.

        Ordinary conversation must not enter the strict tool-call protocol:
        small local models otherwise spend several turns trying to format a
        greeting or question as a tool call.
        """
        return bool(re.search(
            r"\\b(create|make|build|write|edit|modify|change|fix|debug|run|execute|"
            r"install|uninstall|download|upload|open|launch|start|close|quit|click|"
            r"type|enter|press|move|drag|scroll|search|find|look up|browse|read|"
            r"list|delete|remove|rename|copy|move|commit|push|pull|merge|deploy|"
            r"compile|test|check|inspect|analyze|generate|save|send|submit)\\b",
            task,
            re.IGNORECASE,
        ))

    def _chat(self, task: str) -> None:
        """Answer a conversational turn with one normal chat completion."""
        runtime = self.runtime
        self.io.say("Thinking...")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Platoon, a helpful local AI assistant. Answer the user's "
                    "message naturally and directly. This is ordinary conversation, "
                    "not a computer-use task. Do not call tools, output JSON, or use "
                    "DONE markers. Keep simple greetings and questions concise."
                ),
            },
            {"role": "user", "content": task},
        ]
        messages = self.prepare_messages(messages)
        try:
            reply = runtime.complete(messages, max_tokens=min(self.reply_max_tokens, 512))
        except Exception as exc:
            self.io.say(f"Chat response failed: {type(exc).__name__}: {exc}")
            return
        reply = reply.strip()
        self.io.say(reply or "The model returned an empty response. Try again or check the model installation.")

    def _load_granted(self) -> Tier:
        saved = load_config().get("granted_tier")
        if isinstance(saved, int) and 1 <= saved <= 4:
            return Tier(saved)
        return Tier(load_rules().granted_tier)

    def permissions_command(self, args: list[str]) -> None:
        if args[:1] == ["grant"] and len(args) == 2 and args[1] in ("1", "2", "3", "4"):
            tier = Tier(int(args[1]))
            save_config({"granted_tier": int(tier)})
            self.io.say(f"Granted tier {int(tier)}: {tier.label}.")
            return
        granted = self._load_granted()
        self.io.say(f"Granted tier {int(granted)}: {granted.label}.")
        for t in Tier:
            if t > granted:
                self.io.say(f"  tier {int(t)} ({t.label}) must be approved each time it is needed")
        self.io.say("Change it with `permissions grant <1-4>`.")

    def rules_command(self) -> None:
        rules = load_rules()
        self.io.say(f"Rules file: {rules_path()}")
        self.io.say(f"Commands that run without asking in the project: {', '.join(sorted(rules.project_commands))}")
        self.io.say(f"GitHub: {rules.github}")
        self.io.say("Edit the file to change these. Blocked commands are never allowed.")

    def _ask_approval(self, req: Request) -> Decision:
        tier = f"tier {int(req.tier)}" if req.tier is not None else "GitHub"
        self.io.say(f"Permission needed ({tier}): {req.action}: {req.detail}")
        answer = self.io.ask("[1] allow for this session  [2] allow once  [3] deny: ").strip()
        if answer == "1":
            return Decision.ALLOW_SESSION
        if answer == "2":
            return Decision.ALLOW_ONCE
        return Decision.DENY

    def request(self, task: str) -> None:
        if self.runtime is None:
            self.io.say("No model loaded. Type `switch qwen` first.")
            return
        if not task.strip():
            self.io.say("Please enter a request.")
            return
        if not self._needs_tools(task):
            self._chat(task)
            return

        rules = load_rules()
        granted = self._load_granted()
        approver = ui.ask_gui if ui.gui_available() else self._ask_approval
        perms = Permissions(granted, approver=approver)
        tools = ToolRunner(self.workspace, perms, rules, control=self.control)
        runtime = self.runtime

        banner = watcher = None
        self.control.enable_ai()
        try:
            if granted >= Tier.SCREEN:
                banner = ui.Banner(self.control)
                banner.start()
                watcher = self._start_watcher()

            # Capture an initial image only for explicit screen-description
            # questions. Other tasks request live_view lazily if it is actually
            # needed, avoiding image encoding and vision context on every prompt.
            live_image = None
            asks_about_screen = bool(
                re.search(
                    r"\b(what|describe|see|show|visible|displayed)\b.*\b(screen|desktop)\b|"
                    r"\b(screen|desktop)\b.*\b(what|describe|see|show|visible|displayed)\b",
                    task, re.I,
                )
            )
            if granted >= Tier.SCREEN and asks_about_screen:
                try:
                    tools.start_live_view()
                    live_image = tools.live_view()
                except Exception as exc:
                    self.io.say(f"Live screen view unavailable: {exc}")

            def generate(messages):
                # Image descriptions should be short; limiting their output
                # prevents verbose repetition and reduces CPU inference time.
                last_content = messages[-1].get("content") if messages else None
                has_image = isinstance(last_content, list) and any(
                    isinstance(part, dict) and part.get("type") == "image_url"
                    for part in last_content
                )
                limit = 256 if has_image else min(self.reply_max_tokens, 1024)
                return runtime.complete(messages, max_tokens=limit)

            with self.tasks.run(f'Processing "{task[:60]}"', live=False):
                summary = run_agent(
                    task, generate, tools, self.workspace, self.io.say,
                    should_stop=lambda: self.control.stop_requested,
                    initial_image=live_image,
                    on_activity=self._activity_event,
                )
        except Exception as exc:
            self.io.say(f"The agent stopped: {exc}")
            return
        finally:
            tools.stop_live_view()
            self.control.disable_ai()
            if watcher is not None:
                watcher.stop()
            if banner is not None:
                banner.stop()
        self.io.say(f"Result: {summary}")

    def _start_watcher(self) -> Watcher | None:
        try:
            from pynput.mouse import Controller
            mouse = Controller()
        except Exception:
            return None  # screen tools report the problem when used
        watcher = Watcher(self.control, position=lambda: tuple(mouse.position))
        watcher.start()
        return watcher

    # ---- GitHub command -------------------------------------------------

    def github_command(self, args: list[str]) -> None:
        sub = args[0].lower() if args else "status"
        if sub == "login":
            self._github_login()
        elif sub == "client" and len(args) == 2:
            github.set_client_id(args[1])
            self.io.say("Saved the GitHub OAuth client ID. Type `github login` and choose s to sign in.")
        elif sub == "status":
            self._github_status()
        elif sub == "logout":
            github.clear_token()
            self.io.say("Disconnected from GitHub. The saved token was removed.")
        else:
            self.io.say("usage: github login | github status | github logout | github client <id>")

    def _github_login(self) -> None:
        choice = self.io.ask(
            "Sign in with your browser [s], or paste a personal access token [t]? "
        ).strip().lower()
        if choice in ("s", "sign in", "signin", "browser"):
            self._github_browser_login()
        elif choice in ("t", "token"):
            self._github_token_login()
        else:
            self.io.say("Cancelled.")

    def _github_browser_login(self) -> None:
        cid = github.client_id()
        if not cid:
            self.io.say(
                "Browser sign-in needs a GitHub OAuth App client ID with Device Flow enabled. "
                "Create one at https://github.com/settings/developers, then type "
                "`github client <id>`. Or paste a token with `github login` and t."
            )
            return
        try:
            with self.tasks.run("Starting GitHub sign-in", live=True):
                info = github.start_device_flow(cid)
        except github.GitHubError as exc:
            self.io.say(str(exc))
            return
        url = info.get("verification_uri") or "https://github.com/login/device"
        self.io.say(f"Enter this code on GitHub: {info['user_code']}")
        self.io.say(f"Opening {url} ...")
        try:
            webbrowser.open(url)
        except Exception:
            pass  # no browser here: the link above is enough
        try:
            with self.tasks.run("Waiting for you to approve in the browser", live=True):
                token = github.poll_for_token(
                    cid,
                    info["device_code"],
                    int(info.get("interval", 5)),
                    int(info.get("expires_in", 900)),
                )
                login = github.verify_token(token)
        except github.GitHubError as exc:
            self.io.say(str(exc))
            return
        where = github.save_token(token)
        self.io.say(f"Connected as {login}. Token stored in {where}.")

    def _github_token_login(self) -> None:
        self.io.say(
            "Create a fine-grained token at https://github.com/settings/personal-access-tokens "
            "with read and write access to the repositories you want Platoon to use."
        )
        token = self.io.secret("Paste the token (input is hidden): ").strip()
        if not token:
            self.io.say("Cancelled.")
            return
        try:
            with self.tasks.run("Checking the token with GitHub", live=True):
                login = github.verify_token(token)
        except github.GitHubError as exc:
            self.io.say(str(exc))
            return
        where = github.save_token(token)
        self.io.say(f"Connected as {login}. Token stored in {where}.")

    def _github_status(self) -> None:
        token = github.load_token()
        if not token:
            self.io.say("Not connected to GitHub. Type `github login`.")
            return
        try:
            with self.tasks.run("Checking the GitHub connection", live=True):
                login = github.verify_token(token)
        except github.GitHubError as exc:
            self.io.say(f"The saved token didn't work: {exc}")
            return
        self.io.say(f"Connected as {login}.")

    # ---- switch command ------------------------------------------------

    def switch(self, args: list[str]) -> None:
        if not args:
            self._show_status()
            return
        if [a.lower() for a in args] == ["qwen"]:
            self._pick_number(qwen_models())
            return
        spec = find_spec(" ".join(args))
        if spec is None:
            self.io.say("Unknown model. Type `switch qwen` to see the list.")
            return
        self._activate(spec)

    def _show_status(self) -> None:
        if self.active:
            self.io.say(f"Active model: {self.active.label}")
        else:
            self.io.say("No model loaded.")
        self.io.say("Type `switch qwen` to choose one.")

    def _pick_number(self, specs: list[ModelSpec]) -> None:
        self.io.say("Which one?")
        for i, spec in enumerate(specs, 1):
            mark = " [installed]" if is_installed(spec) else ""
            self.io.say(f"  {i}. {spec.label}  (~{spec.size_gb:.1f} GB){mark}")
        answer = self.io.ask("Type a number, or q to cancel: ").strip().lower()
        if answer in ("", "q", "cancel"):
            self.io.say("Cancelled.")
            return
        if not answer.isdigit() or not 1 <= int(answer) <= len(specs):
            self.io.say(f"Please enter a number from 1 to {len(specs)}.")
            return
        self._activate(specs[int(answer) - 1])

    def _activate(self, spec: ModelSpec) -> None:
        if not is_installed(spec):
            answer = self.io.ask(
                f"{spec.label} (~{spec.size_gb:.1f} GB) hasn't been downloaded. "
                "Download it now? [y/N]: "
            ).strip().lower()
            if answer not in ("y", "yes"):
                self.io.say("Cancelled. Nothing was downloaded.")
                return
            try:
                with self.tasks.run(f"Downloading {spec.label}"):
                    self._download(spec, progress=self._show_progress)
            except DownloadError as exc:
                self.io.say(f"Download failed: {exc}")
                return
        self._load(spec)

    def _show_progress(self, done: int, total: int) -> None:
        if total:
            pct = done * 100 // total
            self.io.write(f"\r  {pct:3d}%  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
        else:
            self.io.write(f"\r  {done / 1e9:.2f} GB")

    def _load(self, spec: ModelSpec) -> None:
        self.runtime = None  # free the previous model before loading the next
        self.active = None
        try:
            with self.tasks.run(f"Loading {spec.label}", live=True):
                self.runtime = self._loader(model_file(spec))
        except Exception as exc:  # llama.cpp raises a variety of errors
            self.io.say(f"Could not load {spec.label}: {exc}")
            return
        self.active = spec
        save_config({"active_model": spec.id})
        self.io.say(f"Now using {spec.label}.")
        self._announce_vision_status()
