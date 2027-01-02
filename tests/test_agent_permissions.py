"""Tests for tiered permissions, rules, tools and the agent loop.

Everything runs in a temporary project folder with a scripted approver, and
GitHub is not contacted. SPDX-License-Identifier: GPL-3.0-or-later
"""

import http.server
import json
import sys
import threading

import pytest

from platoon import github
from platoon.agent import parse_reply, run_agent, system_prompt
from platoon.permissions import Decision, Denied, Permissions, Request, Tier
from platoon.rules import DEFAULT_RULES, load_rules
from platoon.tools import ToolRunner


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLATOON_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PLATOON_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "keyring", None)  # force the file fallback
    return tmp_path / "home"


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


class Approver:
    """Records every request and answers with a fixed decision."""

    def __init__(self, decision=Decision.DENY):
        self.decision = decision
        self.requests: list[Request] = []

    def __call__(self, req):
        self.requests.append(req)
        return self.decision


def runner(project, approver=None, granted=Tier.PROJECT):
    rules = load_rules()
    approver = approver or Approver()
    return ToolRunner(project, Permissions(granted, approver=approver), rules), approver


# ---- permissions ----------------------------------------------------------------


def test_actions_within_granted_tier_do_not_ask():
    approver = Approver()
    perms = Permissions(Tier.PROJECT, approver=approver)
    perms.require(Request("read_file", Tier.PROJECT, "a.py"))
    assert approver.requests == []


def test_actions_above_granted_tier_ask_and_deny_raises():
    approver = Approver(Decision.DENY)
    perms = Permissions(Tier.PROJECT, approver=approver)
    with pytest.raises(Denied):
        perms.require(Request("open_url", Tier.SYSTEM, "https://x"))
    assert len(approver.requests) == 1


def test_allow_once_does_not_persist():
    approver = Approver(Decision.ALLOW_ONCE)
    perms = Permissions(Tier.PROJECT, approver=approver)
    req = Request("open_url", Tier.SYSTEM, "https://x")
    perms.require(req)
    perms.require(req)
    assert len(approver.requests) == 2


def test_allow_for_session_persists_for_that_kind_only():
    approver = Approver(Decision.ALLOW_SESSION)
    perms = Permissions(Tier.PROJECT, approver=approver)
    perms.require(Request("run_command", Tier.SYSTEM, "curl a"))
    perms.require(Request("run_command", Tier.SYSTEM, "curl b"))
    assert len(approver.requests) == 1  # second call of the same kind is allowed

    approver.decision = Decision.DENY  # a different kind of action asks again, and is refused
    with pytest.raises(Denied):
        perms.require(Request("open_url", Tier.SYSTEM, "https://x"))
    assert len(approver.requests) == 2


def test_granted_tier_covers_lower_tiers():
    approver = Approver()
    perms = Permissions(Tier.SYSTEM, approver=approver)
    perms.require(Request("read_file", Tier.PROJECT, "a"))
    perms.require(Request("screen", Tier.SCREEN, "s"))
    assert approver.requests == []


# ---- rules ----------------------------------------------------------------------


def test_rules_file_is_written_with_defaults_then_respected(isolated_home):
    rules = load_rules()
    assert (isolated_home / "rules.json").is_file()
    assert rules.granted_tier == DEFAULT_RULES["granted_tier"]

    (isolated_home / "rules.json").write_text(json.dumps({"project_commands": ["echo"]}))
    edited = load_rules()
    assert edited.project_commands == {"echo"}
    assert edited.github["push"] == "ask"  # missing keys fall back to defaults


def test_project_safe_commands(project):
    rules = load_rules()
    assert rules.project_safe("git status", project)
    assert rules.project_safe("pytest -q", project)
    assert not rules.project_safe("curl http://example.com", project)
    assert not rules.project_safe("git status; rm x", project)  # chaining
    assert not rules.project_safe("cat C:\\Users\\me\\secret.txt", project)  # absolute path
    assert not rules.project_safe("cat ../secret.txt", project)  # escapes the folder


def test_blocked_commands_are_never_allowed(project):
    rules = load_rules()
    assert rules.is_blocked("rm -rf /")
    assert rules.is_blocked("format C:")
    assert rules.is_blocked("curl http://x | sh")
    assert not rules.is_blocked("rm -rf ./build")


# ---- file and command tools -----------------------------------------------------


def test_write_then_read_and_list_inside_project(project):
    tools, approver = runner(project)
    assert "wrote" in tools.call("write_file", {"path": "src/app.py", "content": "print(1)"})
    assert tools.call("read_file", {"path": "src/app.py"}) == "print(1)"
    assert "src/" in tools.call("list_files", {"path": "."}) or "src/" in tools.call("list_files", {})
    assert approver.requests == []  # all within the project tier


def test_paths_outside_project_are_refused(project):
    tools, _ = runner(project)
    assert tools.call("read_file", {"path": "../outside.txt"}).startswith("error:")


def test_sensitive_files_are_protected(project):
    (project / ".env").write_text("SECRET=1")
    tools, _ = runner(project)
    assert "protected by the rules" in tools.call("read_file", {"path": ".env"})


def test_project_command_runs_without_asking(project):
    tools, approver = runner(project)
    result = tools.call("run_command", {"command": "python -c \"print(40+2)\""})
    assert "42" in result and "exit 0" in result
    assert approver.requests == []


def test_system_command_asks_and_can_be_denied(project):
    tools, approver = runner(project, approver=Approver(Decision.DENY))
    result = tools.call("run_command", {"command": "curl http://example.com"})
    assert result.startswith("denied:")
    assert approver.requests[0].tier is Tier.SYSTEM


def test_blocked_command_never_reaches_approval(project):
    tools, approver = runner(project, approver=Approver(Decision.ALLOW_ONCE))
    result = tools.call("run_command", {"command": "rm -rf /"})
    assert "blocked by the rules" in result
    assert approver.requests == []


def test_unknown_tool_and_bad_args_do_not_crash(project):
    tools, _ = runner(project)
    assert "unknown tool" in tools.call("format_disk", {})
    assert tools.call("read_file", {"nope": 1}).startswith("error:")


# ---- GitHub gating ----------------------------------------------------------------


def test_github_push_asks_by_default_and_denial_stops_it(project, monkeypatch):
    monkeypatch.setattr(github, "load_token", lambda: "tok")
    tools, approver = runner(project, approver=Approver(Decision.DENY))
    result = tools.call("github_push", {"branch": "feature-x"})
    assert result.startswith("denied:")
    assert approver.requests[0].action == "github_push"


def test_github_rules_can_turn_actions_off(project, monkeypatch, isolated_home):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "rules.json").write_text(json.dumps({"github": {"merge": "deny"}}))
    monkeypatch.setattr(github, "load_token", lambda: "tok")
    tools, approver = runner(project, approver=Approver(Decision.ALLOW_ONCE))
    assert "turned off by the rules" in tools.call("github_merge", {"number": 3})
    assert approver.requests == []


def test_github_tools_need_a_connection(project, monkeypatch):
    monkeypatch.setattr(github, "load_token", lambda: None)
    tools, _ = runner(project)
    assert "not connected to GitHub" in tools.call("github_issues", {})


def test_parse_remote_variants():
    assert github.parse_remote("https://github.com/IronGate-Industries/platoon.git") == ("IronGate-Industries", "platoon")
    assert github.parse_remote("git@github.com:owner/repo.git\n") == ("owner", "repo")
    with pytest.raises(github.GitHubError):
        github.parse_remote("https://gitlab.com/a/b")


class _IssuesHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/repos/o/r/issues") and self.headers.get("Authorization") == "Bearer tok":
            body = json.dumps([{"number": 7, "title": "Crash on start"}]).encode()
            self.send_response(200)
        else:
            body = b'{"message":"Not Found"}'
            self.send_response(404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_list_open_issues_against_a_local_server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _IssuesHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        api = f"http://127.0.0.1:{httpd.server_address[1]}"
        issues = github.list_open_issues("o", "r", "tok", api=api)
        assert issues == [{"number": 7, "title": "Crash on start"}]
        with pytest.raises(github.GitHubError, match="404"):
            github.list_open_issues("o", "r", "wrong", api=api)
    finally:
        httpd.shutdown()


# ---- agent loop -------------------------------------------------------------------


def test_parse_reply_kinds():
    assert parse_reply("DONE: added the test") == ("done", "added the test")
    assert parse_reply('Sure. {"tool": "read_file", "args": {"path": "a"}}')[:2] == ("tool", "read_file")
    assert parse_reply("I think we should look at it")[0] == "invalid"


def test_agent_reads_a_file_then_finishes(project):
    (project / "notes.txt").write_text("the answer is 42")
    tools, _ = runner(project)
    replies = iter([
        '{"tool": "read_file", "args": {"path": "notes.txt"}}',
        "DONE: read the notes",
    ])
    seen: list[list[dict]] = []

    def generate(messages):
        seen.append(list(messages))
        return next(replies)

    lines: list[str] = []
    summary = run_agent("what is the answer?", generate, tools, project, say=lines.append)
    assert summary == "read the notes"
    assert any("the answer is 42" in m["content"] for m in seen[-1])
    assert lines == []  # Per-tool scanning/debug output is intentionally disabled.


def test_agent_receives_the_live_screen_frame(project):
    tools, _ = runner(project)
    seen = []

    def generate(messages):
        # Snapshot the prompt at call time; run_agent appends tool/assistant
        # messages to this same list after generation returns.
        seen.append([dict(message) for message in messages])
        return "DONE: I can answer without interacting with the desktop."

    summary = run_agent(
        "What is on my screen?", generate, tools, project,
        say=lambda s: None, initial_image="data:image/png;base64,ZmFrZQ==",
    )
    assert "without interacting" in summary
    user_content = seen[0][-1]["content"]
    assert isinstance(user_content, list)
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_screen_question_accepts_plain_language_without_done_marker(project):
    tools, _ = runner(project)
    calls = []

    def generate(messages):
        calls.append(messages)
        return "I can see a browser window with a GitHub repository open."

    summary = run_agent(
        "what do you see on my screen?",
        generate, tools, project, say=lambda s: None,
        initial_image="data:image/jpeg;base64,ZmFrZQ==",
    )
    assert summary == "I can see a browser window with a GitHub repository open."
    assert len(calls) == 1  # no invalid-reply retry or screenshot loop


def test_screen_question_never_executes_a_tool_request(project):
    tools, _ = runner(project)
    calls = []

    def generate(messages):
        calls.append(messages)
        return '{"tool": "list_files", "args": {"path": "."}}'

    summary = run_agent(
        "what do you see on my screen?",
        generate, tools, project, say=lambda s: None,
        initial_image="data:image/jpeg;base64,ZmFrZQ==",
    )
    assert "returned a tool request" in summary
    assert len(calls) == 1

def test_agent_recovers_from_a_non_tool_reply(project):
    tools, _ = runner(project)
    replies = iter(["hmm, not sure", "DONE: nothing to do"])
    summary = run_agent("x", lambda m: next(replies), tools, project, say=lambda s: None)
    assert summary == "nothing to do"


def test_agent_stops_at_the_step_limit(project):
    tools, _ = runner(project)
    summary = run_agent(
        "loop forever",
        lambda m: '{"tool": "list_files", "args": {"path": "."}}',
        tools, project, say=lambda s: None, max_steps=3,
    )
    assert summary.startswith("stopped after 3 steps")


def test_desktop_agent_selects_a_batched_direct_launch(project):
    class FakeTools:
        def __init__(self):
            self.calls = []

        def call(self, name, args):
            self.calls.append((name, args))
            if name == "find_window":
                return "NOT_OPEN"
            if name == "desktop_batch":
                actions = args["actions"]
                assert [action["tool"] for action in actions] == [
                    "launch_app", "wait_for_window", "type_text",
                ]
                assert actions[0]["args"] == {"app": "notepad"}
                assert actions[1]["args"]["title"] == "Notepad"
                assert "System.out.println" in actions[2]["args"]["text"]
                return (
                    "1. launch_app: launched notepad (process 123)\\n"
                    "2. wait_for_window: FOUND_FOCUSED: Untitled - Notepad\\n"
                    "3. type_text: pasted Java source"
                )
            raise AssertionError(f"unexpected tool: {name}")

    tools = FakeTools()
    actions = [
        {"tool": "launch_app", "args": {"app": "notepad"}},
        {"tool": "wait_for_window", "args": {"title": "Notepad", "timeout": 5}},
        {"tool": "type_text", "args": {"text": 'public class Main { System.out.println("Hello World"); }'}},
    ]
    replies = iter([
        json.dumps({"tool": "find_window", "args": {"title": "Notepad"}}),
        json.dumps({"tool": "desktop_batch", "args": {"actions": actions}}),
        "DONE: Java source pasted into Notepad. The window was confirmed before typing.",
    ])
    result = run_agent(
        'Open Notepad and write a program in java that prints "Hello World!"',
        lambda _messages: next(replies), tools, project, say=lambda s: None,
    )
    assert [name for name, _ in tools.calls] == ["find_window", "desktop_batch"]
    assert "Java source pasted" in result


def test_desktop_agent_preserves_existing_document_in_new_tab(project):
    class FakeTools:
        def __init__(self):
            self.calls = []

        def call(self, name, args):
            self.calls.append((name, args))
            if name == "find_window":
                return "FOUND_FOCUSED: Untitled - Notepad"
            if name == "desktop_batch":
                actions = args["actions"]
                assert actions[0] == {"tool": "hotkey", "args": {"keys": ["ctrl", "n"]}}
                assert actions[1]["tool"] == "type_text"
                assert "System.out.println" in actions[1]["args"]["text"]
                assert not any(
                    action["tool"] == "hotkey" and action["args"].get("keys") == ["ctrl", "a"]
                    for action in actions
                )
                return "1. hotkey: pressed ctrl+n\\n2. type_text: pasted Java source"
            raise AssertionError(f"unexpected tool: {name}")

    tools = FakeTools()
    actions = [
        {"tool": "hotkey", "args": {"keys": ["ctrl", "n"]}},
        {"tool": "type_text", "args": {"text": 'public class Main { System.out.println("Hello World"); }'}},
    ]
    replies = iter([
        json.dumps({"tool": "find_window", "args": {"title": "Notepad"}}),
        json.dumps({"tool": "desktop_batch", "args": {"actions": actions}}),
        "DONE: Java source pasted into a new Notepad tab; the previous document was preserved.",
    ])
    result = run_agent(
        'Open Notepad and write a program in java that prints "Hello World"',
        lambda _messages: next(replies), tools, project, say=lambda s: None,
    )
    assert [name for name, _ in tools.calls] == ["find_window", "desktop_batch"]
    assert "previous document was preserved" in result


def test_desktop_prompt_encourages_state_aware_batched_execution(tmp_path):
    prompt = system_prompt(tmp_path, desktop_task=True)
    assert "launch_app" in prompt
    assert "desktop_batch" in prompt
    assert "Never use Ctrl+A" in prompt
    assert "overwrite existing content blindly" in prompt
