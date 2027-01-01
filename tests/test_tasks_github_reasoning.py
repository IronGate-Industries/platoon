"""Tests for task progress lines, the reasoning amount, and GitHub login.

No network, model or terminal needed. SPDX-License-Identifier: GPL-3.0-or-later
"""

import http.server
import json
import sys
import threading

import pytest

from splatoon import github, reasoning
from splatoon.session import IO, Session
from splatoon.tasks import Tasks, format_elapsed


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLATOON_HOME", str(tmp_path / "home"))
    # Keep the OS keychain out of the tests: a None entry makes `import keyring` fail,
    # which forces the file fallback.
    monkeypatch.setitem(sys.modules, "keyring", None)
    return tmp_path / "home"


class Clock:
    """Returns the times it is given, so elapsed values are exact."""

    def __init__(self, *times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0)


class Out:
    def __init__(self):
        self.parts: list[str] = []

    def __call__(self, text):
        self.parts.append(text)

    @property
    def text(self):
        return "".join(self.parts)


# ---- task progress -------------------------------------------------------------


def test_format_elapsed_seconds_and_minutes():
    assert format_elapsed(0.04) == "0.0s"
    assert format_elapsed(12.34) == "12.3s"
    assert format_elapsed(65) == "1m 05s"
    assert format_elapsed(125.6) == "2m 06s"


def test_run_reports_start_and_total_time_when_not_interactive():
    out = Out()
    tasks = Tasks(out, interactive=False, clock=Clock(10.0, 12.5))
    with tasks.run("Answering"):
        pass
    assert out.text == "> Answering...\n[done] Answering in 2.5s\n"


def test_run_reports_failure_time_and_reraises():
    out = Out()
    tasks = Tasks(out, interactive=False, clock=Clock(0.0, 3.0))
    with pytest.raises(ValueError, match="boom"):
        with tasks.run("Loading model"):
            raise ValueError("boom")
    assert "[failed] Loading model after 3.0s" in out.text


def test_live_spinner_shows_elapsed_then_a_final_line():
    out = Out()
    tasks = Tasks(out, interactive=True, tick=0.01)
    with tasks.run("Planning", live=True):
        threading.Event().wait(0.05)  # give the spinner time to tick
    assert "Planning..." in out.text  # the spinner line was drawn
    assert out.text.endswith("[done] Planning in " + out.text.rsplit("in ", 1)[1])
    assert "[done] Planning in" in out.text


# ---- reasoning amount ------------------------------------------------------------


def test_reasoning_levels_map_to_token_budgets():
    assert reasoning.max_tokens("low") == 256
    assert reasoning.max_tokens("medium") == 1024
    assert reasoning.max_tokens("high") == 4096


def test_thinking_switch_only_for_qwen3():
    assert reasoning.thinking_directive("qwen3-8b", "low") == " /no_think"
    assert reasoning.thinking_directive("qwen3-8b", "high") == " /think"
    assert reasoning.thinking_directive("qwen2.5-coder-3b", "high") == ""


def make_session(answers=()):
    out = Out()
    ans = list(answers)
    io = IO(write=out, ask=lambda _p: ans.pop(0), secret=lambda _p: ans.pop(0))
    return Session(io, loader=lambda p: p, tasks=Tasks(out, interactive=False)), out


def test_reasoning_command_sets_and_persists_level():
    session, out = make_session()
    session.reasoning_command(["high"])
    assert session.reasoning == "high"
    assert session.reply_max_tokens == 4096
    assert "Reasoning amount set to high" in out.text

    # A new session loads the saved level.
    again, _ = make_session()
    assert again.reasoning == "high"


def test_reasoning_command_rejects_unknown_level():
    session, out = make_session()
    session.reasoning_command(["enormous"])
    assert session.reasoning == reasoning.DEFAULT_LEVEL
    assert "Choose low, medium or high." in out.text


def test_prepare_messages_adds_switch_without_changing_history():
    session, _ = make_session()
    session.active = type("S", (), {"id": "qwen3-4b"})()
    session.reasoning = "low"
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    sent = session.prepare_messages(history)
    assert sent[-1]["content"] == "hi /no_think"
    assert history[-1]["content"] == "hi"


# ---- GitHub ---------------------------------------------------------------------


class _GitHubHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/user" and self.headers.get("Authorization") == "Bearer good":
            body = json.dumps({"login": "octocat"}).encode()
            self.send_response(200)
        else:
            body = b'{"message":"Bad credentials"}'
            self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def github_api():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GitHubHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_verify_token_returns_login(github_api):
    assert github.verify_token("good", api=github_api) == "octocat"


def test_verify_token_rejects_bad_token(github_api):
    with pytest.raises(github.GitHubError, match="rejected that token"):
        github.verify_token("bad", api=github_api)


def test_token_round_trip_and_clear(isolated_home):
    github.save_token("good")
    assert github.load_token() == "good"
    assert (isolated_home / "github_token").stat().st_size > 0
    github.clear_token()
    assert github.load_token() is None


def test_github_login_verifies_then_saves(github_api, monkeypatch):
    real_verify = github.verify_token
    monkeypatch.setattr(github, "verify_token", lambda token: real_verify(token, api=github_api))
    session, out = make_session(answers=["t", "good"])
    session.github_command(["login"])
    assert "Connected as octocat" in out.text
    assert github.load_token() == "good"


def test_github_login_rejects_bad_token_and_saves_nothing(github_api, monkeypatch):
    real_verify = github.verify_token
    monkeypatch.setattr(github, "verify_token", lambda token: real_verify(token, api=github_api))
    session, out = make_session(answers=["t", "bad"])
    session.github_command(["login"])
    assert "rejected that token" in out.text
    assert github.load_token() is None


def test_github_status_when_not_connected():
    session, out = make_session()
    session.github_command(["status"])
    assert "Not connected to GitHub" in out.text


# ---- browser sign-in (device flow) ------------------------------------------------


def test_poll_waits_through_pending_and_slow_down():
    responses = [
        {"error": "authorization_pending"},
        {"error": "slow_down"},
        {"access_token": "gho_test"},
    ]
    sleeps: list[float] = []
    token = github.poll_for_token(
        "cid", "dev", interval=5, expires_in=900,
        post=lambda url, data: responses.pop(0),
        sleep=sleeps.append,
        clock=lambda: 0.0,
    )
    assert token == "gho_test"
    assert sleeps == [5, 5, 10]  # slow_down adds 5 seconds to the wait


def test_poll_reports_denied_and_expired():
    with pytest.raises(github.GitHubError, match="cancelled"):
        github.poll_for_token("cid", "d", 1, 60, post=lambda url, data: {"error": "access_denied"},
                              sleep=lambda s: None, clock=lambda: 0.0)
    with pytest.raises(github.GitHubError, match="expired"):
        github.poll_for_token("cid", "d", 1, 60, post=lambda url, data: {"error": "expired_token"},
                              sleep=lambda s: None, clock=lambda: 0.0)


def test_client_id_from_env_and_config(monkeypatch):
    monkeypatch.delenv("SPLATOON_GITHUB_CLIENT_ID", raising=False)
    assert github.client_id() == github.DEFAULT_CLIENT_ID
    github.set_client_id("Iv1.abc")
    assert github.client_id() == "Iv1.abc"
    monkeypatch.setenv("SPLATOON_GITHUB_CLIENT_ID", "Iv1.env")
    assert github.client_id() == "Iv1.env"


def test_browser_login_without_client_id_explains_setup(monkeypatch):
    monkeypatch.delenv("SPLATOON_GITHUB_CLIENT_ID", raising=False)
    monkeypatch.setattr(github, "DEFAULT_CLIENT_ID", "")
    session, out = make_session(answers=["s"])
    session.github_command(["login"])
    assert "needs a GitHub OAuth App client ID" in out.text


def test_browser_login_opens_link_polls_and_saves(monkeypatch):
    opened: list[str] = []
    monkeypatch.setenv("SPLATOON_GITHUB_CLIENT_ID", "Iv1.test")
    monkeypatch.setattr(github, "start_device_flow", lambda cid: {
        "device_code": "dev", "user_code": "ABCD-1234",
        "verification_uri": "https://github.com/login/device", "interval": 1, "expires_in": 60,
    })
    monkeypatch.setattr(github, "poll_for_token", lambda *a, **k: "gho_ok")
    monkeypatch.setattr(github, "verify_token", lambda token: "octocat")
    monkeypatch.setattr("splatoon.session.webbrowser.open", lambda url: opened.append(url) or True)

    session, out = make_session(answers=["s"])
    session.github_command(["login"])

    assert opened == ["https://github.com/login/device"]
    assert "ABCD-1234" in out.text
    assert "Connected as octocat" in out.text
    assert github.load_token() == "gho_ok"


def test_github_client_command_saves_id():
    session, out = make_session()
    session.github_command(["client", "Iv1.saved"])
    assert github.client_id() == "Iv1.saved"
