"""Connect Splatoon to GitHub: browser sign-in (device flow) or a personal access token.

Browser sign-in shows a short code, opens github.com/login/device, and waits
while you approve the code in the browser. It needs a GitHub OAuth App client
ID with "Enable Device Flow" turned on. The client ID is public, so it is
stored in the config file rather than the keychain.

Tokens are checked against the GitHub API before they are saved. They are kept
in the OS keychain when the optional `keyring` package is installed, and
otherwise in a file in the user's data directory, readable only by that user
on Unix-like systems.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from splatoon.catalog import data_dir
from splatoon.config import load_config, save_config

API = "https://api.github.com"
DEVICE_CODE_URL = "https://github.com/login/device/code"
TOKEN_URL = "https://github.com/login/oauth/access_token"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
CLIENT_ID_ENV = "SPLATOON_GITHUB_CLIENT_ID"
# Public OAuth App client ID for browser sign-in (Device Flow enabled). Not a secret.
DEFAULT_CLIENT_ID = "Ov23li5wjN3wy193IFFa"
SCOPE = "repo"
KEYRING_SERVICE = "splatoon"
KEYRING_ACCOUNT = "github"


class GitHubError(RuntimeError):
    pass


def token_file():
    return data_dir() / "github_token"


# ---- client ID -----------------------------------------------------------------


def client_id() -> str | None:
    """Environment, then the saved setting, then the built-in OAuth App ID."""
    return (os.environ.get(CLIENT_ID_ENV)
            or load_config().get("github_client_id")
            or DEFAULT_CLIENT_ID or None)


def set_client_id(value: str) -> None:
    save_config({"github_client_id": value.strip()})


# ---- HTTP helpers ----------------------------------------------------------------


def _request(url: str, *, data: dict | None = None, headers: dict | None = None) -> dict:
    all_headers = {"Accept": "application/json", "User-Agent": "splatoon/0.1"}
    all_headers.update(headers or {})
    body = None
    if data is not None:
        body = urllib.parse.urlencode(data).encode()
        all_headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=body, headers=all_headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as exc:
        raise GitHubError(f"GitHub returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise GitHubError(f"network error: {exc.reason}") from exc
    if not isinstance(payload, dict):
        raise GitHubError("unexpected response from GitHub")
    return payload


# ---- browser sign-in (device flow) ----------------------------------------------


def start_device_flow(cid: str, post: Callable[..., dict] = _request) -> dict:
    """Ask GitHub for a device and user code. Returns the fields needed to poll."""
    info = post(DEVICE_CODE_URL, data={"client_id": cid, "scope": SCOPE})
    if "error" in info or "device_code" not in info:
        raise GitHubError(info.get("error_description") or "GitHub did not start sign-in")
    return info


def poll_for_token(
    cid: str,
    device_code: str,
    interval: int,
    expires_in: int,
    post: Callable[..., dict] = _request,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Wait until the user approves the code, then return the access token."""
    deadline = clock() + expires_in
    wait = max(1, interval)
    while clock() < deadline:
        sleep(wait)
        result = post(
            TOKEN_URL,
            data={"client_id": cid, "device_code": device_code, "grant_type": DEVICE_GRANT},
        )
        if "access_token" in result:
            return str(result["access_token"])
        error = result.get("error")
        if error == "authorization_pending":
            continue
        if error == "slow_down":
            wait += 5
            continue
        if error == "expired_token":
            raise GitHubError("the code expired before it was approved. Start sign-in again.")
        if error == "access_denied":
            raise GitHubError("sign-in was cancelled in the browser.")
        raise GitHubError(result.get("error_description") or f"sign-in failed ({error})")
    raise GitHubError("the code expired before it was approved. Start sign-in again.")


# ---- token API ---------------------------------------------------------------------


def verify_token(token: str, api: str = API) -> str:
    """Return the GitHub login that owns `token`. Raises GitHubError if it is rejected."""
    try:
        data = _request(
            f"{api}/user",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
    except GitHubError as exc:
        if "HTTP 401" in str(exc):
            raise GitHubError("GitHub rejected that token (HTTP 401). Create a new one and try again.") from exc
        raise
    login = data.get("login")
    if not login:
        raise GitHubError("unexpected response from GitHub")
    return str(login)


def save_token(token: str) -> str:
    """Store the token. Returns a human-readable place it was stored."""
    try:
        import keyring

        keyring.set_password(KEYRING_SERVICE, KEYRING_ACCOUNT, token)
        return "the system keychain"
    except Exception:  # keyring not installed, or no usable backend
        path = token_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return str(path)


def load_token() -> str | None:
    try:
        import keyring

        value = keyring.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
        if value:
            return value
    except Exception:
        pass
    path = token_file()
    if path.is_file():
        return path.read_text(encoding="utf-8").strip() or None
    return None


def clear_token() -> None:
    try:
        import keyring

        keyring.delete_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
    except Exception:
        pass
    try:
        token_file().unlink()
    except OSError:
        pass
