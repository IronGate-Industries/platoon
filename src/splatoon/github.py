"""Connect Splatoon to GitHub with a personal access token.

The token is checked against the GitHub API before it is saved. It is kept
in the OS keychain when the optional `keyring` package is installed.
Otherwise it goes in a file in the user's data directory. On Windows that
file is readable only by the current user's account, by default.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from splatoon.catalog import data_dir

API = "https://api.github.com"
KEYRING_SERVICE = "splatoon"
KEYRING_ACCOUNT = "github"


class GitHubError(RuntimeError):
    pass


def token_file():
    return data_dir() / "github_token"


def verify_token(token: str, api: str = API) -> str:
    """Return the GitHub login that owns `token`. Raises GitHubError if it is rejected."""
    req = urllib.request.Request(
        f"{api}/user",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "splatoon/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise GitHubError("GitHub rejected that token (HTTP 401). Create a new one and try again.") from exc
        raise GitHubError(f"GitHub returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise GitHubError(f"network error: {exc.reason}") from exc
    login = data.get("login") if isinstance(data, dict) else None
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
