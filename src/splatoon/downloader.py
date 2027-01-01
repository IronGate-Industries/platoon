"""Download Qwen GGUF files from Hugging Face into the local models folder.

Downloads write to `<name>.part` and are renamed when complete, so an
interrupted download never looks installed. A later attempt resumes the
partial file with an HTTP Range request when the server supports it.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from collections.abc import Callable

from splatoon.catalog import HF_BASE, ModelSpec, model_dir

CHUNK = 1024 * 1024
ProgressFn = Callable[[int, int], None]  # (bytes_done, bytes_total_or_0)


class DownloadError(RuntimeError):
    pass


def is_installed(spec: ModelSpec) -> bool:
    folder = model_dir(spec)
    return all((folder / f.name).is_file() for f in spec.files)


def download(spec: ModelSpec, progress: ProgressFn | None = None, base: str = HF_BASE) -> None:
    folder = model_dir(spec)
    folder.mkdir(parents=True, exist_ok=True)
    for f in spec.files:
        dest = folder / f.name
        if not dest.is_file():
            _fetch(spec.url(f.name, base), dest, progress)


def _fetch(url: str, dest, progress: ProgressFn | None) -> None:
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "splatoon/0.1"}
    if start:
        headers["Range"] = f"bytes={start}-"
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and start:  # the partial file already holds every byte
            os.replace(part, dest)
            return
        raise DownloadError(f"server returned HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise DownloadError(f"network error: {exc.reason}") from exc

    with resp:
        if start and resp.status != 206:  # server ignored Range: start over
            start = 0
        remaining = int(resp.headers.get("Content-Length") or 0)
        total = start + remaining if remaining else 0
        done = start
        with open(part, "ab" if start else "wb") as out:
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)

    if total and done != total:
        raise DownloadError("connection dropped before the download finished; run switch again to resume")
    os.replace(part, dest)
