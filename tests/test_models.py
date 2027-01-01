"""Tests for the catalog, downloader, config and `switch` flow.

No network, model or GPU: downloads go to a local HTTP server and the
loader is a fake. SPDX-License-Identifier: GPL-3.0-or-later
"""

import functools
import http.server
import threading
from pathlib import Path

import pytest

from platoon import catalog
from platoon.catalog import CATALOG, ModelFile, ModelSpec, find_spec
from platoon.downloader import DownloadError, download, is_installed
from platoon.session import IO, Session


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PLATOON_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def server(tmp_path):
    """Serve files from tmp_path/www over HTTP, including Range requests."""
    www = tmp_path / "www"
    www.mkdir()
    handler = functools.partial(_QuietHandler, directory=str(www))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield www, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def tiny_spec(name="tiny.gguf", repo="org/tiny", size=5) -> ModelSpec:
    return ModelSpec(
        id="tiny",
        label="Tiny test model",
        repo=repo,
        files=(ModelFile(name, size),),
    )


# ---- catalog -----------------------------------------------------------------


def test_catalog_ids_are_unique_and_point_at_qwen_repos():
    ids = [s.id for s in CATALOG]
    assert len(ids) == len(set(ids))
    assert all(s.repo.startswith("Qwen/") for s in CATALOG)


def test_find_spec_by_id_and_label_case_insensitive():
    assert find_spec("QWEN3-VL-8B").id == "qwen3-vl-8b"
    assert find_spec("qwen3-vl 8b instruct (q4_k_m + q8_0 vision)") is not None
    assert find_spec("llama-9000") is None


def test_vision_model_lists_language_and_projector_files():
    spec = find_spec("qwen3-vl-8b")
    assert len(spec.files) == 2
    assert spec.primary_file == "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
    assert spec.mmproj_file == "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"


def test_data_dir_honours_override(isolated_home):
    assert catalog.data_dir() == isolated_home


def test_runtime_auto_detects_and_loads_matching_vision_projector(tmp_path, monkeypatch):
    import sys
    import types

    model_path = tmp_path / "model.gguf"
    mmproj_path = tmp_path / "mmproj-model.gguf"
    model_path.write_bytes(b"model")
    mmproj_path.write_bytes(b"vision")
    captured = {}

    class FakeHandler:
        def __init__(self, clip_model_path, verbose=False):
            self.clip_model_path = clip_model_path
            self.verbose = verbose

    class FakeLlama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def create_chat_completion(self, **kwargs):
            captured["messages"] = kwargs["messages"]
            return iter([{"choices": [{"delta": {"content": "I see a test image."}}]}])

    fake_module = types.ModuleType("llama_cpp")
    fake_module.__path__ = []
    fake_module.Llama = FakeLlama
    fake_format = types.ModuleType("llama_cpp.llama_chat_format")
    fake_format.MTMDChatHandler = FakeHandler
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", fake_format)

    from platoon.model import ModelConfig, ModelRuntime

    runtime = ModelRuntime(ModelConfig(model_path=model_path))
    assert captured["model_path"] == str(model_path)
    assert captured["chat_handler"].clip_model_path == str(mmproj_path)
    assert runtime.vision_enabled is True

    image_message = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZmFrZQ=="}},
        ],
    }]
    assert runtime.complete(image_message) == "I see a test image."
    assert captured["messages"] == image_message


def test_runtime_rejects_image_without_vision_projector(tmp_path, monkeypatch):
    import sys
    import types

    model_path = tmp_path / "text-only.gguf"
    model_path.write_bytes(b"model")

    class FakeLlama:
        def __init__(self, **kwargs):
            pass

    fake_module = types.ModuleType("llama_cpp")
    fake_module.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)

    from platoon.model import ModelConfig, ModelRuntime

    runtime = ModelRuntime(ModelConfig(model_path=model_path))
    assert runtime.vision_enabled is False
    with pytest.raises(RuntimeError, match="no vision projector loaded"):
        runtime.complete([{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZmFrZQ=="}}],
        }])


# ---- downloader --------------------------------------------------------------


def test_download_fetches_file_and_marks_installed(server):
    www, base = server
    payload = b"GGUFxxxxx"
    (www / "org" / "tiny" / "resolve" / "main").mkdir(parents=True)
    (www / "org" / "tiny" / "resolve" / "main" / "tiny.gguf").write_bytes(payload)

    spec = tiny_spec(size=len(payload))
    assert not is_installed(spec)
    download(spec, base=base)
    assert is_installed(spec)
    assert (catalog.model_dir(spec) / "tiny.gguf").read_bytes() == payload
    assert not list(catalog.model_dir(spec).glob("*.part"))


def test_download_resumes_partial_file(server):
    www, base = server
    payload = bytes(range(256)) * 100
    (www / "org" / "tiny" / "resolve" / "main").mkdir(parents=True)
    (www / "org" / "tiny" / "resolve" / "main" / "tiny.gguf").write_bytes(payload)

    spec = tiny_spec(size=len(payload))
    folder = catalog.model_dir(spec)
    folder.mkdir(parents=True)
    (folder / "tiny.gguf.part").write_bytes(payload[:5000])  # interrupted earlier

    download(spec, base=base)
    assert (folder / "tiny.gguf").read_bytes() == payload


def test_download_404_reports_error_and_stays_uninstalled(server):
    _, base = server
    spec = tiny_spec()
    with pytest.raises(DownloadError, match="404"):
        download(spec, base=base)
    assert not is_installed(spec)


# ---- switch flow -------------------------------------------------------------


class Script:
    """Feeds scripted answers to `ask` and records everything printed."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.out: list[str] = []

    def write(self, text):
        self.out.append(text)

    def ask(self, prompt):
        self.out.append(prompt)
        return self.answers.pop(0)

    @property
    def text(self):
        return "".join(self.out)


class FakeRuntime:
    def __init__(self, path: Path):
        self.path = path


def make_session(script, download_fn=None):
    loaded: list[Path] = []

    def loader(path):
        loaded.append(path)
        return FakeRuntime(path)

    def fake_download(spec, progress=None, **_):
        folder = catalog.model_dir(spec)
        folder.mkdir(parents=True, exist_ok=True)
        for f in spec.files:
            (folder / f.name).write_bytes(b"x")
        if progress:
            progress(1, 1)

    session = Session(
        IO(write=script.write, ask=script.ask),
        loader=loader,
        download_fn=download_fn or fake_download,
    )
    return session, loaded


def test_switch_unknown_model_explains():
    script = Script()
    session, loaded = make_session(script)
    session.switch(["nonsense"])
    assert "Unknown model" in script.text
    assert loaded == []


def test_switch_to_missing_model_asks_and_downloads_on_yes():
    script = Script("y")
    session, loaded = make_session(script)
    session.switch(["qwen3-vl-8b"])

    assert "hasn't been downloaded" in script.text
    assert session.active.id == "qwen3-vl-8b"
    assert isinstance(session.runtime, FakeRuntime)
    assert loaded == [catalog.model_file(find_spec("qwen3-vl-8b"))]


def test_switch_to_missing_model_does_nothing_on_no():
    script = Script("n")
    session, loaded = make_session(script)
    session.switch(["qwen3-vl-8b"])

    assert "Nothing was downloaded" in script.text
    assert session.runtime is None
    assert loaded == []


def test_switch_qwen_numbered_list_then_number_picks_model():
    script = Script("1", "y")  # pick #1, then confirm the download
    session, _ = make_session(script)
    session.switch(["qwen"])

    assert "Which one?" in script.text
    assert f"  1. {CATALOG[0].label}" in script.text
    assert session.active is CATALOG[0]


def test_switch_qwen_rejects_out_of_range_number():
    script = Script("99")
    session, loaded = make_session(script)
    session.switch(["qwen"])
    assert "Please enter a number from 1 to" in script.text
    assert loaded == []


def test_switch_qwen_cancel_loads_nothing():
    script = Script("q")
    session, loaded = make_session(script)
    session.switch(["qwen"])
    assert "Cancelled." in script.text
    assert session.runtime is None and loaded == []


def test_restore_last_model_loads_installed_choice(tmp_path):
    script = Script()
    session, loaded = make_session(script)
    spec = find_spec("qwen3-vl-8b")
    folder = catalog.model_dir(spec)
    folder.mkdir(parents=True)
    for model_file in spec.files:
        (folder / model_file.name).write_bytes(b"x")

    from platoon.config import save_config

    save_config({"active_model": spec.id})
    session.restore_last_model()
    assert session.active is spec
    assert loaded == [catalog.model_file(spec)]


def test_download_failure_is_reported_and_keeps_no_model():
    def failing(spec, progress=None, **_):
        raise DownloadError("network error: no route to host")

    script = Script("y")
    session, loaded = make_session(script, download_fn=failing)
    session.switch(["qwen3-vl-8b"])
    assert "Download failed: network error" in script.text
    assert session.runtime is None and loaded == []
