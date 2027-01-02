"""Command-line entry point.

Commands at the prompt (a leading `-`, `/` or `\\` is optional):
  switch                  show the active model
  switch qwen             numbered list of Qwen models; type a number to pick one
  switch <model>          pick a model by id, e.g. `switch qwen3-8b`
  github login|status|logout
                          connect Platoon to GitHub with a personal access token
  reasoning [low|medium|high]
                          show or set how much the model may write per reply
  team <n> "<task>"       run the Planner over an n-agent team
  quit

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shlex
import sys
from pathlib import Path

from platoon import __version__
from platoon.bus import Message
from platoon.model import ModelConfig, ModelRuntime
from platoon.planner import Planner, Subtask
from platoon.session import IO, Session
from platoon.tasks import Tasks


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="platoon", description="Local Qwen3-VL visual computer-use agent.")
    p.add_argument("--model", type=Path, help="load this .gguf file instead of the saved choice")
    p.add_argument("--ctx", type=int, default=8192, help="context window in tokens")
    p.add_argument(
        "--gpu-layers",
        type=int,
        default=-1,
        help="layers to offload to GPU (-1 = all, 0 = CPU only)",
    )
    p.add_argument("--threads", type=int, default=None, help="CPU threads for inference")
    p.add_argument(
        "--diagnose-console", action="store_true",
        help="print Windows console handle diagnostics before and after model loading",
    )
    p.add_argument("--workspace", type=Path, default=Path.cwd(), help="project directory")
    p.add_argument("--version", action="version", version=f"platoon {__version__}")
    return p



def _console_diagnostics(stage: str) -> None:
    """Print standard-stream and Win32 console state without changing it."""
    print(f"[console-diagnostic] {stage}", flush=True)
    for name, stream in (("stdin", sys.stdin), ("stdout", sys.stdout), ("stderr", sys.stderr)):
        try:
            fd = stream.fileno()
            isatty = stream.isatty()
            details = f"fd={fd} isatty={isatty} closed={stream.closed}"
            if sys.platform == "win32":
                import msvcrt

                try:
                    handle = msvcrt.get_osfhandle(fd)
                    details += f" crt_handle=0x{handle & ((1 << 64) - 1):X}"
                except (OSError, ValueError) as exc:
                    details += f" crt_handle_error={type(exc).__name__}: {exc}"
        except (AttributeError, OSError, ValueError) as exc:
            details = f"stream_error={type(exc).__name__}: {exc}"
        print(f"  {name}: {details}", flush=True)

    if sys.platform != "win32":
        return

    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        for name, std_id in (("stdin", -10), ("stdout", -11), ("stderr", -12)):
            handle = kernel32.GetStdHandle(ctypes.c_ulong(std_id).value)
            mode = wintypes.DWORD()
            valid = bool(handle) and handle != wintypes.HANDLE(-1).value
            is_console = bool(valid and kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
            error = ctypes.get_last_error()
            value = int(handle) if valid else 0
            print(
                f"  win32_{name}: handle=0x{value:X} valid={valid} "
                f"console={is_console}" + (f" mode=0x{mode.value:X}" if is_console else f" last_error={error}"),
                flush=True,
            )
    except Exception as exc:
        print(f"  win32_console_probe_error={type(exc).__name__}: {exc}", flush=True)


def _make_loader(args: argparse.Namespace):
    def load(path: Path) -> ModelRuntime:
        return ModelRuntime(
            ModelConfig(
                model_path=path,
                n_ctx=args.ctx,
                n_gpu_layers=args.gpu_layers,
                n_threads=args.threads,
            )
        )

    return load


def _stub_agent_turn(sub: Subtask, inbox: list[Message]) -> list[tuple[str, str, str]]:
    """Stage 1 placeholder: agents acknowledge and stop. Stage 2 replaces this
    with model-driven turns that use read_file / write_file / run_command."""
    return []


def _short(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "..."


def handle_team(session: Session, workspace: Path, args: list[str]) -> None:
    if session.runtime is None:
        print("No model loaded. Type `switch qwen` first.")
        return
    if len(args) < 2 or not args[0].isdigit():
        print('usage: team <number> "<task>"')
        return
    n = int(args[0])
    if not 1 <= n <= 8:
        print("team size must be between 1 and 8")
        return
    task = " ".join(args[1:])
    planner = Planner(session.runtime, workspace)
    try:
        with session.tasks.run(f'Planning a team of {n} for "{_short(task)}"', live=True):
            plan = planner.plan(task, n)
        for sub in plan:
            print(f"[{sub.agent}] {sub.role}: {', '.join(sub.files) or '(no files)'}")
        with session.tasks.run(f"Running {n} agents", live=True):
            state = planner.run_team(task, n, _stub_agent_turn, plan=plan)
    except Exception as exc:
        print(f"team stopped: {exc}")
        return
    print(
        f"state written to {workspace / '.team-state.json'} "
        f"({len(state.file_locks)} file locks, {len(state.open_questions)} open questions)"
    )


def _normalise(line: str) -> str:
    """Strip an optional command prefix."""
    return line[1:] if line[:1] in ("-", "/", "\\") else line


def repl(session: Session, workspace: Path) -> None:
    print(
        "platoon ready. Type `switch qwen` to pick a model, `github login` to connect GitHub, "
        "`reasoning` to set the reply size, or `team <n> \"<task>\"`. Type `quit` to exit."
    )
    while True:
        try:
            raw = input("platoon> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not raw:
            continue
        line = _normalise(raw)
        words = line.split()
        command = words[0].lower() if words else ""

        if command in ("quit", "exit", ":q"):
            return
        if command in ("help", "-h", "--help"):
            print(
                "Commands:\n"
                "  -help                         show this help\n"
                "  -switch                       show the active model\n"
                "  -switch qwen                  choose/download a Qwen model\n"
                "  -reasoning [low|medium|high]  show or set reasoning amount\n"
                "  -permissions [grant 1-4]      show or change permissions\n"
                "  -rules                        show the active safety rules\n"
                "  -github [login|status|logout] manage GitHub connection\n"
                "  -team <n> <task>              run a team task\n"
                "  -quit                         exit Platoon"
            )
            continue
        if command == "switch":
            session.switch(words[1:])
            continue
        if command == "permissions":
            session.permissions_command(words[1:])
            continue
        if command == "rules":
            session.rules_command()
            continue
        if command == "github":
            session.github_command(words[1:])
            continue
        if command == "reasoning":
            session.reasoning_command(words[1:])
            continue
        if command == "team":
            try:
                tokens = shlex.split(line)[1:]
            except ValueError as exc:
                print(f"parse error: {exc}")
                continue
            handle_team(session, workspace, tokens)
            continue

        if session.runtime is None:
            print("No model loaded. Type `switch qwen` to choose one.")
            continue
        session.request(raw)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"workspace is not a directory: {workspace}", file=sys.stderr)
        return 2

    def write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    if args.diagnose_console:
        _console_diagnostics("before session/model initialization")

    io = IO(write=write, ask=input)
    session = Session(io, loader=_make_loader(args), tasks=Tasks(write), workspace=workspace)

    if args.diagnose_console:
        _console_diagnostics("immediately before model loading")

    if args.model:
        if not args.model.is_file():
            print(f"error: model file not found: {args.model}", file=sys.stderr)
            return 1
        try:
            session.load_path(args.model)
        except Exception as exc:
            print(f"error: could not load {args.model.name}: {exc}", file=sys.stderr)
            return 1
    else:
        session.restore_last_model()

    if args.diagnose_console:
        _console_diagnostics("after model loading, before prompt")
    repl(session, workspace)
    return 0
