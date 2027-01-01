"""Command-line entry point. Stage 1: interactive chat plus `\\team` routing.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from splatoon import __version__
from splatoon.model import ModelConfig, ModelRuntime
from splatoon.planner import Planner, Subtask
from splatoon.bus import Message


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="splatoon", description="Local Qwen coding CLI (in-process).")
    p.add_argument("--model", required=True, type=Path, help="path to a Qwen .gguf file")
    p.add_argument("--ctx", type=int, default=8192, help="context window in tokens")
    p.add_argument(
        "--gpu-layers",
        type=int,
        default=-1,
        help="layers to offload to GPU (-1 = all, 0 = CPU only)",
    )
    p.add_argument("--threads", type=int, default=None, help="CPU threads for inference")
    p.add_argument("--workspace", type=Path, default=Path.cwd(), help="project directory")
    p.add_argument("--version", action="version", version=f"splatoon {__version__}")
    return p


def _stream_to_terminal(runtime: ModelRuntime, messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for chunk in runtime.stream(messages, max_tokens=2048):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        parts.append(chunk)
    sys.stdout.write("\n")
    return "".join(parts)


def _stub_agent_turn(sub: Subtask, inbox: list[Message]) -> list[tuple[str, str, str]]:
    """Stage 1 placeholder: agents acknowledge and stop. Stage 2 replaces this
    with model-driven turns that use read_file / write_file / run_command."""
    return []


def handle_team(runtime: ModelRuntime, workspace: Path, args: list[str]) -> None:
    if len(args) < 2 or not args[0].isdigit():
        print('usage: \\team <number> "<task>"')
        return
    n = int(args[0])
    if not 1 <= n <= 8:
        print("team size must be between 1 and 8")
        return
    task = " ".join(args[1:])
    planner = Planner(runtime, workspace)
    plan = planner.plan(task, n)
    for sub in plan:
        print(f"[{sub.agent}] {sub.role}: {', '.join(sub.files) or '(no files)'}")
    state = planner.run_team(task, n, _stub_agent_turn, plan=plan)
    print(f"state written to {workspace / '.team-state.json'} "
          f"({len(state.file_locks)} file locks, {len(state.open_questions)} open questions)")


def repl(runtime: ModelRuntime, workspace: Path) -> None:
    history: list[dict[str, str]] = [
        {"role": "system", "content": "You are Splatoon, a careful local coding assistant."}
    ]
    print("splatoon ready. Type a message, \\team <n> \"<task>\", or \\quit.")
    while True:
        try:
            line = input("splatoon> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("\\quit", "\\exit", ":q"):
            return
        if line.startswith(("\\team", "/team")):
            try:
                tokens = shlex.split(line)[1:]
            except ValueError as exc:
                print(f"parse error: {exc}")
                continue
            handle_team(runtime, workspace, tokens)
            continue
        history.append({"role": "user", "content": line})
        reply = _stream_to_terminal(runtime, history)
        history.append({"role": "assistant", "content": reply})


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"workspace is not a directory: {workspace}", file=sys.stderr)
        return 2
    try:
        runtime = ModelRuntime(
            ModelConfig(
                model_path=args.model,
                n_ctx=args.ctx,
                n_gpu_layers=args.gpu_layers,
                n_threads=args.threads,
            )
        )
    except (FileNotFoundError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    repl(runtime, workspace)
    return 0
