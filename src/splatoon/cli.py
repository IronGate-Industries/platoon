"""Command-line entry point.

Commands at the prompt (a leading `/` or `\\` is optional):
  switch              show the active model
  switch qwen         numbered list of Qwen models; type a number to pick one
  switch <model>      pick a model by id, e.g. `switch qwen3-8b`
  team <n> "<task>"   run the Planner over an n-agent team

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from splatoon import __version__
from splatoon.bus import Message
from splatoon.model import ModelConfig, ModelRuntime
from splatoon.planner import Planner, Subtask
from splatoon.session import IO, Session

SYSTEM_PROMPT = "You are Splatoon, a careful local coding assistant."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="splatoon", description="Local Qwen coding CLI (in-process).")
    p.add_argument("--model", type=Path, help="load this .gguf file instead of the saved choice")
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


def _stream_to_terminal(runtime, messages: list[dict[str, str]]) -> str:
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
    plan = planner.plan(task, n)
    for sub in plan:
        print(f"[{sub.agent}] {sub.role}: {', '.join(sub.files) or '(no files)'}")
    state = planner.run_team(task, n, _stub_agent_turn, plan=plan)
    print(
        f"state written to {workspace / '.team-state.json'} "
        f"({len(state.file_locks)} file locks, {len(state.open_questions)} open questions)"
    )


def _normalise(line: str) -> str:
    """Strip a leading `/` or `\\` so `switch`, `/switch` and `\\switch` all work."""
    return line[1:] if line[:1] in ("/", "\\") else line


def repl(session: Session, workspace: Path) -> None:
    history: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("splatoon ready. Type `switch qwen` to pick a model, `team <n> \"<task>\"`, or `quit`.")
    while True:
        try:
            raw = input("splatoon> ").strip()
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
        if command == "switch":
            session.switch(words[1:])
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
        history.append({"role": "user", "content": raw})
        reply = _stream_to_terminal(session.runtime, history)
        history.append({"role": "assistant", "content": reply})


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"workspace is not a directory: {workspace}", file=sys.stderr)
        return 2

    io = IO(write=lambda s: (sys.stdout.write(s), sys.stdout.flush()), ask=input)
    session = Session(io, loader=_make_loader(args))

    if args.model:
        if not args.model.is_file():
            print(f"error: model file not found: {args.model}", file=sys.stderr)
            return 1
        session.load_path(args.model)
    else:
        session.restore_last_model()

    repl(session, workspace)
    return 0
