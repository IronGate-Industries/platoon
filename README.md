# Platoon

Platoon is an open-source (GPL-3.0-or-later) AI coding CLI that runs local
Qwen models **inside its own process**. It starts no Ollama, no `llama-server`,
and calls no external API. It has zero telemetry.

> Status: Stage 1. Model download and switching, token streaming, and the
> Planner message-bus loop. Tool-using subagents arrive in Stage 2.

## Windows: download `platoon.exe`

The GitHub Actions workflow `windows-exe` builds `platoon.exe` on every push
to the main branches. Download it from the run's **Artifacts** section.

## Start it

```powershell
platoon.exe            # or: platoon --model C:\path\to\qwen.gguf
```

On the first run there is no model yet. Type:

```
platoon> switch qwen
Which one?
  1. Qwen2.5-Coder 1.5B (Q4_K_M)  (~1.1 GB)
  2. Qwen2.5-Coder 3B (Q4_K_M)  (~2.1 GB)
  ...
Type a number, or q to cancel: 2
Qwen2.5-Coder 3B (Q4_K_M) (~2.1 GB) hasn't been downloaded. Download it now? [y/N]: y
```

After it downloads, the model loads and is selected automatically. Your choice
is saved, so the next start uses it again.

## Commands

| Command | What it does |
| --- | --- |
| `switch` | Show the active model |
| `switch qwen` | Numbered list of Qwen models; type a number to pick one |
| `switch <id>` | Pick a model directly, for example `switch qwen3-8b` |
| `github login` | Connect to GitHub: `s` signs in through your browser, `t` pastes a personal access token |
| `github client <id>` | Save the GitHub OAuth App client ID that browser sign-in needs (public, not a secret) |
| `github status` / `github logout` | Show the connection, or remove the saved token |
| `reasoning [low\|medium\|high]` | Show or set how much the model may write per reply (256 / 1024 / 4096 tokens). For Qwen3, low turns thinking off |
| `team <n> "<task>"` | Ask the Planner to split a task across `n` agents |
| `quit` | Exit |

A leading `/` or `\` is optional, so `/switch qwen` works too.

While a task runs, Platoon prints what it is doing and how long it has taken, and prints the total when it finishes.

GitHub tokens are kept in the system keychain when the `keyring` package is available. Otherwise they go in a file in your Platoon data folder, which is readable only by your user account.

Models are stored in `%LOCALAPPDATA%\platoon\models` on Windows and in
`~/.local/share/platoon/models` on Linux. A download that is interrupted can
be resumed: run the same `switch` command again.

## Run from source

Platoon needs `llama-cpp-python`. Build it with GPU support for your hardware:

```bash
# NVIDIA (CUDA)
CMAKE_ARGS="-DGGML_CUDA=on" pip install -e .
# Apple Silicon (Metal) or CPU-only builds: plain install
pip install -e .
```

On Windows PowerShell:

```powershell
$env:CMAKE_ARGS = "-DGGML_CUDA=on"; pip install -e .
```

Useful flags: `--ctx 8192`, `--gpu-layers -1` (all layers on GPU; `0` forces
CPU), `--threads N`, `--workspace DIR`.

The Windows `.exe` already includes the screen-control parts, so nothing else needs installing. To build the `.exe` yourself on Windows: `.\packaging\windows\build_exe.ps1`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no model, no GPU and no network.

## Model licences

Each model is under its own licence. Read it before you use the model for
anything beyond testing. For example, the Qwen2.5-Coder 3B model is listed
under the Qwen research licence, not Apache 2.0, so check its terms before
commercial use.

## License

Copyright (C) 2026 The Platoon Authors. Licensed under the GNU General Public
License v3.0 or later. See `LICENSE`.
