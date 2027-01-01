# Platoon

Platoon is an open-source (GPL-3.0-or-later) local computer-use agent. It runs
Qwen3-VL vision-language GGUF weights locally through llama-cpp-python, with no
remote inference API and no telemetry. It can inspect screenshots and use the
mouse and keyboard in desktop applications such as Chrome and IntelliJ.

> Vision support: Qwen3-VL 8B Instruct (Q4_K_M) plus its matching Q8_0
> vision projector. Screen actions are permission-gated and can be interrupted
> by moving the mouse or pressing Shift+Alt+R.

## Windows: download `platoon.exe`

The GitHub Actions workflow `windows-exe` builds `platoon.exe` on every push
to the main branches. Download it from the run's **Artifacts** section.

## Start it

```powershell
platoon.exe            # or: platoon --model C:\path\to\qwen.gguf
```

On the first run, choose a vision model:

```
platoon> switch qwen
  1. Qwen3-VL 2B Instruct (Q4_K_M + Q8_0 vision) (~1.6 GB)
  2. Qwen3-VL 4B Instruct (Q4_K_M + Q8_0 vision) (~3.0 GB)
  3. Qwen3-VL 8B Instruct (Q4_K_M + Q8_0 vision) (~5.8 GB)
```

After it downloads, the model loads and is selected automatically. Your choice
is saved, so the next start uses it again.

## Commands

| Command | What it does |
| --- | --- |
| `switch` | Show the active model |
| `switch qwen` | Numbered list of Qwen models; type a number to pick one |
| `switch <id>` | Pick a model directly, for example `switch qwen3-vl-8b` |
| `do <task>` | Ask Platoon to carry out a task in the project or on the desktop |
| `permissions` | View or change the permission tier for screen and system actions |
| `github login` | Connect to GitHub: `s` signs in through your browser, `t` pastes a personal access token |
| `github client <id>` | Save the GitHub OAuth App client ID that browser sign-in needs (public, not a secret) |
| `github status` / `github logout` | Show the connection, or remove the saved token |
| `reasoning [low\|medium\|high]` | Show or set how much the model may write per reply (256 / 1024 / 4096 tokens). For Qwen3, low turns thinking off |
| `team <n> "<task>"` | Ask the Planner to split a task across `n` agents |
| `quit` | Exit |

A leading `/` or `\` is optional, so `/switch qwen` works too.

For desktop tasks, Platoon captures the current screen, reasons over the screenshot, and can use mouse clicks, keyboard input, shortcuts, and scrolling. It re-checks the screen after actions. Move the mouse to take control; Shift+Alt+R is the emergency stop. Screen actions still pass through Platoon's permission system.

GitHub tokens are kept in the system keychain when the `keyring` package is available. Otherwise they go in a file in your Platoon data folder, which is readable only by your user account.

Models are stored in `%LOCALAPPDATA%\platoon\models` on Windows and in
`~/.local/share/platoon/models` on Linux. A download that is interrupted can
be resumed: run the same `switch` command again.

## Run from source

On Windows, install the official prebuilt CPU wheel so pip does not compile
llama.cpp locally:

```powershell
python -m pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary=llama-cpp-python -e ".[dev]"
```

The `--only-binary=llama-cpp-python` option makes installation fail clearly
if a compatible wheel is unavailable instead of silently falling back to a
slow source build. The Windows executable workflow uses the same wheel index.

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

The Qwen3-VL Instruct GGUF models are published under Apache-2.0. The Platoon
application itself remains GPL-3.0-or-later. Review the upstream model card and
licence before redistributing model weights.

## License

Copyright (C) 2026 The Platoon Authors. Licensed under the GNU General Public
License v3.0 or later. See `LICENSE`.
