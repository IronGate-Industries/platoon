# Platoon

Platoon is an open-source (GPL-3.0-or-later) local computer-use agent. It runs
Qwen3-VL vision-language GGUF weights locally through llama-cpp-python, with no
remote inference API and no telemetry. It receives a fresh live screen frame with each request and can use the
mouse and keyboard in desktop applications such as Chrome and IntelliJ.

> Vision support: Qwen3-VL 8B Instruct (Q4_K_M) plus its matching Q8_0
> vision projector. Screen actions are permission-gated and can be interrupted
> by moving the mouse or pressing Shift+Alt+R.

## Windows: download `platoon.exe`

The GitHub Actions workflow `windows-exe` builds `platoon.exe` on every push
to the main branches. Download it from the run's **Artifacts** section.

The Windows executable bundles a CPU runtime built with an explicit AVX2
target and AVX-512 disabled. This avoids relying on the instruction set of the
CI runner or an arbitrary prebuilt wheel. The target requires an AVX2-capable
CPU; Intel Core 4th generation or newer is a reasonable baseline, including
the i5-8265U.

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
| `permissions` | View or change the permission tier for screen and system actions |
| `github login` | Connect to GitHub: `s` signs in through your browser, `t` pastes a personal access token |
| `github client <id>` | Save the GitHub OAuth App client ID that browser sign-in needs (public, not a secret) |
| `github status` / `github logout` | Show the connection, or remove the saved token |
| `reasoning [low\|medium\|high]` | Show or set how much the model may write per reply (256 / 1024 / 4096 tokens). For Qwen3, low turns thinking off |
| `team <n> "<task>"` | Ask the Planner to split a task across `n` agents |
| `quit` | Exit |

Commands may optionally start with `-` or `/`. Every other line is sent to the agent as a natural-language request.

For every request, Platoon receives a fresh frame of the primary display. It first decides whether computer interaction is actually needed; ordinary questions are answered without taking action. If interaction is needed, it can move the real mouse pointer, click, drag, type text, press keys, use shortcuts, and scroll, then refresh the screen to verify. Screen capture uses MSS and input uses pynput—PyAutoGUI, pyscreeze, and Pillow are not required. Move the mouse to take control; Shift+Alt+R is the emergency stop. Screen actions still pass through Platoon's permission system.

GitHub tokens are kept in the system keychain when the `keyring` package is available. Otherwise they go in a file in your Platoon data folder, which is readable only by your user account.

Models are stored in `%LOCALAPPDATA%\platoon\models` on Windows and in
`~/.local/share/platoon/models` on Linux. A download that is interrupted can
be resumed: run the same `switch` command again.

## Run from source

The Windows native runtime is compiled with an explicit AVX2 target so it
doesn't inherit AVX-512 or other instruction sets from the build machine.
This requires a working C++ build toolchain and CMake on Windows:

```powershell
$env:CMAKE_ARGS = "-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF"
python -m pip install --no-binary=llama-cpp-python --no-cache-dir "llama-cpp-python>=0.3.38"
python -m pip install -e ".[dev]"
```

The executable build script applies the same settings automatically:
`.\packaging\windows\build_exe.ps1`. End users do not need the compiler;
download the packaged `platoon.exe` from the Actions artifact.

Useful flags: `--ctx 8192`, `--gpu-layers -1` (all layers on GPU; `0` forces
CPU), `--threads N`, `--workspace DIR`.

The Windows `.exe` already includes MSS screen capture and pynput input, so nothing else needs installing.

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
