# Splatoon

Splatoon is an open-source (GPL-3.0-or-later) AI coding CLI that runs local
Qwen models **inside its own process**. It starts no Ollama, no `llama-server`,
and calls no external API. It has zero telemetry.

> Status: Stage 1. In-process model loading, token streaming, and the Planner
> message-bus loop. Tool-using subagents arrive in Stage 2.

## Get a Qwen model

Download a Qwen instruct model in GGUF format, for example from Hugging Face
(search for `Qwen` and `GGUF`). Pick a quantization that fits your memory,
such as `Q4_K_M`. Keep the file anywhere on disk.

## Install

Splatoon needs `llama-cpp-python`. Build it with GPU support for your hardware:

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

## Run

```bash
splatoon --model path/to/qwen.gguf
```

Useful flags: `--ctx 8192`, `--gpu-layers -1` (all layers on GPU; `0` forces
CPU), `--threads N`, `--workspace DIR`.

At the prompt:

- Type a message to chat with the model; tokens stream as they are generated.
- `\team 3 "refactor auth and add unit tests"` (or `/team ...`) asks the Planner
  to split the task into three subtasks and writes `.team-state.json`.
- `\quit` exits.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no model and no GPU.

## License

Copyright (C) 2026 The Splatoon Authors. Licensed under the GNU General Public
License v3.0 or later. See `LICENSE`.
