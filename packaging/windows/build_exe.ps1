# Build dist\platoon.exe on Windows.
# Run from the repository root in PowerShell: .\packaging\windows\build_exe.ps1
# SPDX-License-Identifier: GPL-3.0-or-later

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")

python -m pip install --upgrade pip
# Require a prebuilt CPU wheel; --only-binary prevents pip from silently
# downloading the source archive and spending time compiling llama.cpp.
python -m pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary=llama-cpp-python -e . pyinstaller

# --collect-all llama_cpp bundles llama.dll and its CPU backends next to the exe.
python -m PyInstaller --noconfirm --onefile --console `
    --name platoon `
    --paths src `
    --collect-all llama_cpp `
    --collect-all pyautogui `
    --collect-all pynput `
    src\platoon\__main__.py

Write-Host "Built: $(Resolve-Path dist\platoon.exe)"
