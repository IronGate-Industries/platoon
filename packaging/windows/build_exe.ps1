# Build dist\splatoon.exe on Windows.
# Run from the repository root in PowerShell:  .\packaging\windows\build_exe.ps1
# SPDX-License-Identifier: GPL-3.0-or-later

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")

python -m pip install --upgrade pip
python -m pip install -e . pyinstaller

# --collect-all llama_cpp bundles llama.dll and its CUDA/CPU backends next to the exe.
python -m PyInstaller --noconfirm --onefile --console `
    --name splatoon `
    --paths src `
    --collect-all llama_cpp `
    src\splatoon\__main__.py

Write-Host "Built: $(Resolve-Path dist\splatoon.exe)"
