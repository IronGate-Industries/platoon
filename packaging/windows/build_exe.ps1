# Build dist\platoon.exe on Windows.
# Run from the repository root in PowerShell: .\packaging\windows\build_exe.ps1
# SPDX-License-Identifier: GPL-3.0-or-later

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")

python -m pip install --upgrade pip

# Build llama.cpp for a known CPU baseline instead of using a wheel that may
# have been compiled with AVX-512 or the build machine's native instruction set.
# The Intel Core i5-8265U supports AVX2, FMA, F16C and BMI2.
$env:CMAKE_ARGS = "-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF"
python -m pip install --no-binary=llama-cpp-python --no-cache-dir "llama-cpp-python>=0.3.38"
python -m pip install -e . pyinstaller

# --collect-all llama_cpp bundles llama.dll and its CPU backends next to the exe.
python -m PyInstaller --noconfirm --onefile --console `
    --name platoon `
    --paths src `
    --collect-all llama_cpp `
    --collect-all pyautogui `
    --collect-all pyscreeze `
    --collect-all PIL `
    --collect-all pynput `
    --hidden-import pyscreeze `
    --hidden-import PIL.Image `
    --hidden-import PIL.JpegImagePlugin `
    --hidden-import PIL.PngImagePlugin `
    src\platoon\__main__.py

Write-Host "Built: $(Resolve-Path dist\platoon.exe)"
