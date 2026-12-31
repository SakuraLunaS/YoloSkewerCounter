@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [0/2] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create venv. Install Python 3.10-3.12 and add it to PATH.
        pause
        exit /b 1
    )
)

echo [1/2] Installing PyTorch cu128 ^(for RTX 50 series^) ...
"%VENV_PY%" -m pip uninstall -y torch torchvision >nul 2>&1
"%VENV_PY%" -m pip install --disable-pip-version-check --timeout 120 --retries 5 -r requirements-gpu.txt --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128
if errorlevel 1 (
    echo SJTU mirror failed, retrying official index ...
    "%VENV_PY%" -m pip install --disable-pip-version-check --timeout 120 --retries 5 -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu128
)
if errorlevel 1 goto :fail

echo [2/2] Installing ultralytics ...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-yolo.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo Tsinghua mirror failed, retrying default PyPI ...
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-yolo.txt
)
if errorlevel 1 goto :fail

echo.
echo Done. Verify environment with:
echo     .venv\Scripts\python.exe gpu_check.py
echo Next: see README "Phase 2 YOLO" section to label data and train a model.
pause
exit /b 0

:fail
echo Installation failed. Check network and retry.
pause
exit /b 1
