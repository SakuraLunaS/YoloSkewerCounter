@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [1/3] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 goto :venv_error
)

echo [2/3] Checking CPU dependencies ...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo Default PyPI failed, retrying with Tsinghua mirror ...
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
)
if errorlevel 1 goto :pip_error

echo [3/3] Starting V4 application ...
"%VENV_PY%" main_v4.py
echo.
echo Application exited.
pause
exit /b 0

:venv_error
echo Failed to create venv. Install Python 3.10-3.12 and add it to PATH.
pause
exit /b 1

:pip_error
echo Dependency installation failed. Check network and retry.
pause
exit /b 1
