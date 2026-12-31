@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [1/4] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create venv. Install Python 3.10-3.12 and add it to PATH.
        pause
        exit /b 1
    )
)

echo [2/4] Checking core dependencies ...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo Tsinghua mirror failed, retrying default PyPI ...
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
)
if errorlevel 1 (
    echo Dependency installation failed. Check network and retry.
    pause
    exit /b 1
)

echo [3/4] Checking ultralytics and torch for training ...
"%VENV_PY%" -c "import ultralytics, torch" >nul 2>&1
if errorlevel 1 (
    echo Not installed, installing YOLO requirements ...
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-yolo.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo Tsinghua mirror failed, retrying default PyPI ...
        "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-yolo.txt
    )
)
"%VENV_PY%" -c "import ultralytics, torch" >nul 2>&1
if errorlevel 1 (
    echo ultralytics/torch still missing. Run install_yolo.bat first, then retry.
    pause
    exit /b 1
)

echo [4/4] Starting label and train GUI ...
"%VENV_PY%" label_train_gui.py
pause
exit /b 0
