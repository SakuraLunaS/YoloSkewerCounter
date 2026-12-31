@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

where node >nul 2>nul
if errorlevel 1 (
    echo Node.js not found. Install Node.js and make sure "node" is in PATH.
    pause
    exit /b 1
)

echo Starting V4 web frontend with Node.js ...
echo Usage: node server.js [web port=8080] [api port=8010]
node web_v4\server.js %1 %2
echo.
echo Frontend exited.
pause
exit /b 0
