@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "scripts\create_desktop_shortcut.py" %*
if errorlevel 1 (
    echo [ERROR] Could not create shortcut.
    pause
    exit /b 1
)
exit /b 0
