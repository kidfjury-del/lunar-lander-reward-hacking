@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.ps1 first to install the project dependencies.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" viewer.py %*
if errorlevel 1 pause
