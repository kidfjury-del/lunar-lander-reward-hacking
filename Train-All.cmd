@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u run_experiments.py %*
pause
