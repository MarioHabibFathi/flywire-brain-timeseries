@echo off
setlocal
chcp 65001 >nul
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "MLFLOW_DISABLE_AGENT_HINT=1"
if not exist "%~dp0.tmp" mkdir "%~dp0.tmp"
cd /d "%~dp0"
rem cli_launch turns on colour support in this console (Click would otherwise print raw escape codes).
"%~dp0.venv\Scripts\python.exe" -m biocrrl.app.cli_launch mlflow %*
