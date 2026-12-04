@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV_DIR=.venv"
if exist ".venv" if not exist ".venv\Scripts\python.exe" (
    set "VENV_DIR=.venv-win"
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo Creating Python virtual environment ^(%VENV_DIR%^)...
    where py >nul 2>nul
    if %ERRORLEVEL%==0 (
        py -3 -m venv "%VENV_DIR%"
    ) else (
        python -m venv "%VENV_DIR%"
    )
    if errorlevel 1 (
        echo Failed to create virtual environment. Make sure Python 3 is installed and on PATH.
        pause
        exit /b 1
    )
    "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
    "%VENV_DIR%\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies from requirements.txt.
        pause
        exit /b 1
    )
)

echo Starting AeroVolt Grid Operator Server at http://127.0.0.1:8000
"%VENV_DIR%\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
