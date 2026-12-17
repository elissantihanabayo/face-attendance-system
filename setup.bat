@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo [FaceAttend] Python was not found on PATH. Install Python 3.12+ from https://www.python.org/downloads/ and re-run this file.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [FaceAttend] Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 (
    echo [FaceAttend] Failed to create virtual environment.
    pause
    exit /b 1
  )
)

echo [FaceAttend] Installing/updating dependencies...
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo [FaceAttend] Failed to install dependencies.
  pause
  exit /b 1
)

echo.
echo [FaceAttend] Setup complete. Run run_desktop.bat to start the app.
pause
