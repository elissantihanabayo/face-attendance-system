@echo off
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [FaceAttend] Virtual environment not found. Running setup...
  call "%~dp0setup.bat"
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

echo Starting High-Performance Face Recognition and Attendance Management System...
echo.
"%PY%" "%~dp0run.py"
if errorlevel 1 (
  echo.
  echo [FaceAttend] The application exited with an error.
  echo Make sure Python and dependencies are installed. See README.md.
  pause
)
