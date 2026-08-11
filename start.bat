@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  for /f "delims=" %%P in ('where python 2^>nul') do if not defined SYSTEM_PYTHON set "SYSTEM_PYTHON=%%P"
  if not defined SYSTEM_PYTHON (
    echo Python was not found. Install Python 3.12 and ensure python.exe is on PATH.
    exit /b 1
  )
  echo Creating local Python environment...
  "%SYSTEM_PYTHON%" -m venv "%~dp0.venv"
  if errorlevel 1 exit /b 1
  set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
  "%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
  if errorlevel 1 exit /b 1
)
if not defined ALLOW_SQLITE_FALLBACK set "ALLOW_SQLITE_FALLBACK=true"
start "" "http://127.0.0.1:8002/"
echo CogniTrack is running at http://127.0.0.1:8002/
echo Press Ctrl+C to stop it.
"%PYTHON_EXE%" -m uvicorn main:app --app-dir "%~dp0backend" --host 127.0.0.1 --port 8002
pause
