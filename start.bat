@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
set "RUNTIME_SITE=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages"
set "PROJECT_SITE=%~dp0.venv\Lib\site-packages"
if not exist "%PYTHON_EXE%" (
  set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
  set "RUNTIME_SITE="
)
set "PYTHONPATH=%RUNTIME_SITE%;%PROJECT_SITE%"
start "" "http://127.0.0.1:8002/"
echo CogniTrack is running at http://127.0.0.1:8002/
echo Press Ctrl+C to stop it.
"%PYTHON_EXE%" -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8002
pause
