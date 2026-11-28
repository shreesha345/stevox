@echo off
rem Stops the running stevox (hotkey off, microphone closed, GPU memory freed).
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0stevox-app.pyw" --stop
) else (
  echo stevox is not set up.
)
