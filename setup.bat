@echo off
rem One-time setup for stevox on Windows (NVIDIA GPU + CUDA 12.x driver required).
rem Creates .venv, installs packages, downloads Gemma 4 E2B, builds the STE dictionary,
rem builds stevox.exe and adds Start Menu / Desktop shortcuts. Safe to run again.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/6] Creating virtual environment...
  py -3.14 -m venv .venv 2>nul || py -3 -m venv .venv || python -m venv .venv
  if errorlevel 1 ( echo Could not create .venv - install Python 3.12+ from python.org & goto :fail )
) else ( echo [1/6] Virtual environment found. )
set PY=%~dp0.venv\Scripts\python.exe

echo [2/6] Installing packages (PyTorch CUDA build first)...
"%PY%" -m pip install --upgrade pip >nul
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul || (
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :fail
)
"%PY%" -m pip install -r requirements.txt || goto :fail

echo [3/6] Model...
if exist "models\gemma-4-E2B-it\config.json" (
  echo       models\gemma-4-E2B-it found.
) else (
  echo       Downloading google/gemma-4-E2B-it ^(about 10 GB; accept the license on huggingface.co
  echo       and run ".venv\Scripts\hf auth login" first if the download is refused^)...
  "%PY%" -c "from huggingface_hub import snapshot_download as d; d('google/gemma-4-E2B-it', local_dir='models/gemma-4-E2B-it')" || goto :fail
)

echo [4/6] STE dictionary...
if not exist "ste_dictionary.csv" (
  "%PY%" -m pip install biz-dfch-ste100vocab >nul && "%PY%" tools\import_ste_vocab.py --auto || echo       Skipped - stevox still works without it.
) else ( echo       ste_dictionary.csv found. )

echo [5/6] Building stevox.exe...
"%PY%" tools\build_launcher.py || goto :fail

echo [6/6] Shortcuts...
"%PY%" tools\install_shortcuts.py || goto :fail

echo.
echo Done. Start stevox from the Start Menu, the Desktop icon, or stevox.exe.
echo The first start quantizes the model to int4 and compiles the CUDA kernels (a few minutes, once).
echo Stop it with "Stop stevox" in the Start Menu, stop-stevox.bat, or Quit in the tray menu.
pause
exit /b 0

:fail
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
