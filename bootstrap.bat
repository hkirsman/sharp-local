@echo off
rem Windows equivalent of bootstrap.sh: sync the ml-sharp submodule, create
rem .venv and install ml-sharp + requirements. Runs from cmd or PowerShell.
setlocal EnableExtensions
cd /d "%~dp0"

where git >nul 2>&1
if errorlevel 1 (
  echo git is required ^(ml-sharp is a submodule^). See docs\windows-setup.md
  exit /b 1
)

where python >nul 2>&1
if errorlevel 1 (
  echo python not found on PATH. Install Python 3.13 ^(or 3.11^) and check "Add python.exe to PATH" - see docs\windows-setup.md
  exit /b 1
)

git rev-parse --git-dir >nul 2>&1
if errorlevel 1 (
  echo Run bootstrap from a git clone of this repo ^(ml-sharp is a submodule^).
  exit /b 1
)

echo Syncing ml-sharp submodule to pinned commit...
git submodule update --init ml-sharp
if errorlevel 1 exit /b 1

if not exist "ml-sharp\pyproject.toml" (
  echo ml-sharp still missing after submodule update. Try: git submodule update --init ml-sharp
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating .venv...
  python -m venv .venv
  if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -m pip install -U pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -e ./ml-sharp -r requirements.txt
if errorlevel 1 exit /b 1

echo.
echo Done. Run:
echo   .venv\Scripts\activate
echo   python app.py
echo Then open http://127.0.0.1:8765
echo.
echo If PowerShell says running scripts is disabled, run this once, then activate again:
echo   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
echo Or activate from Command Prompt instead.
