@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PY="

rem 0) Prefer isolated .venv if already created
if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
  goto :check_deps
)

rem 1) py launcher / python / python3 on PATH
for %%C in (py python python3) do (
  if not defined PY (
    %%C --version >nul 2>nul && set "PY=%%C"
  )
)
rem 2) python.org installs
if not defined PY (
  for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
)
rem 3) Microsoft Store installs
if not defined PY (
  for /d %%D in ("%LocalAppData%\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
)
if not defined PY (
  echo [ERROR] Python 3 was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

:check_deps
echo Using Python: %PY%

"%PY%" -c "import tkinter" 2>nul
if errorlevel 1 (
  echo [ERROR] This Python has no tkinter. Reinstall Python with "tcl/tk and IDLE" ticked.
  pause
  exit /b 1
)
"%PY%" -c "import rdkit, win32com.client" 2>nul
if errorlevel 1 (
  if /i not "%PY%"==".venv\Scripts\python.exe" (
    echo Creating isolated virtual environment .venv...
    "%PY%" -m venv .venv 2>nul
    if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
  )
  echo Installing dependencies into %PY%, please wait...
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] pip install failed. Check your network and try again.
    pause
    exit /b 1
  )
)
"%PY%" app.py
if errorlevel 1 (
  echo.
  echo ChemChat exited with an error. See the message above.
  pause
)
