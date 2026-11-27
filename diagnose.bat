@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PY="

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
echo Using Python: %PY%

"%PY%" -c "import win32com.client" 2>nul
if errorlevel 1 (
  echo Installing pywin32...
  "%PY%" -m pip install pywin32
)
echo.
echo Open ChemDraw first, and (recommended) create a NEW blank document.
echo.
"%PY%" -m chemchat.diagnose
echo.
pause
