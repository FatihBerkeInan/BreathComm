@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto checkdeps
where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 (set "BC_PY=py -3.12") else (set "BC_PY=py -3")
  goto makeenv
)
python --version >nul 2>nul
if not errorlevel 1 (set "BC_PY=python" & goto makeenv)
if exist "%USERPROFILE%\anaconda3\python.exe" goto condaenv
echo Python was not found. Install Python 3.12 for Windows from https://www.python.org/downloads/ and select "Add Python to PATH". Then run this file again.
pause
exit /b 1
:condaenv
"%USERPROFILE%\anaconda3\python.exe" -m venv .venv
if errorlevel 1 goto failed
goto checkdeps
:makeenv
echo Preparing a local Python environment. This may take a few minutes.
call %BC_PY% -m venv .venv
if errorlevel 1 goto failed
:checkdeps
".venv\Scripts\python.exe" -c "import numpy, scipy, serial, PyQt5, openpyxl" >nul 2>nul
if not errorlevel 1 goto runapp
echo Installing required packages. An internet connection is needed for first-time setup.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:runapp
".venv\Scripts\python.exe" start_app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or launch failed. Check the messages above and see README.txt.
pause
exit /b 1
