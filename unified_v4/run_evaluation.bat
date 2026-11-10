@echo off
setlocal
cd /d "%~dp0"
"%USERPROFILE%\anaconda3\python.exe" evaluate.py %*
if errorlevel 1 echo Evaluation failed. See the error above.
echo.
pause
