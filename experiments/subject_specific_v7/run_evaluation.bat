@echo off
cd /d "%~dp0"
"%USERPROFILE%\anaconda3\python.exe" evaluate.py
if errorlevel 1 goto end
"%USERPROFILE%\anaconda3\python.exe" verify.py
if errorlevel 1 goto end
"%USERPROFILE%\anaconda3\python.exe" report.py
:end
pause
