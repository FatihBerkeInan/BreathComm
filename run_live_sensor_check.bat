@echo off
cd /d "%~dp0"
"%USERPROFILE%\anaconda3\python.exe" live_sensor_check.py %*
if errorlevel 1 pause
