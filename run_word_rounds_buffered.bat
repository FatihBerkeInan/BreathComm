@echo off
cd /d "%~dp0"
"%USERPROFILE%\anaconda3\python.exe" -m word_rounds --source serial --port COM4 --baud 500000 --sample-rate 1200 --device-protocol breathcomm_r4 --columns timestamp,spiro,emg,resp_belt --time-scale 0.001 --signal sensor --connect %*
if errorlevel 1 pause

