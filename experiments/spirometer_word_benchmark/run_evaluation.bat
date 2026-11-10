@echo off
cd /d "%~dp0"
set LOKY_MAX_CPU_COUNT=1
for %%S in (P002 P004 P005 P006__final_ P007 P008__fin_) do (
  "%USERPROFILE%\anaconda3\python.exe" evaluate.py --subject %%S
  if errorlevel 1 goto end
)
"%USERPROFILE%\anaconda3\python.exe" verify.py
if errorlevel 1 goto end
"%USERPROFILE%\anaconda3\python.exe" report.py
:end
pause
