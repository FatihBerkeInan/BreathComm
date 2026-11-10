@echo off
cd /d "%~dp0"
for %%S in (P002 P004 P005 P006__final_ P007 P008__fin_) do (
  "%USERPROFILE%\anaconda3\python.exe" evaluate.py --subject %%S
  if errorlevel 1 goto end
  "%USERPROFILE%\anaconda3\python.exe" evaluate_capture.py --subject %%S
  if errorlevel 1 goto end
)
"%USERPROFILE%\anaconda3\python.exe" verify.py
if errorlevel 1 goto end
"%USERPROFILE%\anaconda3\python.exe" report.py
:end
pause
