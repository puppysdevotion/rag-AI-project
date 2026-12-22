@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
 py -3.11 -m venv .venv
 if errorlevel 1 goto fail
)
if not exist .venv\ready-v1 (
 .venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
 if errorlevel 1 goto fail
 .venv\Scripts\python.exe -m pip install -r requirements.txt
 if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -u reproduce.py %*
if errorlevel 1 goto fail
echo SUCCESS
pause
exit /b 0
:fail
echo Failed. Read the error above.
pause
exit /b 1
