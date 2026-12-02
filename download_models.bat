@echo off
setlocal enableextensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
for %%A in (%*) do if /i "%%~A"=="--dry-run" goto dry
:missing
echo [model] 未找到 .venv,请先运行 install_env.bat 安装环境。
pause
exit /b 1
:dry
set "PY=python"
python -c "import sys" >nul 2>&1
if not errorlevel 1 goto run
py -3 -c "import sys" >nul 2>&1
if errorlevel 1 goto missing
py -3 tools\download_models.py %*
goto finish
:run
"%PY%" tools\download_models.py %*
:finish
set "RC=%errorlevel%"
pause
exit /b %RC%
