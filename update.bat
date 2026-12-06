@echo off
setlocal enableextensions
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
rem ============================================================
rem  See-through Fast - 一键更新(只更新代码;永不触碰 .venv/models/任务/输出)
rem    update.bat             自动:git 仓库且 git 可用 → git pull;
rem                           否则下载 GitHub 最新源码 zip 覆盖(直连→gh-proxy 回退)
rem    update.bat --dry-run   只显示将做什么,不改动
rem    update.bat --yes       跳过确认(覆盖前仍会备份)
rem    update.bat --zip       强制 zip 方式(如 git fetch 被网络挡)
rem  备份:将被覆盖/暂存的本地文件 → out\update_backup\<时间戳>\
rem  实现:tools\update_project.py(Python,复用 .venv;无 .venv 请先跑 install_env.bat)
rem ============================================================
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if defined SEETHROUGH_PYTHON set "PY=%SEETHROUGH_PYTHON%"
if not defined PY set "PY=python"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo [update] 未找到可用 Python:请先运行 install_env.bat 安装环境。
    pause
    exit /b 1
)
"%PY%" tools\update_project.py %*
set "RC=%errorlevel%"
echo.
if "%RC%"=="0" (echo [update] 更新流程结束。) else (echo [update] 退出码 %RC%,原因见上方。)
pause
exit /b %RC%