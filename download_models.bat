@echo off
setlocal enableextensions
chcp 65001 >nul
cd /d "%~dp0"
rem ============================================================
rem  See-through Fast - 一键下载模型 (ModelScope)
rem    download_models.bat                 交互式选择精度
rem    download_models.bat nf4|bf16|both|lama   非交互指定
rem    追加: --no-lama 跳过 LaMa(约 195 MB,默认下载)
rem          --dry-run 只打印下载计划
rem  前置: 先运行 install_env.bat 装好环境
rem ============================================================
set "CHOSEN="
set "NOLAMA=0"
set "DRY=0"
:parse
if "%~1"=="" goto ask
if /i "%~1"=="--no-lama" (set "NOLAMA=1" & shift & goto parse)
if /i "%~1"=="--dry-run" (set "DRY=1" & shift & goto parse)
set "CHOSEN=%~1"
shift
goto parse
:ask
echo ============================================================
echo  See-through Fast - 下载模型 (ModelScope)
echo ============================================================
if exist ".venv\Scripts\python.exe" goto have_py
if "%DRY%"=="1" goto dry_py
echo [model] 错误: 未找到 .venv,请先运行 install_env.bat 安装环境。
pause
exit /b 1
:dry_py
python -c "import sys" >nul 2>&1
if not errorlevel 1 (set "PY=python" & goto run)
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 (set "PY=py" & goto run)
echo [model] 错误: 没有可用 Python(dry-run 也需要)。请安装 Python 3.10+ 或先运行 install_env.bat。
pause
exit /b 1
:have_py
set "PY=.venv\Scripts\python.exe"
if defined CHOSEN goto run
echo  请选择要下载的模型(以后可随时重跑本脚本补下):
echo    1) NF4 对   约 5.4 GB   显存 ^<18 GB 推荐
echo    2) bf16 对  约 12.8 GB  显存 ^>=18 GB 推荐
echo    3) 两套都下 约 17.8 GB
echo    4) 仅 LaMa  约 195 MB   (头发前后拆分功能权重)
echo.
set "CHOICE="
set /p CHOICE=输入数字 [默认 1]: 
if not defined CHOICE set "CHOICE=1"
if "%CHOICE%"=="1" (set "CHOSEN=nf4" & goto run)
if "%CHOICE%"=="2" (set "CHOSEN=bf16" & goto run)
if "%CHOICE%"=="3" (set "CHOSEN=both" & goto run)
if "%CHOICE%"=="4" (set "CHOSEN=lama" & set "NOLAMA=1" & goto run)
echo [model] 无效选择: %CHOICE%
pause
exit /b 1
:run
set "EXTRA="
if "%NOLAMA%"=="1" if not "%CHOSEN%"=="lama" set "EXTRA=--no-lama"
if "%DRY%"=="1" set "EXTRA2=--dry-run" else set "EXTRA2="
"%PY%" tools\download_models.py --set %CHOSEN% %EXTRA% %EXTRA2%
if errorlevel 1 goto dl_failed
echo.
echo 下一步: 双击 start.bat 启动 WebUI
pause
exit /b 0
:dl_failed
echo [model] 下载未完成。修复网络后重跑本脚本即可续下(已完成部分自动跳过)。
pause
exit /b 1
