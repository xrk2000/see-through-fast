@echo off
setlocal enableextensions
chcp 65001 >nul
cd /d "%~dp0"
rem ============================================================
rem  See-through Fast - 可选超分依赖更新(不重建环境,幂等可重跑)
rem    update_env.bat            安装 requirements-sr.txt(SeedVR2 运行依赖)
rem    update_env.bat --dry-run  只打印将执行的步骤,不实际安装
rem  何时需要:下载了 SeedVR2-3B 权重(download_models.bat 选项 6/7)之后。
rem  不需要时不运行也完全不影响其他功能。
rem  前置:先运行 install_env.bat 建好 .venv(本脚本只装增量,不建环境)。
rem ============================================================
set "DRY=0"
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--dry-run" (set "DRY=1" & shift & goto parse)
echo [update] 未知参数: %~1 (支持 --dry-run)
pause
exit /b 1
:parsed

echo ============================================================
echo  See-through Fast - 可选超分依赖更新
if "%DRY%"=="1" echo  (dry-run: 只打印步骤,不实际执行)
echo ============================================================

rem ---------- [0/3] .venv ----------
if not exist ".venv\Scripts\python.exe" (
    echo [update] 错误: 未找到 .venv。本脚本只装增量依赖,请先运行 install_env.bat 建好环境。
    pause
    exit /b 1
)
echo [0/3] .venv 就绪

rem ---------- [1/3] uv ----------
if exist "uv.exe" goto have_uv
echo [1/3] 未找到 uv.exe,尝试下载(GitHub 直连,失败转 gh-proxy 代理)...
powershell -NoProfile -Command "$urls=@('https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip','https://gh-proxy.com/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip'); foreach($u in $urls){ try { Write-Host ('  trying ' + $u); Invoke-WebRequest -Uri $u -OutFile '%~dp0uv.zip' -UseBasicParsing -TimeoutSec 60; Expand-Archive -Path '%~dp0uv.zip' -DestinationPath '%~dp0' -Force; Remove-Item '%~dp0uv.zip'; exit 0 } catch { } }; exit 1"
if errorlevel 1 goto uv_failed
:have_uv
echo [1/3] uv 就绪
goto deps_step
:uv_failed
echo [update] 错误: uv.exe 缺失且自动下载失败。请手动下载并放到本目录后重跑:
echo     https://github.com/astral-sh/uv/releases  (选 uv-x86_64-pc-windows-msvc.zip,解压出 uv.exe)
pause
exit /b 1

rem ---------- [2/3] 安装增量依赖 ----------
:deps_step
echo [2/3] 安装 SeedVR2 超分运行依赖(rotary-embedding-torch / psutil,已装则跳过,PyPI 清华镜像)...
if "%DRY%"=="1" (
    echo [dry-run] uv pip install --python .venv -r requirements-sr.txt [default-index: 清华镜像]
    goto check_step
)
set "UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
"uv.exe" pip install --python .venv -r requirements-sr.txt
if errorlevel 1 goto deps_failed
:have_deps
echo [2/3] 依赖就绪
goto check_step
:deps_failed
echo [update] 错误: 依赖安装失败。可手动换镜像: 设置 UV_DEFAULT_INDEX 为可用源后重跑。
pause
exit /b 1

rem ---------- [3/3] 自检 ----------
:check_step
echo [3/3] 自检: 导入超分依赖 ...
if "%DRY%"=="1" (
    echo [dry-run] .venv\Scripts\python.exe -c "import seethrough, rotary_embedding_torch, psutil, omegaconf"
    goto done
)
rem 先 import seethrough:其 __init__ 安装 WMI fail-fast 防护,否则本机 WMI 挂死
rem 时 torch 的导入链(platform.machine -> _wmi_query)会无限阻塞本自检。
".venv\Scripts\python.exe" -c "import seethrough, rotary_embedding_torch, psutil, omegaconf"
if errorlevel 1 goto check_failed
:done
echo ============================================================
echo  超分依赖更新完成!SeedVR2 超分(权重已下载时)可用。
echo  若尚未下载权重: 双击 download_models.bat 选 6(FP8)或 7(FP16)。
echo ============================================================
pause
exit /b 0
:check_failed
echo [update] 错误: 自检未通过。请把上方报错发 Issue;临时可手动执行
echo     .venv\Scripts\python.exe -m pip install -r requirements-sr.txt
pause
exit /b 1
