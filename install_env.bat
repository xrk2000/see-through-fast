@echo off
setlocal enableextensions
chcp 65001 >nul
cd /d "%~dp0"
rem ============================================================
rem  See-through Fast - 一键安装 Python 环境 (uv + .venv + CUDA 轮子)
rem    install_env.bat               自动检测 GPU/驱动并安装
rem    install_env.bat --cuda 128    手动指定 CUDA 轮子(126/128/130)
rem    install_env.bat --dry-run     只打印将执行的步骤,不实际安装
rem  成功后: 运行 download_models.bat 下载模型,再运行 start.bat
rem ============================================================
set "DRY=0"
set "FORCE_CU="
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--dry-run" (set "DRY=1" & shift & goto parse)
if /i "%~1"=="--cuda" goto cuda_arg
echo [install] 未知参数: %~1 (支持 --dry-run / --cuda 126|128|130)
pause
exit /b 1
:cuda_arg
shift
set "CUARG=%~1"
if not defined CUARG (echo [install] --cuda 需要一个值: 126 / 128 / 130 & pause & exit /b 1)
set "FORCE_CU=cu%CUARG%"
call :checkcu
if errorlevel 1 (pause & exit /b 1)
shift
goto parse
:checkcu
if "%FORCE_CU%"=="cu126" exit /b 0
if "%FORCE_CU%"=="cu128" exit /b 0
if "%FORCE_CU%"=="cu130" exit /b 0
echo [install] 无效的 CUDA 版本: %CUARG% (支持 126 / 128 / 130)
exit /b 1
:parsed

echo ============================================================
echo  See-through Fast - 一键安装 Python 环境
if "%DRY%"=="1" echo  (dry-run: 只打印步骤,不实际执行)
echo ============================================================

rem ---------- [1/6] uv ----------
if exist "uv.exe" goto have_uv
echo [1/6] 未找到 uv.exe,尝试下载(GitHub 直连,失败转 gh-proxy 代理)...
powershell -NoProfile -Command "$urls=@('https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip','https://gh-proxy.com/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip'); foreach($u in $urls){ try { Write-Host ('  trying ' + $u); Invoke-WebRequest -Uri $u -OutFile '%~dp0uv.zip' -UseBasicParsing -TimeoutSec 60; Expand-Archive -Path '%~dp0uv.zip' -DestinationPath '%~dp0' -Force; Remove-Item '%~dp0uv.zip'; exit 0 } catch { } }; exit 1"
if errorlevel 1 goto uv_failed
:have_uv
set "UV=%~dp0uv.exe"
echo [1/6] uv 就绪
goto venv_step
:uv_failed
echo [install] uv.exe 缺失且自动下载失败。请手动下载并放到本目录后重跑:
echo     https://github.com/astral-sh/uv/releases  (选 uv-x86_64-pc-windows-msvc.zip,解压出 uv.exe)
pause
exit /b 1

rem ---------- [2/6] venv ----------
:venv_step
if exist ".venv\Scripts\python.exe" goto venv_exists
echo [2/6] 创建 .venv(uv 下载 CPython 3.12,约 30 MB)...
if "%DRY%"=="1" (echo [dry-run] uv venv .venv --python 3.12 & goto have_venv)
"%UV%" venv .venv --python 3.12
if errorlevel 1 goto venv_mirror
goto have_venv
:venv_exists
echo [2/6] .venv 已存在,跳过创建
goto have_venv
:venv_mirror
echo [2/6] 默认源失败,改用 npmmirror 解释器镜像重试 ...
set "UV_PYTHON_INSTALL_MIRROR=https://registry.npmmirror.com/-/binary/python-build-standalone/"
"%UV%" venv .venv --python 3.12
if errorlevel 1 goto venv_failed
:have_venv
set "PY=.venv\Scripts\python.exe"
if not "%DRY%"=="1" goto detect
if exist ".venv\Scripts\python.exe" goto detect
where python >nul 2>&1
if not errorlevel 1 python -c "import sys" >nul 2>&1
if not errorlevel 1 (set "PY=python" & goto detect)
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 (set "PY=py" & goto detect)
echo [3/6] (dry-run) 本机没有可用 Python,跳过 GPU 检测,按 cu128 展示
set "CU=cu128"
goto have_cu
:venv_failed
echo [install] 错误: 创建 .venv 失败。若为网络问题,可设置 UV_PYTHON_INSTALL_MIRROR 为可用镜像后重跑。
pause
exit /b 1
:detect

rem ---------- [3/6] CUDA 决策 ----------
if defined FORCE_CU goto force_cu
echo [3/6] 检测 GPU 与驱动,选择 CUDA 轮子 ...
"%PY%" tools\cuda_detect.py --summary
if errorlevel 1 goto detect_failed
"%PY%" tools\cuda_detect.py --quiet > "%~dp0_cu_tmp.txt"
set "CU="
set /p CU=<"%~dp0_cu_tmp.txt"
del "%~dp0_cu_tmp.txt" >nul 2>&1
if defined CU goto have_cu
echo [install] 错误: 未能确定 CUDA 轮子,请用 --cuda 126|128|130 手动指定后重跑。
pause
exit /b 1
:force_cu
set "CU=%FORCE_CU%"
echo [3/6] 使用手动指定的 CUDA 轮子: %CU%
goto have_cu
:detect_failed
echo [install] 错误: GPU/驱动检测失败,见上方提示。
pause
exit /b 1
:have_cu
echo [3/6] 已选择: %CU%

rem ---------- [4/6] torch ----------
set "UV_LINK_MODE=copy"
echo [4/6] 安装 torch 2.10.0+%CU% + torchvision 0.25.0(约 2.5 GB,需要几分钟)...
if "%DRY%"=="1" (
  echo [dry-run] uv pip install torch==2.10.0+%CU% torchvision==0.25.0 --index-url https://download.pytorch.org/whl/%CU%
  goto have_torch
)
"%UV%" pip install --python .venv "torch==2.10.0+%CU%" "torchvision==0.25.0" --index-url "https://download.pytorch.org/whl/%CU%"
if errorlevel 1 goto torch_failed
:have_torch
echo [4/6] torch 就绪
goto deps_step
:torch_failed
echo [install] 错误: torch 安装失败。多为网络抖动,直接重跑本脚本即可(已装部分会复用)。
pause
exit /b 1

rem ---------- [5/6] 其余依赖 ----------
:deps_step
echo [5/6] 安装其余依赖(flask/diffusers/bitsandbytes/modelscope 等;镜像顺序: 清华 → 阿里云 → 官方源)...
if "%DRY%"=="1" (
  echo [dry-run] uv pip install -r requirements.txt modelscope [镜像回退: 清华 → 阿里云 → 官方源]
  goto have_deps
)
if not defined UV_DEFAULT_INDEX set "UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
"%UV%" pip install --python .venv -r requirements.txt modelscope
if not errorlevel 1 goto deps_ok
echo [5/6] 当前镜像失败,换阿里云镜像重试 ...
set "UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple"
"%UV%" pip install --python .venv -r requirements.txt modelscope
if not errorlevel 1 goto deps_ok
echo [5/6] 阿里云也失败,改用官方源(国内可能较慢) ...
set "UV_DEFAULT_INDEX=https://pypi.org/simple"
"%UV%" pip install --python .venv -r requirements.txt modelscope
if not errorlevel 1 goto deps_ok
goto deps_failed
:deps_ok
:have_deps
echo [5/6] 依赖就绪
goto check_step
:deps_failed
echo [install] 错误: 依赖安装失败(已依次尝试清华/阿里云/官方源等镜像)。请检查网络后重跑;若长时间失败,可设置 UV_DEFAULT_INDEX 为可用源。
pause
exit /b 1

rem ---------- [6/6] 自检 ----------
:check_step
echo [6/6] 自检: 导入关键包并验证 CUDA ...
if "%DRY%"=="1" (
  echo [dry-run] %PY% -c "import torch;assert torch.cuda.is_available()"
  goto done
)
"%PY%" -c "import torch,flask,tqdm,PIL,cv2,psd_tools,bitsandbytes;assert torch.cuda.is_available();print('torch',torch.__version__,'| GPU',torch.cuda.get_device_name(0),'|',round(torch.cuda.get_device_properties(0).total_memory/2**30,1),'GiB')"
if errorlevel 1 goto check_failed
:done
echo ============================================================
echo  环境安装完成!
echo  下一步:
echo    1) 双击 download_models.bat  下载模型(NF4 对 5.4 GB / bf16 对 12.8 GB)
echo    2) 双击 start.bat            启动 WebUI
echo ============================================================
pause
exit /b 0
:check_failed
echo [install] 错误: 自检未通过。若提示 CUDA 不可用,多为驱动过旧或 CUDA 轮子不匹配:
echo     更新驱动后重跑,或用 --cuda 换一个轮子(40 系常用 126/128,50 系常用 128/130)。
pause
exit /b 1
