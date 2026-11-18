@echo off
setlocal enableextensions
rem ============================================================
rem  See-through Fast launcher
rem    start.bat                start WebUI (default http://127.0.0.1:8765)
rem    start.bat --port 9000    forward args to webui.py
rem    start.bat cli ^<args...^>  CLI inference (run_infer.py)
rem    start.bat mcp            start MCP server (stdio; MCP clients should
rem                              use "python mcp_server.py" directly)
rem  Python pick: .venv\Scripts\python.exe > env SEETHROUGH_PYTHON > PATH
rem  Docs: README.md / agent.md (Chinese)
rem ============================================================
cd /d "%~dp0"

rem ---- pick python (silent, shared by all modes) ----
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if defined SEETHROUGH_PYTHON set "PY=%SEETHROUGH_PYTHON%"
if not defined PY set "PY=python"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo [start] no usable Python found: "%PY%" 1>&2
    echo [start] fix: point SEETHROUGH_PYTHON to a full python.exe, e.g. run once in a terminal: 1>&2
    echo        setx SEETHROUGH_PYTHON "C:\path\to\python.exe" 1>&2
    echo [start] then double-click this file again. Or install Python into PATH and disable the Store "python" alias. 1>&2
    pause
    exit /b 1
)

if /i "%~1"=="mcp" goto mcp

echo [start] Python: %PY%

rem ---- dependency check (auto-install; mcp mode needs none) ----
%PY% -c "import torch, flask, tqdm, PIL, cv2, psd_tools" >nul 2>&1
if errorlevel 1 (
    echo [start] deps missing, installing requirements.txt ...
    %PY% -m pip install -r requirements.txt
    %PY% -c "import torch, flask, tqdm, PIL, cv2, psd_tools" >nul 2>&1
    if errorlevel 1 (
        echo [start] dependency install failed, see pip output above
        pause
        exit /b 1
    )
)

if /i "%~1"=="cli" goto cli
goto webui

:webui
echo [start] model dir: --model_dir ^| env SEETHROUGH_MODEL_DIR ^| models\SeeThrough
echo [start] missing models auto-download: HF (set HF_ENDPOINT for mirror), fallback ModelScope
echo [start] starting WebUI; your default browser will open automatically ...
"%PY%" webui.py --open-browser %*
echo [start] WebUI exited
pause
exit /b 0

:cli
set "REST="
for /f "tokens=1,* delims= " %%a in ("%*") do set "REST=%%b"
%PY% run_infer.py %REST%
exit /b %errorlevel%

:mcp
%PY% mcp_server.py
exit /b %errorlevel%
