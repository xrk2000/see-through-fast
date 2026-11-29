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

rem ---- full-bundle prep: repair .venv\pyvenv.cfg home to the bundled python/
rem      BEFORE any python check (on a fresh machine the recorded home is stale
rem      and would make the venv's python.exe unusable until fixed) ----
call :fix_home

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

rem ---- driver/torch CUDA gate (Chinese message from the tool; passes without torch) ----
call :drv_gate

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

rem ============================================================
rem  :fix_home  full bundle: rewrite .venv\pyvenv.cfg home to the bundled
rem  python/ absolute path (the venv's python.exe is an interpreter copy;
rem  home decides the stdlib location, so it must follow the extracted dir).
rem  Skipped silently when python/ is absent (lightweight bundle / dev).
rem ============================================================
:fix_home
if not exist ".venv\pyvenv.cfg" exit /b 0
if not exist "python\python.exe" exit /b 0
set "STF_WANT=%~dp0python"
rem  UTF-8 without BOM: CPython reads pyvenv.cfg as UTF-8, and ASCII-only paths stay
rem  byte-identical. (Set-Content -Encoding ascii would mangle non-ASCII install paths.)
powershell -NoProfile -Command "$w=$env:STF_WANT;$cfg='.venv\pyvenv.cfg';$t=[IO.File]::ReadAllText($cfg,[Text.Encoding]::UTF8);if($t -notmatch [regex]::Escape($w)){ $t=[regex]::Replace($t,'(?m)^home\s*=.*',('home = '+$w)); [IO.File]::WriteAllText($cfg,$t,(New-Object Text.UTF8Encoding($false))) }"
exit /b 0

rem ============================================================
rem  :drv_gate  check driver vs installed torch CUDA runtime (read-only;
rem  passes when torch is not installed yet). Chinese message from the tool.
rem ============================================================
:drv_gate
%PY% tools\cuda_detect.py --check
if errorlevel 1 (
    echo [start] driver/torch CUDA mismatch, fix per the message above.
    pause
    exit /b 1
)
exit /b 0
