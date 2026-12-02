@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import urllib.request,json; d=json.load(urllib.request.urlopen('http://127.0.0.1:7870/api/status',timeout=1)); assert d.get('ok')" >nul 2>nul
  if not errorlevel 1 (
    start "" "http://127.0.0.1:7870/"
    exit /b 0
  )
)

if not exist ".venv\Scripts\python.exe" (
  echo [LCVG] 正在初始化本地 Python 虚拟环境...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
  if errorlevel 1 exit /b 1
  ".venv\Scripts\python.exe" -m pip install -e .
  if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -m lcvg serve --port 7870
