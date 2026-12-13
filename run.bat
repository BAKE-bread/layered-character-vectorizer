@echo off
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"

if exist "%PY%" (
  "%PY%" -c "import urllib.request,json; d=json.load(urllib.request.urlopen('http://127.0.0.1:7870/api/status',timeout=1)); assert d.get('ok')" >nul 2>nul
  if not errorlevel 1 (
    start "" "http://127.0.0.1:7870/"
    exit /b 0
  )
)

if not exist "%PY%" (
  echo [PaperCut] 正在初始化本地 Python 虚拟环境...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
  if errorlevel 1 (
    echo [PaperCut] 未找到可用的 Python 3.10+ 解释器，请先安装 Python。
    pause
    exit /b 1
  )
  "%PY%" -m pip install -e .
  if errorlevel 1 (
    echo [PaperCut] 依赖安装未完成，请检查网络或手动安装 torch / torchvision 后重试。
    pause
    exit /b 1
  )
)

"%PY%" -m lcvg serve --port 7870
if errorlevel 1 (
  echo [PaperCut] 工作台未能正常启动，请运行 "%PY% -m lcvg check" 查看缺失项。
  pause
  exit /b 1
)
