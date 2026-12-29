@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] The project Python environment is missing. Follow README.md setup.
    if /I not "%~1"=="--check" pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
".venv\Scripts\python.exe" -B -c "from studyrag.desktop.app import launch"
if errorlevel 1 (
    echo [ERROR] The desktop imports failed. Check the Python install in README.md.
    if /I not "%~1"=="--check" pause
    exit /b 1
)
if /I "%~1"=="--check" (
    echo [OK] The desktop imports succeeded.
    exit /b 0
)
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True"
if not exist "data" mkdir "data"
start "" ".venv\Scripts\pythonw.exe" -B -m studyrag desktop >>"data\desktop.log" 2>&1
exit /b 0
