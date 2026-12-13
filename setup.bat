@echo off
setlocal EnableDelayedExpansion

REM Cross-platform Windows setup & repair script (uv-first, pip fallback)
cd /d "%~dp0"

echo ==================================================
echo  AI Student Attention Monitoring System - Setup
echo ==================================================

set "RUN_TESTS=0"
set "FORCE_FIX=0"

:parse_args
if "%~1"=="" goto :after_args
if /I "%~1"=="--test" set "RUN_TESTS=1"
if /I "%~1"=="test" set "RUN_TESTS=1"
if /I "%~1"=="--fix" set "FORCE_FIX=1"
if /I "%~1"=="--reinstall" set "FORCE_FIX=1"
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage
shift
goto :parse_args

:usage
echo Usage: setup.bat [--test] [--fix]
echo   --test   Run pytest verification after setup
echo   --fix    Recreate .venv cleanly and resync dependencies
exit /b 0

:after_args
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"

where uv >nul 2>&1
if %ERRORLEVEL%==0 goto :uv_ready

echo [0/4] 'uv' not found. Installing uv automatically...
where powershell >nul 2>&1
if %ERRORLEVEL%==0 (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
where uv >nul 2>&1
if %ERRORLEVEL%==0 goto :uv_ready

where winget >nul 2>&1
if %ERRORLEVEL%==0 (
    echo Trying winget fallback for uv...
    winget install --id=astral-sh.uv -e --accept-source-agreements --accept-package-agreements
)

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
where uv >nul 2>&1
if %ERRORLEVEL%==0 goto :uv_ready

echo Warning: Could not install 'uv' automatically. Falling back to system Python + pip.
goto :pip_fallback

:uv_ready
for /f "delims=" %%V in ('uv --version') do set "UV_VER=%%V"
echo [1/4] Using !UV_VER!. Ensuring Python 3.12...
uv python find 3.12 >nul 2>&1
if errorlevel 1 (
    uv python install 3.12
    if errorlevel 1 goto :error
)

set "NEED_NEW_VENV=0"
if "%FORCE_FIX%"=="1" set "NEED_NEW_VENV=1"
if not exist ".venv\Scripts\python.exe" set "NEED_NEW_VENV=1"
if "%NEED_NEW_VENV%"=="1" goto :create_venv

for /f "delims=" %%P in ('".venv\Scripts\python.exe" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2^>nul') do set "VENV_PY_VER=%%P"
if not "!VENV_PY_VER!"=="3.12" (
    echo Detected .venv Python '!VENV_PY_VER!' instead of 3.12. Recreating .venv...
    set "NEED_NEW_VENV=1"
)

:create_venv
if "%NEED_NEW_VENV%"=="1" (
    uv venv --python 3.12 --clear .venv
    if errorlevel 1 goto :error
)

echo [2/4] Syncing project dependencies with uv...
uv sync --frozen
if not errorlevel 1 goto :verify_model

uv sync
if not errorlevel 1 goto :verify_model

".venv\Scripts\python.exe" -c "import cv2, mediapipe, streamlit, plotly, pandas, sklearn, fpdf" >nul 2>&1
if not errorlevel 1 (
    echo Warning: 'uv sync' failed - possibly offline - continuing with existing .venv...
    goto :verify_model
)
echo Error: 'uv sync' failed and .venv is incomplete.
goto :error

:pip_fallback
set "PYTHON_CMD="
where py >nul 2>&1
if %ERRORLEVEL%==0 (
    py -3.12 --version >nul 2>&1 && set "PYTHON_CMD=py -3.12"
    if not defined PYTHON_CMD py -3.11 --version >nul 2>&1 && set "PYTHON_CMD=py -3.11"
    if not defined PYTHON_CMD py -3.13 --version >nul 2>&1 && set "PYTHON_CMD=py -3.13"
    if not defined PYTHON_CMD py -3 --version >nul 2>&1 && set "PYTHON_CMD=py -3"
)

if not defined PYTHON_CMD (
    where python >nul 2>&1
    if %ERRORLEVEL%==0 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
    echo Error: Neither 'uv' nor Python 3.11+ was found on PATH.
    echo Please install uv from https://docs.astral.sh/uv/ or Python 3.12 from https://www.python.org/downloads/
    goto :error
)

echo [1/4] Using %PYTHON_CMD% to create virtual environment...
if "%FORCE_FIX%"=="1" (
    if exist ".venv" rmdir /s /q ".venv"
)
if not exist ".venv\Scripts\python.exe" (
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto :error
)

echo [2/4] Upgrading pip and installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :error

:verify_model
echo [3/4] Checking MediaPipe FaceLandmarker model asset...
".venv\Scripts\python.exe" -c "from detection.face_detection import ensure_face_landmarker_model; print('Model ready:', ensure_face_landmarker_model())"
if errorlevel 1 goto :error

echo [4/4] Verifying core imports...
".venv\Scripts\python.exe" -c "import cv2, mediapipe, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"
if errorlevel 1 goto :error

if "%RUN_TESTS%"=="1" (
    echo Running pytest verification...
    where uv >nul 2>&1
    if %ERRORLEVEL%==0 (
        uv run --no-sync pytest -v
    ) else (
        ".venv\Scripts\python.exe" -m pytest -v
    )
    if errorlevel 1 goto :error
)

echo.
echo Setup complete! Start the dashboard with:
echo   run.bat
exit /b 0

:error
echo.
echo Setup failed with error code %ERRORLEVEL%.
exit /b 1
