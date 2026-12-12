@echo off
setlocal EnableDelayedExpansion

REM Cross-platform Windows setup script
cd /d "%~dp0"

echo ==================================================
echo  AI Student Attention Monitoring System - Setup
echo ==================================================

set "RUN_TESTS=0"
if /I "%~1"=="--test" set "RUN_TESTS=1"
if /I "%~1"=="test" set "RUN_TESTS=1"

where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    echo [1/4] Detected 'uv'. Syncing Python 3.12 environment...
    if not exist ".venv\Scripts\python.exe" (
        uv venv --python 3.12 .venv
        if errorlevel 1 uv venv .venv
    )
    uv sync
    if errorlevel 1 goto :error
    goto :verify_model
)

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
    echo Error: Python 3.11 or 3.12 was not found on PATH.
    echo Please install Python 3.12 from https://www.python.org/downloads/
    goto :error
)

echo [1/4] Using %PYTHON_CMD% to create virtual environment...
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
    ".venv\Scripts\python.exe" -m pytest -v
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
