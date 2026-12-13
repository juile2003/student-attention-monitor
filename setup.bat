@echo off
setlocal EnableDelayedExpansion

REM Cross-platform uv-first Windows setup script (CMD)
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"

echo ==================================================
echo  AI Student Attention Monitoring System - uv Setup
echo ==================================================

set "RUN_TESTS=0"
if /I "%~1"=="--test" set "RUN_TESTS=1"
if /I "%~1"=="test" set "RUN_TESTS=1"
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage

where uv >nul 2>&1
if not %ERRORLEVEL%==0 (
    echo [1/4] 'uv' not found. Installing uv via PowerShell...
    where powershell >nul 2>&1
    if %ERRORLEVEL%==0 (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
    )
)

where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    set "USE_UV=1"
    echo [1/4] Detected 'uv'. Ensuring Python 3.12 and syncing .venv...
    uv python install 3.12 >nul 2>&1
    if exist "uv.lock" (
        uv sync --locked --python 3.12
        if errorlevel 1 uv sync --python 3.12
    ) else (
        uv sync --python 3.12
    )
    if errorlevel 1 goto :error
    goto :verify_model
)

set "USE_UV=0"
echo Warning: Could not install 'uv'. Falling back to Python venv + pip...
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
    echo Error: Python 3.12+ was not found on PATH and uv could not be installed.
    echo Please install uv: https://docs.astral.sh/uv/getting-started/installation/
    goto :error
)

echo [1/4] Using %PYTHON_CMD% to create virtual environment...
if not exist ".venv\Scripts\python.exe" (
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto :error
)

echo [1b/4] Upgrading pip and installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :error

:verify_model
echo [2/4] Checking MediaPipe FaceLandmarker model asset...
if "%USE_UV%"=="1" (
    uv run --no-sync python -c "from detection.face_detection import ensure_face_landmarker_model; print('Model ready:', ensure_face_landmarker_model())"
) else (
    ".venv\Scripts\python.exe" -c "from detection.face_detection import ensure_face_landmarker_model; print('Model ready:', ensure_face_landmarker_model())"
)
if errorlevel 1 goto :error

echo [3/4] Verifying core imports (OpenCV, MediaPipe, NumPy 2+, PyArrow, Streamlit)...
if "%USE_UV%"=="1" (
    uv run --no-sync python -c "import cv2, mediapipe, numpy, pyarrow, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"
) else (
    ".venv\Scripts\python.exe" -c "import cv2, mediapipe, numpy, pyarrow, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"
)
if errorlevel 1 goto :error

if "%RUN_TESTS%"=="1" (
    echo [4/4] Running pytest verification...
    if "%USE_UV%"=="1" (
        uv run --no-sync pytest -v
    ) else (
        ".venv\Scripts\python.exe" -m pytest -v
    )
    if errorlevel 1 goto :error
) else (
    echo [4/4] Skipping pytest ^(pass --test to run tests^).
)

echo.
echo Setup complete! Start the dashboard with:
if "%USE_UV%"=="1" (
    echo   run.bat   ^(or: uv run streamlit run app.py^)
) else (
    echo   run.bat
)
exit /b 0

:usage
echo Usage: setup.bat [--test]
echo   --test   Run pytest verification after setup
exit /b 0

:error
echo.
echo Setup failed with error code %ERRORLEVEL%.
exit /b 1
