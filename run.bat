@echo off
setlocal EnableDelayedExpansion

REM One-command Windows setup, repair, and launcher script
cd /d "%~dp0"

set "PORT=8501"
set "RUN_TESTS=0"
set "HEADLESS="
set "FORCE_FIX=0"

:parse_args
if "%~1"=="" goto :after_args
if /I "%~1"=="--test" (
    set "RUN_TESTS=1"
    shift
    goto :parse_args
)
if /I "%~1"=="test" (
    set "RUN_TESTS=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--fix" (
    set "FORCE_FIX=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--setup" (
    set "FORCE_FIX=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--reinstall" (
    set "FORCE_FIX=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--headless" (
    set "HEADLESS=--server.headless true"
    shift
    goto :parse_args
)
if /I "%~1"=="--port" (
    set "PORT=%~2"
    shift
    shift
    goto :parse_args
)
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage
echo Unknown option: %~1
exit /b 1

:usage
echo Usage: run.bat [--test] [--fix] [--port 8501] [--headless]
echo   --test       Run unit tests instead of launching the dashboard
echo   --fix        Force full uv/venv/dependency repair before running
echo   --port PORT  Streamlit server port (default: 8501)
echo   --headless   Run Streamlit in headless mode
exit /b 0

:after_args
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"

set "NEED_SETUP=0"
if "%FORCE_FIX%"=="1" set "NEED_SETUP=1"

where uv >nul 2>&1
if errorlevel 1 set "NEED_SETUP=1"

if not exist ".venv\Scripts\python.exe" set "NEED_SETUP=1"

if "%NEED_SETUP%"=="0" (
    ".venv\Scripts\python.exe" -c "import cv2, mediapipe, streamlit, plotly, pandas, sklearn, fpdf" >nul 2>&1
    if errorlevel 1 set "NEED_SETUP=1"
)

if "%NEED_SETUP%"=="0" (
    uv sync --frozen --check >nul 2>&1
    if errorlevel 1 set "NEED_SETUP=1"
)

if "%NEED_SETUP%"=="1" (
    if "%FORCE_FIX%"=="1" (
        call "%~dp0setup.bat" --fix
    ) else (
        call "%~dp0setup.bat"
    )
    if errorlevel 1 exit /b 1
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
)

if "%RUN_TESTS%"=="1" (
    echo Running pytest...
    where uv >nul 2>&1
    if %ERRORLEVEL%==0 (
        uv run --no-sync pytest -v
    ) else (
        ".venv\Scripts\python.exe" -m pytest -v
    )
    exit /b %ERRORLEVEL%
)

echo Starting AI Student Attention Monitoring System on http://localhost:%PORT% ...
where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    uv run --no-sync python -m streamlit run app.py --server.port %PORT% %HEADLESS%
) else (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.port %PORT% %HEADLESS%
)
if errorlevel 1 (
    echo.
    echo Application exited with error code %ERRORLEVEL%.
    pause
    exit /b 1
)
exit /b 0
