@echo off
setlocal EnableDelayedExpansion

REM Cross-platform uv-first Windows launcher script (CMD)
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"

set "PORT=8501"
set "RUN_TESTS=0"
set "HEADLESS="
set "FORCE_SYNC=0"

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
if /I "%~1"=="--headless" (
    set "HEADLESS=--server.headless true"
    shift
    goto :parse_args
)
if /I "%~1"=="--sync" (
    set "FORCE_SYNC=1"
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
echo Usage: run.bat [--test] [--port 8501] [--headless] [--sync]
echo   --test       Run unit tests instead of launching the dashboard
echo   --port PORT  Streamlit server port (default: 8501)
echo   --headless   Run Streamlit in headless mode
echo   --sync       Run 'uv sync --locked' before executing
exit /b 0

:after_args
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Running setup.bat first...
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
)

where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    set "USE_UV=1"
    if "%FORCE_SYNC%"=="1" (
        uv sync --locked --python 3.12
        if errorlevel 1 uv sync --python 3.12
        if errorlevel 1 exit /b 1
    )
) else (
    set "USE_UV=0"
)

if "%RUN_TESTS%"=="1" (
    echo Running pytest...
    if "%USE_UV%"=="1" (
        uv run --no-sync pytest -v
    ) else (
        ".venv\Scripts\python.exe" -m pytest -v
    )
    exit /b %ERRORLEVEL%
)

echo Starting AI Student Attention Monitoring System on http://localhost:%PORT% ...
if "%USE_UV%"=="1" (
    uv run --no-sync streamlit run app.py --server.port %PORT% %HEADLESS%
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
