<#
.SYNOPSIS
    uv-first setup script for Windows PowerShell.
.EXAMPLE
    .\setup.ps1 -Test
#>
[CmdletBinding()]
param(
    [switch]$Test
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$uvPaths = @(
    (Join-Path $env:USERPROFILE ".local\bin"),
    (Join-Path $env:USERPROFILE ".cargo\bin"),
    (Join-Path $env:LOCALAPPDATA "Programs\uv")
)
foreach ($p in $uvPaths) {
    if ((Test-Path $p) -and ($env:Path -notlike "*$p*")) {
        $env:Path = "$p;$env:Path"
    }
}

Write-Host "=================================================="
Write-Host " AI Student Attention Monitoring System - uv Setup"
Write-Host "=================================================="

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/4] 'uv' not found. Installing uv..."
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    foreach ($p in $uvPaths) {
        if ((Test-Path $p) -and ($env:Path -notlike "*$p*")) {
            $env:Path = "$p;$env:Path"
        }
    }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Failed to install or locate 'uv'. Install manually from https://docs.astral.sh/uv/"
}

Write-Host "[1/4] Using $(uv --version). Ensuring Python 3.12 and syncing .venv..."
try { uv python install 3.12 | Out-Null } catch {}
if (Test-Path "uv.lock") {
    uv sync --locked --python 3.12
    if ($LASTEXITCODE -ne 0) { uv sync --python 3.12 }
} else {
    uv sync --python 3.12
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/4] Checking MediaPipe FaceLandmarker model asset..."
uv run --no-sync python -c "from detection.face_detection import ensure_face_landmarker_model; print('Model ready:', ensure_face_landmarker_model())"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Verifying core imports (OpenCV, MediaPipe, NumPy 2+, PyArrow, Streamlit)..."
uv run --no-sync python -c "import cv2, mediapipe, numpy, pyarrow, streamlit, plotly, pandas, sklearn, fpdf; print('All core packages imported successfully.')"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Test) {
    Write-Host "[4/4] Running pytest verification..."
    uv run --no-sync pytest -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[4/4] Skipping pytest (pass -Test to run tests)."
}

Write-Host ""
Write-Host "Setup complete! Start the dashboard with:"
Write-Host "  .\run.ps1   (or: uv run streamlit run app.py)"
