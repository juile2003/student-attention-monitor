<#
.SYNOPSIS
    uv-first launcher script for Windows PowerShell.
.EXAMPLE
    .\run.ps1
    .\run.ps1 -Test
    .\run.ps1 -Port 8502 -Headless
#>
[CmdletBinding()]
param(
    [int]$Port = 8501,
    [switch]$Test,
    [switch]$Headless,
    [switch]$Sync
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

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Virtual environment not found. Running setup.ps1 first..."
    & (Join-Path $ScriptDir "setup.ps1")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if ($Sync -and $hasUv) {
    uv sync --locked --python 3.12
    if ($LASTEXITCODE -ne 0) { uv sync --python 3.12 }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Test) {
    Write-Host "Running pytest..."
    if ($hasUv) {
        uv run --no-sync pytest -v
    } else {
        & ".venv\Scripts\python.exe" -m pytest -v
    }
    exit $LASTEXITCODE
}

Write-Host "Starting AI Student Attention Monitoring System on http://localhost:$Port ..."
$streamlitArgs = @("run", "app.py", "--server.port", "$Port")
if ($Headless) {
    $streamlitArgs += @("--server.headless", "true")
}

if ($hasUv) {
    uv run --no-sync streamlit @streamlitArgs
} else {
    & ".venv\Scripts\python.exe" -m streamlit @streamlitArgs
}
exit $LASTEXITCODE
