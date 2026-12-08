param(
    [int]$Port = 8783
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $python = if ($env:DEMO_PYTHON) { $env:DEMO_PYTHON } else { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
    if (-not (Test-Path -LiteralPath $python)) {
        throw 'Create .venv following README.md, or set DEMO_PYTHON to a configured Python executable.'
    }
    if (-not (Test-Path 'frontend/dist/index.html')) {
        throw 'Run npm ci and npm run build in frontend first.'
    }
    if (-not (Test-Path 'model_release/pose_landmarker_full.task')) {
        throw 'Run setup_samples.ps1 to install the pose model and sample clips.'
    }
    & $python -m uvicorn backend.server:app --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
