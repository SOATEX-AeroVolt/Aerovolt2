$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$VenvDir = ".venv"
if ((Test-Path ".venv") -and -not (Test-Path ".venv\Scripts\python.exe")) {
    $VenvDir = ".venv-win"
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python virtual environment ($VenvDir)..."
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3 -m venv $VenvDir
    } else {
        python -m venv $VenvDir
    }
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r requirements.txt
}

Write-Host "Starting AeroVolt Grid Operator Server at http://127.0.0.1:8000"
& $VenvPython -m uvicorn app:app --host 127.0.0.1 --port 8000
