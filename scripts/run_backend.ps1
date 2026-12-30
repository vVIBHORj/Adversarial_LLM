# Starts the FastAPI backend on localhost only. It also serves the built dashboard (frontend/dist).
param([int]$Port = 0)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
# Optional .env (copy .env.example); variables already set in the shell win.
if (Test-Path ".env") {
    foreach ($line in Get-Content ".env") {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$' -and -not (Test-Path "env:$($Matches[1])")) {
            Set-Item "env:$($Matches[1])" $Matches[2]
        }
    }
}
if ($Port -eq 0) { $Port = if ($env:BACKEND_PORT) { [int]$env:BACKEND_PORT } else { 8000 } }
& (Join-Path $root ".venv\Scripts\python.exe") -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
