# Starts the FastAPI backend on localhost only. It also serves the built dashboard (frontend/dist).
param([int]$Port = 8000)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& (Join-Path $root ".venv\Scripts\python.exe") -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
