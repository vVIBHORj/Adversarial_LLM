# Starts the Vite dev server (http://127.0.0.1:5173) proxying /api to the backend.
param([int]$BackendPort = 8000)
$root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $root "frontend")
if (-not (Test-Path "node_modules")) { npm install }
$env:BACKEND_PORT = "$BackendPort"
npm run dev
