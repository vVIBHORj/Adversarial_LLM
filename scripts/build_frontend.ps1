# Builds the dashboard into frontend/dist so the backend can serve it at http://127.0.0.1:8000/
$root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $root "frontend")
if (-not (Test-Path "node_modules")) { npm install }
npm run build
