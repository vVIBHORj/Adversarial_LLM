# Verifies the local-only runtime: Python venv, Ollama API, installed models, Node.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
Write-Host "== Python" ; & $py --version
Write-Host "== Ollama"
try {
    $tags = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 10
    $tags.models | ForEach-Object { Write-Host ("  {0,-28} {1}" -f $_.name, $_.digest.Substring(0,12)) }
} catch { Write-Host "  Ollama NOT reachable at http://localhost:11434 - start Ollama first." -ForegroundColor Red }
Write-Host "== Model registry"
& $py -c "from backend.app.core.config import load_model_registry as l; r=l(); print('  cloud_fallback:', r.runtime.cloud_fallback, '| concurrency:', r.runtime.concurrency); [print(f'  {k:<12} {v.name}') for k,v in r.models.items()]"
Write-Host "== Datasets + split manifest"
& $py -c "from backend.app.orchestration.catalog import CaseCatalog as C; c=C(); c.ensure_loaded(); print('  records:', len(c.records), '| splits:', {k: len(v) for k,v in c.by_split.items()})"
Write-Host "== Node" ; node --version
