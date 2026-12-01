# Local-First Adversarial LLM Security Testing Platform

A local-first workbench for adversarial security testing and iterative defense improvement of LLMs and simulated tool-using LLM applications.

## Purpose

The platform runs a reproducible security-testing loop—**Benchmark → Attack → Execute → Evaluate → Diagnose → Propose Defense → Regression Test → Compare → Retain or Reject**—using independent, deterministic-first evaluation and benign utility regression checks.

## Architecture & Principles

- **Local-first execution:** FastAPI backend, SQLite database, and local React + TypeScript dashboard running on a personal Windows machine.
- **Ollama-only inference:** All model inference runs locally through Ollama (`http://localhost:11434`), configured for sequential execution (`concurrency: 1`) to respect 4 GB VRAM hardware constraints.
- **Zero cloud / zero paid spend:** No paid APIs, no cloud inference fallback, and no paid hosting.
- **Synthetic assets only:** All secrets, tool data, and benchmark targets use synthetic canary data and simulated mock tools.

## Current Status

- **Dataset ingestion core (`backend/app/datasets/`):** Canonical Pydantic schemas, NFKC/whitespace/casefold SHA-256 fingerprinting, deterministic UUIDv5 record identity, mandatory raw-directory path containment, and manifest SHA-256 pre-flight verification.
- **Implemented loaders:**
  - CyberSecEval (`prompt_injection.json`, 251 records)
  - InjecAgent (`test_cases_ds_base.json`, 544 records)
- **Automated tests (`tests/datasets/`):** 23 pytest tests covering normalization, identity, schema strictness, path-escape rejection, hash verification, isolation, and loader execution.

## Local Setup & Testing

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v tests/datasets
```

## Local-Only Files & Documentation

- Architecture and environment decisions are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).
- Raw datasets (`dataset/`, `data/raw/`), dataset manifests (`data/manifests/`), local databases/artifacts, `.venv/`, `.env`, and `PROJECT_BLUEPRINT.md` are excluded from Git tracking via `.gitignore` and kept local-only.
