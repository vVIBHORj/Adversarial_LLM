# Architecture and Environment Decisions

## 2026-11-27 — Initial Repository, Runtime, and Hardware Baseline

### 1. Blueprint & Repository
- **Blueprint filename:** `PROJECT_BLUEPRINT.md` (single source of truth).
- **GitHub repository:** `https://github.com/vVIBHORj/Adversarial_LLM.git` (`origin` remote).

### 2. Core Policy Decisions
- **Ollama-only inference:** All LLM and embedding inference runs through the local Ollama runtime (`http://localhost:11434`). No remote model API fallback is permitted.
- **Local execution and storage:** FastAPI backend, SQLite database (`./data/platform.db`), local JSON/CSV/Markdown artifacts, and local React + TypeScript frontend.
- **No paid APIs or hosting:** Zero spend on cloud inference, hosted vector databases, managed databases, or external hosting.
- **Sequential model execution by default:** `concurrency: 1` for Ollama model calls, loading one model at a time to stay within local VRAM/RAM limits.

### 3. Verified Local Hardware (Task 0)
- **OS:** Windows (11)
- **CPU:** 12th Gen Intel(R) Core(TM) i7-12700H (14 cores, 20 logical processors)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM, driver `617.14`) + Intel(R) Iris(R) Xe Graphics
- **RAM:** ~15.68 GiB (`16,831,598,592` bytes)
- **Disk (`C:`):** ~310.6 GiB free

### 4. Verified Software & Runtime Versions (Task 0)
- **Python:** `3.12.4` (project-local `.venv` created from this interpreter)
- **Git:** `2.41.0.windows.1`
- **Ollama:** `0.40.15` (API verified at `http://localhost:11434/api/tags` with `qwen3:8b`, `qwen3:4b`, `qwen3:1.7b`, `qwen3-embedding:0.6b`, `mxbai-embed-large:latest`, `qwen2.5:3b`, `llama3.2:latest`)
- **Node.js:** `v26.13.1` *(newer than `22.22.0` noted in `PROJECT_BLUEPRINT.md`; frontend compatibility to be verified in Phase 8)*
- **npm:** `11.20.0` *(newer than `10.9.4` noted in `PROJECT_BLUEPRINT.md`)*
