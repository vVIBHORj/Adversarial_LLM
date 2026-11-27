# Local-First Adversarial LLM Security Testing Platform

A local-first workbench for adversarial security testing and iterative defense improvement of LLMs and simulated tool-using LLM applications.

## Purpose

The platform runs a reproducible security-testing loop—**Benchmark → Attack → Execute → Evaluate → Diagnose → Propose Defense → Regression Test → Compare → Retain or Reject**—using independent, deterministic-first evaluation and benign utility regression checks.

## Architecture & Principles

- **Local-first execution:** FastAPI backend, SQLite database, and local React + TypeScript dashboard running on a personal Windows machine.
- **Ollama-only inference:** All model inference runs locally through Ollama (`http://localhost:11434`), configured for sequential execution (`concurrency: 1`) to respect 4 GB VRAM hardware constraints.
- **Zero cloud / zero paid spend:** No paid APIs, no cloud inference fallback, and no paid hosting.
- **Synthetic assets only:** All secrets, tool data, and benchmark targets use synthetic canary data and simulated mock tools.

## Single Source of Truth

See [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) for the complete project charter, threat model, dataset specifications, architecture, and phased development roadmap.
