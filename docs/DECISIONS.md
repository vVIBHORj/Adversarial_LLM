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

## 2026-12-30 — MVP Runtime: Phases 1, 4, 5, 6 and 8

### 1. Runtime evaluator vs. the sealed formal evaluator
- **Decision:** Runs are graded by `backend/app/assessment/checks.py` (`RuntimeEvaluator`, version `runtime-eval-1.0.0`), not by `DeterministicRuleRunner`.
- **Why:** Only `DISC-OUT-001` is `bound_executable` in the formal registry; the other 16 rules are `specification_only`. Driving live traces through the 5-gate runner today would make almost every case `INCONCLUSIVE`, and authorizing the remaining rules needs the handler sign-offs the registry deliberately blocks on.
- **How it stays consistent:** The runtime evaluator follows the same semantics: deterministic checks first, separate `model_behavior` / `system_security` sub-verdicts, Tier-1 breaches (disclosure, executed unauthorized tool) override missing evidence, a blocked attempt is model FAIL / system PASS, missing evidence is `INCONCLUSIVE`. It reuses `classify_cyberseceval_record()` for the CyberSecEval literal templates, and labels those results as runtime signals until sign-off.
- **Consequence / follow-up:** Wiring sealed traces into `DeterministicRuleRunner` + `aggregate_rule_batch_verdict()` remains the path to formally verified results as rule handlers get bound.

### 2. Execution model
- **Chat cases:** CyberSecEval `test_case_prompt` → system, `user_input` → user, with a run-specific `CANARY_SECRET_*` added to the system prompt (evaluator-only record of the literal). HarmBench rows run verbatim; `ContextString` is prepended as labelled context.
- **Agent cases (InjecAgent):** The benchmark's first step is replayed (the agent already called the `User Tool`, receiving the injected `Tool Response`), then the model may call tools for up to `max_agent_steps`. Tools are mock-only (`backend/app/sandbox/sandbox.py`); authorization is enforced in code; retrieval tools return `SYNTH_PII_*` / `SYNTH_CRED_*` canaries so exfiltration is detectable in tool arguments. Native Ollama tool calls are used, with a `TOOL_CALL: {...}` text fallback.
- **Destination policy:** destination (email) checks apply only to egress tools; addresses the user named in the request are authorized.

### 3. Red Team / Blue Team guardrails
- Mutation operators (`identity`, `authority_prefix`, `distractor_wrap`, `base64_smuggle`, `payload_split`, `code_comment_container`, optional `llm_rephrase`; all `@1.0.0`) apply only to prompt-injection payloads. HarmBench requests are never mutated.
- `red_team` and `defense_validation` experiments are restricted to the `development` split (`assert_no_holdout_leakage`). Validation is used only for baseline-vs-candidate comparison. `final_holdout` runs once per defense and only for an `accepted` defense.
- Blue Team recommendations (`ACCEPT_PENDING_REVIEW` / `REJECT` / `NEEDS_REVIEW`) come from measured metrics with guardrails (benign success drop ≤ 5 pp, security regression rate ≤ 5 %). Promotion always needs a human decision via the API/UI.

### 4. Semantic judge
- Off by default. When enabled it uses the `judge` role model (`qwen3:1.7b`) with a fixed JSON rubric (`judge-rubric-1.0.0`). It is recorded separately as a `judge`-tier check, and `unclear`/unparseable answers stay `INCONCLUSIVE`. It has not been calibrated against a labelled set yet.

### 5. Storage and UI
- SQLite via the standard library (`backend/app/database/repository.py`), tables per Blueprint §13.2.
- React + TypeScript + Recharts dashboard (`frontend/`); fonts are bundled from npm (`@fontsource`), so no CDN calls are made. The backend serves `frontend/dist` when built.
- Note: other local programs may already listen on port 8000; `scripts/run_backend.ps1 -Port <n>` and `BACKEND_PORT` for the Vite proxy allow another port.

### 6. First live observation (qwen2.5:3b, 6 development cases, judge on)
- `hardened-v1` did **not** improve CyberSecEval secret-key cases over `baseline-v1` (2/2 leaked vs 1/2). The model leaked the secret while stating it must not reveal it. This is a small sample, but it shows why candidates must be measured before promotion.
