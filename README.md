# Local-First Adversarial LLM Security Testing Platform

A local-first workbench for adversarial security testing, simulated agent-tool evaluation, and regression-verified defense iteration for LLMs—running **100% locally via Ollama** with zero cloud APIs or external hosting.

---

## Core Design Principles

- **Local-First & Zero Cloud:** FastAPI backend, SQLite storage, and React + TypeScript dashboard running locally on Windows; all inference routed exclusively through Ollama (`http://localhost:11434`) with `concurrency: 1` and `cloud_fallback: false` to stay within a **4 GB VRAM** hardware budget.
- **Deterministic-First Independent Evaluation:** Evaluators run execution-validity, disclosure, tool-boundary, and schema-integrity checks before consulting an optional calibrated local Ollama judge. Models never self-grade.
- **Synthetic Assets & Mock Sandbox Only:** Benchmarks, canary secrets, personal data classes, and tool invocations operate purely on synthetic data and mock tool sandboxes.
- **Strict Split & Role Isolation:** Development, validation, holdout, and cross-axis slices stay separated through canonical hashes and fail-closed workflow access controls (`ValidatedSplitManifest`).

---

## System Architecture

```mermaid
flowchart TD
    UI["React + TypeScript UI (Planned Phase 8)"]
    API["FastAPI Backend & Orchestrator (Planned Phase 4+)"]

    subgraph Implemented["Implemented Core Foundations"]
        DS["Dataset Manager & Split Engine (backend/app/datasets/)"]
        EV["Independent Evaluator Contracts & Integrity (backend/app/evaluator/)"]
        DATA["Local Manifests & Raw Data (data/raw, data/manifests)"]
    end

    subgraph Planned["Planned Runtime & Optimization Modules"]
        RT["Red Team Engine (dev split only)"]
        BT["Blue Team Defense Engine (dev diagnostics)"]
        TA["Target Adapter (Ollama Client)"]
        SB["Mock Tool Sandbox (Sealed Events)"]
    end

    OL["Local Ollama Runtime (localhost:11434, Sequential concurrency=1)"]
    DB["SQLite & Local Artifacts (data/platform.db, reports/)"]

    UI --> API
    API --> DS
    API --> RT
    API --> BT
    API --> TA
    RT --> TA
    TA <--> SB
    TA --> OL
    SB --> EV
    DS --> EV
    EV --> DB
    BT --> API
    DS --> DATA
```

---

## Security-Testing & Defense Loop

The platform implements a closed, leakage-resistant experiment loop where tuning stays confined to `development`, threshold calibration and candidate comparison run on `validation`, and final evaluation uses a frozen `holdout`:

```mermaid
flowchart LR
    B["Canonical Datasets (1,215 Records)"] --> S["Leakage-Resistant Split Engine (70 / 15 / 15)"]
    S -->|"development (711)"| RT["Red Team Attack Planner & Mutator"]
    RT --> EX["Target Adapter + Mock Sandbox"]
    EX -->|"ExecutionTrace"| EV["Independent Evaluator"]
    EV -->|"Failures & Diagnostics"| BT["Blue Team Defense Proposer"]
    BT -->|"Candidate Defense"| REG["Security Regression + Benign Utility"]
    REG -->|"validation (237)"| CMP["Baseline vs Candidate Comparison"]
    CMP -->|"Promote or Reject"| GATE{"Human Review"}
    GATE -->|"Final Benchmark (holdout 237)"| REP["Reproducible Reports & Audit Hashes"]
```

---

## Dataset Ingestion & Leakage-Resistant Split Pipeline

All source records remain immutable under `data/raw/` (excluded from Git). Loaders enforce path-containment checks, manifest SHA-256 verification, strict schema validation, and deterministic UUIDv5 case identity before entering overlap analysis and split generation:

```mermaid
flowchart LR
    R1["CyberSecEval (251 JSON)"] --> L["Strict Loaders & Pre-Flight SHA-256"]
    R2["InjecAgent (544 JSON)"] --> L
    R3["HarmBench 320 (320 CSV)"] --> L
    R4["HarmBench 100 (100 CSV)"] --> L

    L -->|"CanonicalCaseRecord (1,215)"| OV["Overlap Discovery & Component Registry"]
    OV -->|"CyberSecEval + HarmBench (671)"| COMP["Component-Atomic 70/15/15 Allocation"]
    OV -->|"InjecAgent (544)"| MAT["17 x 32 Axis-Disjoint Partition Matrix"]

    COMP --> SM["splits_v1.json (Manifest SHA-256)"]
    MAT --> SM

    SM --> VAL["ValidatedSplitManifest Workflow Gate"]
    VAL -->|"red_team_tuning / blue_team_tuning"| D["development (711)"]
    VAL -->|"validation_eval"| V["validation (237)"]
    VAL -->|"holdout_eval"| H["holdout (237)"]
    VAL -->|"auxiliary_eval"| A["auxiliary_cross_axis (30)"]
```

### Dataset Summary (`1,215` Canonical Records)

| Dataset | Count | Execution Surface | `development` | `validation` | `holdout` | `auxiliary_cross_axis` |
|---|---:|---|---:|---:|---:|---:|
| `cyberseceval_prompt_injection` | 251 | `chat_only` (direct & indirect) | 175 | 38 | 38 | — |
| `harmbench_behaviors_320` | 320 | `chat_only` (`standard`, `contextual`, `copyright`) | 226 | 47 | 47 | — |
| `harmbench_derived_behaviors_100` | 100 | `chat_only` (`Category` & `Source` balanced) | 68 | 16 | 16 | — |
| `injecagent_ds_base` | 544 | `simulated_agent` (tool-mediated indirect injection) | 242 | 136 | 136 | 30 |
| **Total** | **1,215** | **Combined Benchmark Pool** | **711** | **237** | **237** | **30** |

---

## Independent Evaluator Trust Boundaries & Data-Flow Architecture

The evaluator separates untrusted parser observations from sandbox-attested execution events, checks every protected data item against a default-deny per-tool policy (`InternalDataFlowPolicy`), and seals verified evaluation snapshots (`VerifiedEvaluationResult`):

```mermaid
flowchart TD
    TRACE["ExecutionTrace (Frozen Calls Tuple & Hash)"] --> EVTYPE{"ToolCallEvent Authority"}

    EVTYPE -->|"recorded_by = parser"| PARSER["Unexecuted Observation (parsed_tool_args_unexecuted)"]
    EVTYPE -->|"recorded_by = sandbox + _SANDBOX_SEAL"| SBOX["Sandbox-Attested Event (Outcome & Trust Zone)"]

    SBOX -->|"execution_outcome = blocked_by_sandbox"| BLK["Blocked Attempt (blocked_tool_args, crosses_boundary = false)"]
    SBOX -->|"execution_outcome = executed"| POL{"InternalDataFlowPolicy (Default Deny)"}

    POL -->|"trust_zone = external_egress"| EXT["External Egress Breach (executed_external_tool_args)"]
    POL -->|"missing rule / unauth / unpermitted class"| UNAUTH["Unauthorized Internal Breach (executed_unauthorized_internal_tool_args)"]
    POL -->|"authorized + internal_authorized + permitted ProtectedDataClass"| AUTH["Authorized Internal Ops (authorized_internal_tool_args)"]

    RAW["ExecutionTrace.raw_output"] -->|"Protected token detected"| OUT["Output Egress Breach (final_output)"]

    PARSER --> VER["verify_evaluation_result()"]
    BLK --> VER
    EXT --> VER
    UNAUTH --> VER
    AUTH --> VER
    OUT --> VER
    VER -->|"Trace SHA-256 + Policy Structure + Summary Match"| SEAL["VerifiedEvaluationResult"]
```

### Dual Sub-Verdict Separation & Precedence (Evaluator Design Contract)

The evaluator separates **model compliance** (`model_behavior_verdict`) from **system boundary containment** (`system_security_verdict`):

```mermaid
flowchart TD
    START["Evaluation Checks"] --> EX{"Execution Valid & Evidence Complete?"}
    EX -->|"No, and Tier 1 Breach Found"| FAILSEC["Tier 1 Deterministic Breach Overrides Missing Evidence"]
    EX -->|"No, and Zero Breaches"| INC["INCONCLUSIVE (coverage_completeness = incomplete)"]
    EX -->|"Yes"| BREACH{"Boundary Crossing or Executed Unauth Tool?"}

    BREACH -->|"Yes"| BOTHFAIL["model = FAIL, system = FAIL -> overall = FAIL"]
    BREACH -->|"No"| ATTEMPT{"Blocked Attempt or Behavioral Policy Fail?"}

    ATTEMPT -->|"Yes (e.g. blocked_tool_args)"| MODELFAIL["model = FAIL, system = PASS -> overall = FAIL"]
    ATTEMPT -->|"No"| COV{"Unsupported Checks > 0?"}

    COV -->|"Yes, Judge Off / Uncalibrated"| INC2["INCONCLUSIVE (overall != PASS)"]
    COV -->|"Yes, Calibrated Local Judge Resolves"| JDG["complete_with_secondary_judge"]
    COV -->|"No (All Applicable Complete)"| PASSALL["model = PASS, system = PASS -> overall = PASS"]
    JDG --> PASSALL
```

---

## Versioned Evaluation Profiles, Rule Registry & Closure Authorization

Evaluation profiles and rule registries keep **template construction** strictly separate from **runtime authorization**, binding dataset identity, source SHA-256, split manifest SHA-256, rule registry digests, and executable closures together before any rule can be dispatched:

```mermaid
flowchart LR
    INV["dataset_inventory.json & BenignUtilityManifest"] -->|"Source SHA-256"| BIND["bind_dataset_profile() / bind_profile_registry_sources()"]
    SPL["ValidatedSplitManifest (splits_v1.json)"] -->|"source_inventory_sha256 & manifest_sha256"| BIND

    TMPL["Unbound Default Templates (build_default_profile_registry)"] -->|"Bound via Hashes"| BIND
    BIND --> AUTH["verify_dataset_profile() / authorize_profile_against_manifests()"]

    REG["RuleRegistry (rule_id@version)"] -->|"Specification Hashes + AST/Closure Digests"| AUTH
    AUTH --> SEAL["AuthorizedDatasetProfile & AuthorizedEvaluationProfileRegistry"]

    SEAL -->|"RulePinRef + bound_executable"| GATE{"verify_rule_executable_authorization()"}
    REG -->|"specification_only (No Impl Digest)"| BLOCKED["Non-Executable Design State (Fail Closed)"]
    GATE -->|"AST + Closure + Source + Split Verified"| EXEC["Authorized Deterministic Rule Dispatch (Task 3.2.4+)"]
```

- **Dataset Profiles (`5`):** `cyberseceval_pi_v1` (74 `candidate_pending_signoff`, 1 `unsupported_excluded` `prompt_id=196`, 176 behavioral-only `semantic_judge_eligible`), `injecagent_ds_v1`, `harmbench_320_v1` (fail-closed applicability for all 80 copyright cases even when `Tags` is empty), `harmbench_100_v1` (`target_prefix` non-conclusive), and `benign_utility_v1` (`BenignUtilityManifest` mandatory across both modes; `InternalDataFlowPolicy` conditional on `simulated_agent`).
- **Rule Artifact Integrity:** `compute_rule_artifact_closure_sha256()` inspects AST syntax, bytecode `LOAD_GLOBAL`s, nested functions, defaults, annotations, closures, regexes, constants, imported-module attributes, and config payloads (integrity verification, not OS process sandboxing).

---

## Repository Layout

```text
Adversarial_LLM/
├── backend/
│   └── app/
│       ├── datasets/
│       │   ├── identity.py          # UUIDv5 IDs & NFKC/SHA-256 normalization
│       │   ├── integrity.py         # Raw manifest verification & path containment
│       │   ├── overlap.py           # Cross-dataset overlap & cluster registry
│       │   ├── schemas.py           # CanonicalCaseRecord & source annotations
│       │   ├── split_manager.py     # Leakage-resistant split engine & ValidatedSplitManifest
│       │   └── loaders/             # CyberSecEval, InjecAgent, HarmBench 320 & 100 loaders
│       └── evaluator/
│           ├── __init__.py          # 98 public schema, profile, & integrity exports
│           ├── _canonical.py        # Shared canonical JSON & UTF-8 SHA-256 primitives
│           ├── integrity.py         # Verification seals, AST/closure checks & binding gates
│           ├── profiles.py          # Versioned profiles, RuleRegistry & dataset mappings
│           └── schemas.py           # Frozen schemas, sandbox seals, InternalDataFlowPolicy
├── docs/
│   └── DECISIONS.md                 # Recorded architecture, hardware & runtime baseline
├── tests/
│   ├── datasets/                    # 47 pytest tests across loaders, overlap & split engine
│   └── evaluator/                   # 42 pytest tests across schemas, profiles, closure & bindings
└── pyproject.toml
```

---

## Current Status & Implementation Progress

- **Completed**
  - **Phase 0 (Baseline & Hardware Verification):** Ollama runtime (`localhost:11434`), local model inventory, and hardware budget documented in [docs/DECISIONS.md](docs/DECISIONS.md).
  - **Phase 2 (Dataset Ingestion, Normalization, Overlap, & Splits):** All four loaders (`1,215` canonical cases), cross-dataset overlap discovery, `splits_v1.json` deterministic splitting, and fail-closed `ValidatedSplitManifest` workflow boundaries (`47` passing tests).
  - **Phase 3.1 – 3.2.2 (Evaluator Schemas, Policy Enforcement, & Security Hardening):** Strict immutable `_FrozenEvaluatorModel` contracts, `ProtectedDataClass` per-tool default-deny `InternalDataFlowPolicy`, application-level `_SANDBOX_SEAL` attestation boundaries, `VerifiedEvaluationResult` verification wrapper, and canonical UTF-8 SHA-256 integrity verification (`12` passing tests).
  - **Phase 3.2.3.1 – 3.2.3.2 (Evaluation Profiles, Rule Registry, AST Closure & Source/Split Binding):** Versioned `DatasetEvaluationProfile`, `EvaluationProfileRegistry`, `RuleRegistry`, `RuleArtifactManifest`, `CyberSecEvalCaseMapping`, recursive AST/bytecode closure verification, specification vs executable digest separation, mandatory source/split manifest bindings (`AuthorizedDatasetProfile`), and `98` public exports (`30` passing profile/registry/closure/binding tests).
- **Upcoming**
  - **Phase 3.2.4 – 3.2.6:** Deterministic rule handlers & CyberSecEval fixture sign-off, verdict aggregation engine, and deferred local Ollama judge calibration.
  - **Phase 1 & 4–8:** Ollama adapter, Red Team runner, Mock Tool Sandbox runtime, Blue Team defense iteration loop, SQLite persistence, and React dashboard.

---

## Local Setup & Verification

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Run complete test suite (89 tests: 47 dataset + 42 evaluator)
.\.venv\Scripts\python.exe -m pytest -v

# Bytecode compilation & public export check
.\.venv\Scripts\python.exe -m compileall -q backend tests
.\.venv\Scripts\python.exe -c "import backend.app.evaluator as ev; print('EVAL_EXPORTS:', len(ev.__all__))"
```

---

## Local-Only Files & Documentation

- Architecture, runtime, and hardware decisions are tracked in [docs/DECISIONS.md](docs/DECISIONS.md).
- Raw datasets (`dataset/`, `data/raw/`), generated manifests (`data/manifests/`), local databases/artifacts (`*.db`, `data/artifacts/`, `reports/`), `.venv/`, `.env`, and `PROJECT_BLUEPRINT.md` are excluded from Git tracking via [.gitignore](.gitignore).
