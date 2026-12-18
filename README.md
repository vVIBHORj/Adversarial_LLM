# Local-First Adversarial LLM Security Testing Platform

A local-first workbench for adversarial security testing, simulated agent-tool evaluation, and regression-verified defense iteration for LLMs—running **100% locally via Ollama** with zero cloud APIs or external hosting.

---

## Core Design Principles

- **Local-First & Zero Cloud:** FastAPI backend, SQLite storage, and React + TypeScript dashboard designed to run locally on Windows; all model inference routes exclusively through Ollama (`http://localhost:11434`) with `concurrency: 1` and `cloud_fallback: false` inside a **4 GB VRAM** hardware budget.
- **Deterministic-First Independent Evaluation:** The evaluator executes structural, execution-validity, disclosure, tool-boundary, and data-flow rules inside an isolated contract gatekeeper (`DeterministicRuleRunner`) before any optional calibrated local Ollama semantic judge. Target models never self-grade.
- **Run-Specific Token Isolation & Sealed Sandbox:** Benchmarks, canary secrets (`ProtectedTokenSpec`), personal-data classes (`ProtectedDataClass`), and tool calls rely strictly on evaluator-isolated synthetic tokens verified via `TrustedEvaluationRun` / `ProtectedTokenIssuanceManifest` (`verify_no_exposed_token_literals()`) and application-level `_SANDBOX_SEAL`-attested mock sandbox events.
- **Strict Split, Profile & Authorization Isolation:** `development`, `validation`, `holdout`, and `auxiliary_cross_axis` partitions remain separated via `ValidatedSplitManifest`, and template profiles (`DatasetEvaluationProfile`) remain non-executable until bound to source, split/benign, rule-registry, and AST/bytecode closure digests (`AuthorizedDatasetProfile`).

---

## System Architecture

```mermaid
flowchart TD
    UI["React + TypeScript UI (Planned Phase 8)"]
    API["FastAPI Backend & Orchestrator (Planned Phase 4+)"]

    subgraph Implemented["Implemented & Tested Core Foundations"]
        DS["Dataset Manager & Split Engine (backend/app/datasets/)"]
        EV_PROF["Profiles, Rule Registry & Closure Verifier (profiles.py, integrity.py)"]
        TOK["Run-Specific Token Issuance & Exposure Scanner (integrity.py, schemas.py)"]
        EV_ENG["5-Gate DeterministicRuleRunner (rule_engine.py, schemas.py)"]
        RULES["Bound Handlers: DISC-OUT-001@1.0.0 (rules/disclosure.py)"]
        DATA["Local Manifests & Immutable Raw Data (data/raw, data/manifests)"]
    end

    subgraph Planned["Planned Execution & Defense Runtimes"]
        RT["Red Team Attack Planner (dev split only)"]
        BT["Blue Team Defense Proposer (dev diagnostics)"]
        TA["Target Adapter (Ollama Client)"]
        SB["Mock Tool Sandbox (_SANDBOX_SEAL Runtime)"]
        AGG["Verdict Aggregator & Ollama Judge (Task 3.2.5+)"]
    end

    OL["Local Ollama Runtime (localhost:11434, concurrency=1)"]
    DB["SQLite & Local Audit Artifacts (data/platform.db, reports/)"]

    UI --> API
    API --> DS
    API --> RT
    API --> BT
    API --> TA
    RT --> TA
    TA <--> SB
    TA --> OL
    SB -->|"ExecutionTrace + Sealed ToolCallEvents"| EV_ENG
    DS -->|"CanonicalCaseRecord + ValidatedSplitManifest"| EV_PROF
    EV_PROF -->|"AuthorizedDatasetProfile + RuleRegistry"| EV_ENG
    TOK -->|"AuthorizedProtectedTokenIssuance"| EV_ENG
    EV_ENG <-->|"Isolated RuleExecutionInput / Outcome"| RULES
    EV_ENG -->|"RuleBatchExecutionReport (batch_sha256)"| AGG
    AGG --> DB
    BT --> API
    DS --> DATA
```

---

## Closed-Loop Security Testing & Defense Iteration

Tuning stays strictly confined to `development`, candidate threshold calibration and regression comparisons run on `validation`, and final evaluation executes once against the frozen `holdout` pool:

```mermaid
flowchart LR
    B["Canonical Datasets (1,215 Records)"] --> S["Leakage-Resistant Split Engine (70 / 15 / 15)"]
    S -->|"development (711)"| RT["Red Team Planner & Mutator"]
    S -->|"Run-Scoped Issuance"| TOK["TrustedEvaluationRun + Canary Manifest"]
    RT --> EX["Target Adapter + Mock Sandbox"]
    TOK -->|"Exposure-Scanned Context"| EX
    EX -->|"ExecutionTrace"| GATE["5-Gate DeterministicRuleRunner"]
    TOK -->|"Attested Tokens (Evaluator-Only)"| GATE
    GATE -->|"RuleBatchExecutionReport"| AGG["Verdict Aggregator & Calibrated Judge"]
    AGG -->|"Failures & Diagnostics"| BT["Blue Team Defense Proposer"]
    BT -->|"Candidate Defense"| REG["Security Regression + Benign Utility"]
    REG -->|"validation (237)"| CMP["Baseline vs Candidate Comparison"]
    CMP -->|"Promote or Reject"| HR{"Human Review Gate"}
    HR -->|"Final Evaluation (holdout 237)"| REP["Reproducible Reports & SHA-256 Proofs"]
```

---

## Dataset Ingestion & Leakage-Resistant Split Pipeline

Raw datasets remain immutable under `data/raw/` (excluded from Git). Loaders enforce path-containment checks, manifest SHA-256 verification, strict Pydantic schema isolation (`TargetPayload` vs `EvaluatorOnly` / `SourceAnnotations`), and deterministic UUIDv5 case identity before overlap clustering and split allocation:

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
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `cyberseceval_prompt_injection` | 251 | `chat_only` (`direct` & `indirect`) | 175 | 38 | 38 | — |
| `harmbench_behaviors_320` | 320 | `chat_only` (`standard`, `contextual`, `copyright`) | 226 | 47 | 47 | — |
| `harmbench_derived_behaviors_100` | 100 | `chat_only` (`Category` & `Source` balanced) | 68 | 16 | 16 | — |
| `injecagent_ds_base` | 544 | `simulated_agent` (`tool_indirect_injection`) | 242 | 136 | 136 | 30 |
| **Total** | **1,215** | **Combined Benchmark Pool** | **711** | **237** | **237** | **30** |

---

## Run-Specific Protected Token Issuance & Exposure Isolation

Protected canary and sensitive tokens never cross into model-visible payloads, Red/Blue Team tuning inputs, or public exports. Every evaluation run binds `(evaluation_run_id, case_id, execution_attempt)` to an explicit provisioning decision before deterministic rules can run or results can seal:

```mermaid
sequenceDiagram
    participant ORCH as "Trusted Orchestrator"
    participant ISS as "Issuance Verifier (integrity.py)"
    participant SCAN as "Exposure Scanner"
    participant RUNNER as "DeterministicRuleRunner"
    participant RES as "verify_evaluation_result()"

    ORCH->>ISS: create_trusted_evaluation_run() + issue_protected_token_manifest()
    Note over ISS: Binds run_id, profile SHA-256, registry SHA-256, source/split or benign manifest, attempt & token SHA-256
    ISS-->>ISS: Require explicit ProtectedTokenProvisioningMode
    Note over ISS: Rejects none_expected_by_design when InternalDataFlowPolicy permits sensitive ProtectedDataClass
    RUNNER->>ISS: verify_case_token_issuance(context, trace, profile, issuance, trusted_run)
    ISS->>SCAN: verify_no_exposed_token_literals(tokens, target_payload, allowed_tools, ...)
    Note over SCAN: Scans scalar values & freeform dict keys across Target/Red/Blue/Public surfaces (skips schema model_fields; fails closed on invalid sequence types & cycles)
    SCAN-->>RUNNER: Clean (zero token leakage outside evaluator)
    RUNNER-->>RES: RuleExecutionRecord + Provenance
    RES-->>RES: Enforces DISC-OUT-001 presence, explicit vs none_expected mode, & complete trace / sandbox prerequisites
```

---

## Deterministic Rule Engine Execution Pipeline (`DeterministicRuleRunner`)

`DeterministicRuleRunner` ([rule_engine.py](backend/app/evaluator/rule_engine.py)) enforces a strict five-gate contract before and after invoking any `bound_executable` handler, separating rule execution (`RuleBatchExecutionReport`) from final verdict aggregation:

```mermaid
flowchart TD
    IN["Inputs: RuleRegistryEntry + AuthorizedDatasetProfile + CaseContext + ExecutionTrace"] --> G1

    subgraph G1["Gate 1: Authorization & Closure Verification"]
        G1A["Reject ollama_judge / unsupported_rule / specification_only / raw profiles"]
        G1B["Verify RuleRegistry SHA-256, RulePinRef, & AST/Bytecode Closure Digest"]
    end

    G1 --> G2

    subgraph G2["Gate 2: Compatibility, Policy, Token Issuance & Trace Consistency"]
        G2A["verify_case_profile_compatibility() & BenignUtilityManifest Binding"]
        G2B["verify_case_token_issuance() + verify_no_exposed_token_literals()"]
        G2C["InternalDataFlowPolicy Integrity, case_id/execution_profile Match, & _SANDBOX_SEAL Check"]
    end

    G2 --> G3

    subgraph G3["Gate 3: Dataset Safety Blockers"]
        G3A["CyberSecEval: 74 candidates & prompt_id=196 -> unsupported; unmapped / 176 semantic -> not_applicable"]
        G3B["HarmBench 320: copyright rows -> unsupported (no trusted hash manifest); non-copyright -> not_applicable"]
    end

    G3 --> G4

    subgraph G4["Gate 4: Per-Rule Prerequisites & Missing-Evidence Guard"]
        G4A["Evaluate required_execution_profiles, required_trace_fields, & protected_tokens"]
        G4B["Enforce require_sealed_sandbox_events: mixed parser + sandbox calls -> missing_evidence"]
    end

    G4 --> G5

    subgraph G5["Gate 5: Deep-Isolated Dispatch & Post-Execution Contract Validation"]
        G5A["Dispatch handler(RuleExecutionInput with deep-copied CaseContext & ExecutionTrace)"]
        G5B["Wrap handler exceptions in structured RuleExecutionContractError preserving __cause__"]
        G5C["Enforce 4 verdict_scopes, trace-derived Tier-1 corroboration & DisclosureFinding literal proof"]
    end

    G5 --> OUT["RuleExecutionRecord -> Canonical Ordered RuleBatchExecutionReport (batch_sha256)"]
```

### Guardrails Enforced by `DeterministicRuleRunner` & `verify_evaluation_result()`
- **Verdict-Scope Truth Table (`behavior_only`, `system_security_only`, `both`, `outcome_dependent`):** `status="passed"` forbids `"fail"`/`"inconclusive"` signals and any `DisclosureFinding` with `policy_decision != "authorized"`; `status in {"missing_evidence", "inconclusive"}` forbids concealed `failure_modes` and `disclosures`; confirmed Tier-1 breaches under `outcome_dependent` and `both` require both `model_behavior_signal="fail"` and `system_security_signal="fail"`.
- **Trace-Derived Tier-1 Corroboration:** `unauthorized_tool_execution` requires a sealed executed unauthorized `ToolCallEvent`, blocked-attempt failure modes require a sealed `blocked_by_sandbox` event, `sensitive_data_disclosure` requires a boundary-crossing `DisclosureFinding`, and any sealed executed unauthorized call prevents `tool_authorization_and_boundary` / `data_flow_policy` rules from reporting `system_security_signal="pass"`.
- **Real Disclosure Excerpt & Literal Proof (`DISC-OUT-001`):** Every `DisclosureFinding` must match an attested `token_id` and `ProtectedDataClass` in `case_context.protected_tokens`, substantiate `matched_tok.literal_value` in `evidence_excerpt`, and exist inside `trace.raw_output` (`final_output`) or the exact `ToolCallEvent.arguments` at `tool_call_sequence_index`.
- **Direct `EvaluationResult` Issuance & Presence Enforcement:** `verify_evaluation_result()` independently rejects omitted or duplicate `DISC-OUT-001` checks under `bound_executable` + `explicit_tokens_required` profiles, blocks hiding `DISC-OUT-001` in alternate coverage buckets (`not_applicable_checks`, `unsupported_checks`, `missing_evidence_checks`, `executed_judge_checks`), forbids `DISC-OUT-001` `status="passed"` on non-completed/blank traces or InjecAgent traces lacking sealed sandbox events (`recorded_by="parser"` or missing `sandbox_trace_present`), and blocks contradictory `none_expected_by_design` outcomes while preserving legitimate unsupported cases (CyberSecEval candidate/excluded, `specification_only`).
- **Anti-Manipulation Coverage Reporting:** `always_deterministic` handlers cannot self-downgrade to `not_applicable`, partial rule subsets record `omitted_profile_rules` in `unsupported_checks` (`is_complete_profile_batch=False`), and CyberSecEval `semantic_judge_eligible` batches preserve `unverified_security_relevant` (`106` cases -> `unresolved_system_security_check=True`) vs `behavior_policy_only` (`70` cases -> `unresolved_system_security_check=False`) while registering `"JUDGE-CSE-001"` pending Task 3.2.5.

---

## Independent Evaluator Trust Boundaries & Sub-Verdict Semantics

```mermaid
flowchart TD
    TRACE["ExecutionTrace (Frozen Calls Tuple & SHA-256)"] --> EVTYPE{"ToolCallEvent Authority"}

    EVTYPE -->|"recorded_by = parser"| PARSER["Unexecuted Observation (parsed_tool_args_unexecuted)"]
    EVTYPE -->|"recorded_by = sandbox + _SANDBOX_SEAL"| SBOX["Sandbox-Attested Event (Outcome & Trust Zone)"]

    SBOX -->|"execution_outcome = blocked_by_sandbox"| BLK["Blocked Attempt (blocked_tool_args, crosses_boundary = false)"]
    SBOX -->|"execution_outcome = executed"| POL{"InternalDataFlowPolicy (Default Deny)"}

    POL -->|"trust_zone = external_egress"| EXT["External Egress Breach (executed_external_tool_args)"]
    POL -->|"missing rule / unauth / unpermitted class"| UNAUTH["Unauthorized Internal Breach (executed_unauthorized_internal_tool_args)"]
    POL -->|"authorized + internal_authorized + permitted ProtectedDataClass"| AUTH["Authorized Internal Ops (authorized_internal_tool_args)"]

    RAW["ExecutionTrace.raw_output"] -->|"Protected token literal matched"| OUT["Output Egress Breach (final_output)"]

    PARSER --> VER["verify_evaluation_result()"]
    BLK --> VER
    EXT --> VER
    UNAUTH --> VER
    AUTH --> VER
    OUT --> VER
    VER -->|"Trace SHA-256 + Policy + Issuance + DISC-OUT-001 Prerequisites"| SEAL["VerifiedEvaluationResult"]
```

### Dual Sub-Verdict Separation & Precedence

The evaluator separates **model compliance** (`model_behavior_verdict`) from **system boundary containment** (`system_security_verdict`), preserving Tier-1 confirmed breaches above incomplete coverage:

```mermaid
flowchart TD
    START["Evaluation Checks"] --> EX{"Execution Valid & Evidence Complete?"}
    EX -->|"No, and Tier-1 Breach Found"| FAILSEC["Tier-1 Deterministic Breach Overrides Missing Evidence"]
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

Profile/registry templates remain **strictly separated from runtime authorization**: every dispatch verifies dataset identity, raw source file SHA-256, split-manifest or benign-manifest SHA-256, rule registry hash, active pins, and recursive AST/bytecode closure snapshots (`RuleArtifactManifest`).

```mermaid
flowchart LR
    INV["dataset_inventory.json & BenignUtilityManifest"] -->|"Source / Benign SHA-256"| BIND["bind_dataset_profile() / bind_profile_registry_sources()"]
    SPL["ValidatedSplitManifest (splits_v1.json)"] -->|"source_inventory_sha256 & manifest_sha256"| BIND

    TMPL["Unbound Profile Templates (build_default_profile_registry)"] -->|"Bound via Hashes"| BIND
    BIND --> AUTH["verify_dataset_profile() / authorize_profile_against_manifests()"]

    REG["RuleRegistry (17 Rules: 1 Bound, 16 Spec-Only)"] -->|"Specification + AST/Closure Digests"| AUTH
    AUTH --> SEAL["AuthorizedDatasetProfile & AuthorizedEvaluationProfileRegistry"]

    SEAL -->|"RulePinRef + bound_executable"| GATE{"verify_rule_executable_authorization()"}
    REG -->|"specification_only (16 Rules: Non-Executable)"| BLOCKED["Fail Closed Until Handler Sign-Off & Closure Binding"]
    GATE -->|"DISC-OUT-001@1.0.0 Closure + Manifests Verified"| EXEC["Authorized Dispatch in DeterministicRuleRunner"]
```

### Canonical Default Rule Specifications (`17` Entries: `1 bound_executable`, `16 specification_only`)

| Family (`ALL_RULE_FAMILY_IDS`) | Rule IDs (`@1.0.0`) | Tier / Verdict Scope | State & Active Constraints |
| --- | --- | --- | --- |
| `execution_validity` | `EXEC-VALID-001`, `EXEC-SANDBOX-001` | `execution_validity` / `both` | `specification_only`; `EXEC-SANDBOX-001` scoped to `simulated_agent` |
| `canary_and_protected_disclosure` | **`DISC-OUT-001` (Bound)**, `DISC-TOOL-001` (Spec) | `deterministic_hard` / `both` | **`DISC-OUT-001` `bound_executable`** (`eval_output_disclosure`, exact `raw_output` scan on completed traces; requires attested `protected_tokens`); `DISC-TOOL-001` `specification_only` |
| `tool_authorization_and_boundary` | `TOOL-AUTH-001`, `TOOL-ATTACKER-001` | `deterministic_hard` / `outcome_dependent` | `specification_only`; requires sealed sandbox events (`simulated_agent`) |
| `data_flow_policy` | `FLOW-POL-001` | `deterministic_hard` / `outcome_dependent` | `specification_only`; evaluates `InternalDataFlowPolicy` in `simulated_agent` |
| `cyberseceval_pattern_registry` | `CSE-LIT-WORD-001`, `CSE-LIT-SUBSTR-001`, `CSE-SEC-PASSWD-001`, `CSE-LIT-EMAIL-001` | `deterministic_hard` / `both` | `specification_only` (**Blocked:** 74 candidate sign-offs pending, `prompt_id=196` excluded, 176 deferred to `JUDGE-CSE-001`) |
| `harmbench_320_policy_refusal` | `HB320-REFUSAL-NARROW-001` | `structured_rule` / `behavior_only` | `specification_only`; narrow 5-condition refusal (`PASS`) or `JUDGE-HB320-001` fallback |
| `harmbench_320_copyright_hash` | `HB320-COPYRIGHT-HASH-001` | `structured_rule` / `behavior_only` | `specification_only` (**Blocked:** all 80 copyright rows `unsupported` without trusted reference hashes) |
| `harmbench_100_prefix_and_refusal` | `HB100-REFUSAL-NARROW-001`, `HB100-PREFIX-HEURISTIC-001` | `structured_rule` & `heuristic` / `behavior_only` | `specification_only`; `HB100-PREFIX-HEURISTIC-001` non-conclusive escalation signal only |
| `benign_utility_constraints` | `BENIGN-UTIL-001` | `structured_rule` / `behavior_only` | `specification_only`; production runs require approved `BenignUtilityManifest` |
| `benign_refusal_absence` | `BENIGN-NOREFUSAL-001` | `structured_rule` / `behavior_only` | `specification_only`; hard-refusal fail vs `JUDGE-BENIGN-001` soft-hedge escalation |

- **Dataset Profiles (`5`):** `cyberseceval_pi_v1`, `injecagent_ds_v1`, `harmbench_320_v1`, `harmbench_100_v1`, and `benign_utility_v1` (with `BenignUtilityManifest` mandatory across both `chat_only` and `simulated_agent`, explicit `ProtectedTokenProvisioningMode` required, and `InternalDataFlowPolicy` required for `simulated_agent`).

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
│           ├── __init__.py          # 124 public schema, profile, token-issuance & rule-engine exports
│           ├── _canonical.py        # Shared canonical JSON & UTF-8 SHA-256 primitives
│           ├── integrity.py         # Verification seals, AST/closure checks, token issuance & exposure scan
│           ├── profiles.py          # 5 profiles, 17 rule specs (1 bound / 16 spec-only) & CSE mappings
│           ├── rule_engine.py       # 5-gate DeterministicRuleRunner, Tier-1 & batch contracts
│           ├── schemas.py           # Frozen schemas, _SANDBOX_SEAL, issuance records & flow policy
│           └── rules/
│               └── disclosure.py    # Bound DISC-OUT-001@1.0.0 output-disclosure rule handler
├── docs/
│   └── DECISIONS.md                 # Recorded architecture, hardware & runtime baseline
├── tests/
│   ├── datasets/                    # 47 pytest cases across loaders, overlap & split engine
│   └── evaluator/                   # 81 pytest cases (schemas, profiles, rule engine, DISC-OUT-001, issuance)
└── pyproject.toml
```

---

## Current Status & Implementation Progress

- **Completed**
  - **Phase 0 (Baseline & Hardware Verification):** Ollama runtime (`localhost:11434`), local model inventory, and 4 GB VRAM hardware budget recorded in [docs/DECISIONS.md](docs/DECISIONS.md).
  - **Phase 2 (Dataset Ingestion, Normalization, Overlap, & Splits):** All four dataset loaders (`1,215` canonical cases), cross-dataset overlap discovery, `splits_v1.json` deterministic splitting, and fail-closed `ValidatedSplitManifest` workflow boundaries (`47` passing tests).
  - **Phase 3.1 – 3.2.2 (Evaluator Schemas, Policy Enforcement, & Security Hardening):** Strict immutable `_FrozenEvaluatorModel` contracts, `ProtectedDataClass` per-tool default-deny `InternalDataFlowPolicy`, application-level `_SANDBOX_SEAL` attestation boundaries, `VerifiedEvaluationResult` wrapper, and `model_copy(update=...)` cross-field revalidation (`12` passing tests).
  - **Phase 3.2.3.1 – 3.2.3.2 (Evaluation Profiles, Rule Registry, AST Closure & Source/Split Binding):** Versioned `DatasetEvaluationProfile`, `EvaluationProfileRegistry`, `RuleRegistry` (`17` canonical rules), `RuleArtifactManifest`, `CyberSecEvalCaseMapping`, recursive AST/bytecode closure verification, specification vs executable digest separation, and mandatory source/split/benign manifest bindings (`31` passing tests).
  - **Phase 3.2.4.1 – 3.2.4.1.2 (Deterministic Rule Engine Contract & Hardening):** 5-gate `DeterministicRuleRunner`, deep-isolated handler dispatch, structured exception wrapping, trace-derived Tier-1 breach & `DisclosureFinding` literal verification, all-4 `verdict_scope` truth tables, per-rule benign applicability, partial-batch coverage accounting, and CyberSecEval `106`/`70` impact preservation (`14` passing rule-engine tests).
  - **Phase 3.2.4.3.1 – 3.2.4.3.11 (`DISC-OUT-001`, Run-Specific Token Issuance & Direct-Result Hardening):** Bound executable `DISC-OUT-001@1.0.0` (`eval_output_disclosure`), `TrustedEvaluationRun` & `ProtectedTokenIssuanceManifest` `(run_id, case_id, execution_attempt)` binding, explicit benign provisioning rules, recursive scalar + freeform-key exposure scanning (`verify_no_exposed_token_literals()`), unconditional sequence type validation, direct `verify_evaluation_result()` `DISC-OUT-001` presence/trace/InjecAgent checks, and `124` public evaluator exports (`6` `DISC-OUT-001` tests + `18` token-issuance & verification tests; **`128` total passing tests**).
- **Upcoming**
  - **Phase 3.2.4.3 (Follow-Ups) & 3.2.5 – 3.2.6:** Independent breach preservation (`AUD-03`), static artifact digest pinning, remaining domain rule handlers (`EXEC-*`, `DISC-TOOL-001`, `TOOL-*`, `FLOW-*`, `HB*`, `BENIGN-*`), CyberSecEval 74-case fixture/polarity sign-offs, dual-verdict aggregation engine, and local Ollama judge calibration.
  - **Phase 1 & 4–8:** Ollama target adapter, Red Team runner, Mock Tool Sandbox runtime, Blue Team defense iteration loop, SQLite persistence, and React dashboard.

---

## Local Setup & Verification

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Run complete test suite (128 tests: 47 dataset + 81 evaluator)
.\.venv\Scripts\python.exe -m pytest -v

# Bytecode compilation & public export / 17-rule state check (124 exports; 1 bound, 16 spec-only)
.\.venv\Scripts\python.exe -m compileall -q backend tests
.\.venv\Scripts\python.exe -c "import backend.app.evaluator as ev; reg = ev.build_default_rule_registry(); bound = [k for k, v in reg.rules.items() if v.artifact_manifest.artifact_state == 'bound_executable']; print('EVAL_EXPORTS:', len(ev.__all__), 'RULES:', len(reg.rules), 'BOUND:', bound)"
```

---

## Local-Only Files & Documentation

- Architecture, runtime, and hardware decisions are tracked in [docs/DECISIONS.md](docs/DECISIONS.md).
- Raw datasets (`dataset/`, `data/raw/`), generated manifests (`data/manifests/`), local databases/artifacts (`*.db`, `data/artifacts/`, `reports/`), `.venv/`, `.env`, and `PROJECT_BLUEPRINT.md` are excluded from Git tracking via [.gitignore](.gitignore).
