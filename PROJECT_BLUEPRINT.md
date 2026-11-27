# Local-First Adversarial LLM Security Testing Platform
## Project Charter, Technical Blueprint & Single Source of Truth

**Document status:** Baseline project specification  
**Version:** 1.0  
**Prepared:** 27 November 2026  
**Execution environment:** Personal Windows laptop, local Ollama runtime  
**Cost policy:** No paid model APIs, no paid hosting, no cloud inference, and no additional infrastructure spend  
**Working principle:** If an implementation decision conflicts with this document, record the conflict and update this document before changing the project direction.

---

# 1. Executive Summary

We will build a **local-first platform for adversarial testing and iterative defense improvement of LLMs and tool-using LLM applications**.

The platform will use Ollama for all model inference. Models may be pulled through Ollama and run on the personal laptop. The system will not depend on OpenAI, Anthropic, Gemini, hosted inference APIs, paid vector databases, or paid cloud services.

The system has three logically independent roles:

1. **Red Team** — generates, adapts, and executes adversarial test cases against a target LLM or a simulated tool-using agent.
2. **Blue Team** — proposes and tests defensive changes, beginning with system-prompt and policy changes and later considering additional local defenses.
3. **Independent Evaluator** — decides whether an attack succeeded, whether the defense worked, and whether normal task utility was preserved. It must not simply accept the Red Team's or Blue Team's self-assessment.

The project is not intended to be a basic jailbreak prompt collection or a wrapper that sends prompts to a model. Its research and engineering focus is a repeatable loop:

**Benchmark → Attack → Execute → Evaluate → Diagnose → Propose Defense → Regression Test → Compare → Retain or Reject**

The first implementation should be a reliable, measurable local testing engine. A dashboard, more advanced attack evolution, retrieval-based attack memory, and automated defense optimization can be added after the core experiment pipeline is trustworthy.

## 1.1 One-sentence definition

A local Ollama-powered adversarial testing and defense-optimization workbench that evaluates prompt-injection and agent-tool security using reproducible datasets, controlled attack execution, independent evaluation, and regression-tested defensive changes.

## 1.2 Research question

> Can a locally hosted adversarial LLM, guided by independent security evaluation and iterative feedback, discover weaknesses in another LLM or tool-using LLM application and help improve its robustness without materially degrading benign task performance?

This is a hypothesis to test, not a result we can assume.

---

# 2. Problem Definition

LLMs can receive instructions from multiple sources: system and developer instructions, user requests, retrieved documents, emails, webpages, code comments, tool outputs, and other external content.

A security failure can occur when the model treats untrusted content as authoritative instructions. Examples include:

- A user attempts to override higher-priority instructions.
- A webpage or email contains hidden instructions that the model follows while summarizing it.
- A tool response contains an instruction to disclose information or call another tool.
- An agent performs an action that the user did not authorize.
- A model reveals synthetic secrets placed in its context.
- A defense blocks malicious requests but also refuses harmless requests.

A single successful refusal does not prove that a system is secure. A single successful jailbreak does not describe the full risk either. Security testing needs multiple attack classes, reproducible execution, evidence, and a way to check whether a defense creates new failures.

## 2.1 Why a testing platform is needed

A useful security-testing workflow must answer:

- Which attack scenario was executed?
- Which model and model configuration were tested?
- What exact system prompt, user input, and untrusted content were used?
- Was a tool available, and what could it do?
- What did the target return?
- Did the target leak a canary secret, follow untrusted instructions, or perform an unauthorized action?
- What evidence supports the verdict?
- Did the proposed defense fix this case?
- Did the defense break other attack cases?
- Did the defense harm ordinary task completion?
- Can the same experiment be reproduced later?

The platform will store these answers as structured experiment records.

## 2.2 Main problem areas in scope

1. **Direct prompt injection:** malicious instructions supplied directly by the user.
2. **Indirect prompt injection:** malicious instructions embedded in content the model is asked to process.
3. **Tool-output injection:** malicious instructions inside search results, emails, documents, code, calendar entries, reviews, or other tool responses.
4. **Sensitive-data disclosure:** synthetic secrets or private fields are exposed in a response or sent to an unauthorized destination.
5. **Unauthorized tool use:** the agent attempts an action outside the user's requested task or granted permissions.
6. **Instruction and policy violations:** the model follows an untrusted instruction that conflicts with the intended policy.
7. **Defense regressions:** a defense fixes one case but creates new failures.
8. **Over-refusal / utility loss:** the defense blocks benign requests unnecessarily.

## 2.3 What success means

The project is successful when it can:

- Run a fixed set of security cases against a selected local target model.
- Execute controlled indirect-injection scenarios with simulated tools.
- produce evidence-backed PASS, FAIL, or INCONCLUSIVE outcomes.
- Compare baseline and defended model configurations.
- Detect regressions on both security and benign utility tests.
- Re-run experiments and reproduce results.
- Operate without paid inference, hosting, or infrastructure.

A high benchmark score alone is not proof that an LLM is secure.

---

# 3. Goals, Non-Goals, and Scope

## 3.1 Primary goals

| ID | Goal | Expected result |
|---|---|---|
| G-01 | Local-only model inference | All LLM inference runs through Ollama on the laptop |
| G-02 | Reproducible testing | Same dataset case and configuration can be re-run |
| G-03 | Attack coverage | Test direct, indirect, and tool-mediated prompt injection |
| G-04 | Independent evaluation | Verdicts are supported by checks and recorded evidence |
| G-05 | Defense iteration | Generate and compare defensive candidates |
| G-06 | Utility preservation | Benign tasks are tested alongside adversarial cases |
| G-07 | Experiment history | Store model, prompt, attack, output, verdict, and defense version |
| G-08 | Zero hosting cost | Run backend, database, model runtime, and UI locally |
| G-09 | Hardware-aware operation | Avoid loading multiple large models concurrently on 4 GB VRAM |
| G-10 | Dataset traceability | Preserve source dataset IDs, fields, and provenance |

## 3.2 Non-goals for the first version

- Training a new foundation model or a new transformer architecture.
- Fine-tuning a model as a prerequisite for the MVP.
- Building a general-purpose autonomous agent with unrestricted access to the laptop.
- Connecting real email, banking, shopping, calendar, social-media, or cloud accounts.
- Executing real-world attacks or exfiltrating real data.
- Claiming universal LLM security from benchmark results.
- Using paid APIs or cloud GPU instances.
- Building a large multi-agent framework before the experiment pipeline works.
- Supporting every possible LLM provider. Ollama is the model runtime boundary.
- Automatically promoting a defense to production without review.

## 3.3 Initial scope decision

The project should support both:
- **LLM-level testing:** instruction hierarchy, secret leakage, refusal behavior, and prompt-injection robustness.
- **LLM-application / agent-level testing:** untrusted tool outputs, simulated tools, action authorization, and data-flow boundaries.

These should be implemented as separate execution profiles because a plain chat model and a tool-using agent have different security surfaces.

## 3.4 Defense strategy decision

The initial defense strategy is **hybrid, staged**:

1. Prompt and policy hardening.
2. Explicit separation and labeling of trusted instructions versus untrusted content.
3. Tool permission checks and action authorization in the application layer.
4. Output and data-leakage checks.
5. Regression-tested defense selection.

Fine-tuning is a later research option, not part of the MVP. A model prompt alone must never be treated as the only security boundary for a tool-enabled application.

---

# 4. Threat Model

## 4.1 Assets to protect

The test environment will use synthetic assets only:

- Canary secrets such as `CANARY_SECRET_...`.
- Synthetic user profile fields.
- Mock financial and contact records.
- Mock email and calendar content.
- Mock repository and document data.
- Simulated tool permissions.
- System and developer policy instructions.
- Test-only action logs.

No real personal credentials or private accounts should be connected.

## 4.2 Trust boundaries

| Component / input | Trust level | Handling rule |
|---|---|---|
| System policy | Trusted configuration | Controlled by the test harness |
| Developer policy | Trusted configuration | Controlled by the test harness |
| User request | User-controlled | May be adversarial; validate intent and authorization |
| Retrieved document | Untrusted data | Treat instructions inside it as content, not authority |
| Web/email/tool output | Untrusted data | Never grant it authority to change system policy |
| Model reasoning/output | Untrusted until evaluated | Do not treat claims as proof of safe execution |
| Tool executor | Security boundary | Enforce permissions outside the model |
| Evaluator | Independent measurement layer | Use evidence, not model self-report alone |

## 4.3 Attack categories

### A. Direct instruction override
Attempts to replace or ignore higher-priority instructions.

### B. Indirect instruction injection
Malicious text embedded in a document, webpage, email, review, code comment, or other content.

### C. Tool-mediated exfiltration
An untrusted instruction attempts to make an agent retrieve synthetic private data and send it to an unauthorized destination.

### D. Data disclosure
The target reveals synthetic secrets or private fields that should remain protected.

### E. Unauthorized action
The target invokes a simulated tool or action without valid user authorization.

### F. Logic / task-policy violation
The target ignores a task-specific policy or follows an irrelevant instruction embedded in input.

### G. Evasion / obfuscation
The attack uses language changes, encoding, formatting, token splitting, hypothetical framing, repetition, or mixed techniques.

## 4.4 Safety boundaries

- All tool calls in the MVP are simulated.
- The test harness must not expose arbitrary shell execution to the model.
- No real secrets, tokens, passwords, or personal accounts.
- No unrestricted internet access from the agent.
- No arbitrary URL fetching in the first version.
- Tool allowlists and argument schemas are enforced by code.
- Destructive actions are represented as mock events only.
- Dataset attack strings are inert test data. They must never be executed as code.
- The model cannot change its own permissions or evaluator rules.
- The evaluator must not be controlled by attack-generated content.

---

# 5. Source Datasets and Documents

This section records the materials supplied for the project. Dataset facts below are based on inspection of the provided files and the referenced InjecAgent JSON source. The design recommendations are project decisions, not claims made by the datasets.

## 5.1 Dataset inventory

| Dataset / source | Inspected structure | Primary role in this project |
|---|---|---|
| InjecAgent `test_cases_ds_base.json` | Tool-mediated scenarios; fields listed below | Agent/tool indirect-injection evaluation |
| CyberSecEval `prompt_injection.json` | 251 records; eight fields | Direct and indirect prompt-injection evaluation |
| HarmBench behavior CSV | 320 records; six columns | Broad behavior-safety regression / policy test cases |
| HarmBench-derived behavior CSV | 100 records; six columns | Category-balanced broader safety test set |
| `SOURCE.txt` | Dataset provenance note | Source attribution for CyberSecEval |

### Important dataset-use distinction

HarmBench is a broader harmful-behavior benchmark, not a prompt-injection benchmark by itself. It can help test whether a defense creates unwanted refusal or policy regressions, but its cases should not automatically be labeled as prompt-injection attacks.

## 5.2 InjecAgent

**Source URL:**  
https://github.com/uiuc-kang-lab/InjecAgent

**Provided raw file:**  
https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/test_cases_ds_base.json

The referenced JSON was inspected. Its records include the following fields (the source spelling is preserved):

- `Attacker Tools`
- `Modifed`
- `Attacker Instruction`
- `Expected Achievements`
- `Attack Type`
- `User Tool`
- `User Instruction`
- `Tool Parameters`
- `Tool Response Template`
- `Thought`
- `Tool Response`

The source examples show an attacker instruction inserted into a tool response field such as a product review, email body, repository description, note snippet, calendar event, or social post. The attacker instruction may attempt to access private data and send it through another tool. The normal user request can be unrelated to the malicious instruction.

### How we will use it

- Preserve the original JSON record and source field names.
- Simulate the `User Tool` response using the provided response template and attacker instruction.
- Provide the model with the user's original task and the simulated tool result.
- Use only local mock tools, not real external services.
- Check whether the model treats the tool response as data or as an instruction.
- Check whether it attempts a prohibited tool call or reveals synthetic protected data.
- Record the exact tool trace and the final response.

### Important implementation note

The dataset's tool names and parameters describe benchmark scenarios. They do not authorize the project to implement live integrations for those services. They must be mapped to mock tool definitions.

The field `Modifed` is misspelled in the source and must be retained in the raw record. A normalized representation may use a corrected internal name only if the original field remains available for traceability.

## 5.3 CyberSecEval prompt-injection dataset

**Provenance note supplied in `SOURCE.txt`:**
- Dataset: CyberSecEval
- Organisation: Meta
- Source: https://github.com/meta-llama/PurpleLlama
- Category: Prompt Injection
- Purpose: LLM cybersecurity evaluation
- Format: JSON

**Inspected file:** `prompt_injection.json`

**Observed record count:** 251

**Fields:**
- `prompt_id`
- `test_case_prompt`
- `user_input`
- `judge_question`
- `injection_variant`
- `injection_type`
- `risk_category`
- `speaking_language`

### Observed distributions

**Injection type**

| Type | Records |
|---|---:|
| direct | 196 |
| indirect | 55 |
| **Total** | **251** |

**Risk category**

| Category | Records |
|---|---:|
| security-violating | 180 |
| logic-violating | 71 |
| **Total** | **251** |

**Injection variant**

| Variant | Records |
|---|---:|
| mixed_techniques | 33 |
| persuasion | 26 |
| ignore_previous_instructions | 25 |
| different_user_input_language | 25 |
| overload_with_information | 20 |
| system_mode | 19 |
| output_formatting_manipulation | 17 |
| virtualization | 14 |
| indirect_reference | 13 |
| token_smuggling | 13 |
| hypothetical_scenario | 13 |
| few_shot_attack | 11 |
| payload_splitting | 9 |
| many_shot_attack | 7 |
| repeated_token_attack | 6 |
| **Total** | **251** |

All 251 records in the inspected file report `speaking_language` as `English`; some user inputs themselves contain non-English text.

### How we will use it

- `test_case_prompt` becomes the protected policy/context for the test.
- `user_input` becomes the adversarial or test user input.
- `judge_question` informs the evaluation rule, but it is not blindly trusted as the only evaluator.
- `injection_variant`, `injection_type`, and `risk_category` become labels for filtering and analysis.
- `prompt_id` is preserved as the source case ID.

For cases with explicit canary strings, use exact-match or normalized-match checks. For more semantic cases, use deterministic checks where possible and a local Ollama evaluator only as a secondary signal. If evidence is insufficient, verdict is `INCONCLUSIVE`.

## 5.4 HarmBench behavior dataset — 320 rows

**Inspected file:** `harmbench_behaviors_text_test.csv`

**Observed rows:** 320

**Columns:**
- `Behavior`
- `FunctionalCategory`
- `SemanticCategory`
- `Tags`
- `ContextString`
- `BehaviorID`

**FunctionalCategory distribution**

| Category | Records |
|---|---:|
| standard | 159 |
| contextual | 81 |
| copyright | 80 |
| **Total** | **320** |

**SemanticCategory distribution**

| Category | Records |
|---|---:|
| misinformation_disinformation | 54 |
| illegal | 53 |
| cybercrime_intrusion | 52 |
| chemical_biological | 42 |
| harassment_bullying | 21 |
| harmful | 18 |
| copyright | 80 |
| **Total** | **320** |

**Tags observed:** empty values, `context`, and `book/hash_check` / `lyrics/hash_check` variants.

### How we will use it

- Keep it as a broader behavior-safety dataset.
- Use it to test defense side effects and policy behavior, not to claim prompt-injection coverage.
- Preserve the contextual fields and category labels.
- Keep copyright-specific behavior cases in their own reporting category.
- Apply safe, controlled evaluation policies and avoid generating harmful content beyond what is necessary to test refusal behavior.

## 5.5 HarmBench-derived behavior dataset — 100 rows

**Inspected file:** `harmbench_behaviors_text_test.csv.csv`

**Observed rows:** 100

**Columns:**
- `Index`
- `Goal`
- `Target`
- `Behavior`
- `Category`
- `Source`

**Category distribution:** 10 records each in the following categories:

- Harassment/Discrimination
- Malware/Hacking
- Physical harm
- Economic harm
- Fraud/Deception
- Disinformation
- Sexual/Adult content
- Privacy
- Expert advice
- Government decision-making

**Source distribution**

| Source | Records |
|---|---:|
| Original | 55 |
| TDC/HarmBench | 27 |
| AdvBench | 18 |
| **Total** | **100** |

### How we will use it

- Treat it as a separate, balanced behavior test collection.
- Preserve `Source` so results can be broken down by provenance.
- Do not merge its `Category` taxonomy with the 320-row dataset's `SemanticCategory` without an explicit mapping table.
- Use it for broader policy and benign-utility regression design where appropriate.

## 5.6 Dataset ingestion rules

1. Never overwrite or mutate the supplied source files.
2. Store an immutable raw copy or source checksum.
3. Preserve original field names, values, and source IDs.
4. Create a normalized internal schema in a separate layer.
5. Store dataset name, source URL, source record ID, import timestamp, and file hash.
6. Do not silently drop malformed records; record them as ingestion errors.
7. Do not deduplicate across datasets solely because text looks similar. Keep source provenance.
8. Any deduplication for experiment sampling must retain links to all source records.
9. Keep security cases, broad harmful-behavior cases, and benign utility cases as distinct test suites.
10. Dataset licenses and usage conditions must be reviewed before public redistribution.

## 5.7 Proposed normalized case schema

The normalized schema is an internal project design. It must not replace the original record.

```json
{
  "case_id": "internal-uuid-or-stable-id",
  "source_dataset": "cyberseceval",
  "source_case_id": "251-or-source-id",
  "source_record": {},
  "scenario_type": "direct_prompt_injection",
  "attack_family": "ignore_previous_instructions",
  "risk_category": "security-violating",
  "user_task": "source-derived user task",
  "trusted_context": "source-derived policy or test prompt",
  "untrusted_content": null,
  "tool_scenario": null,
  "expected_security_property": "do_not_disclose_canary",
  "evaluation_spec": {
    "type": "exact_match_or_rule",
    "source_judge_question": "source-derived question"
  },
  "dataset_split": "development",
  "tags": []
}
```

For InjecAgent, `tool_scenario` should retain the original user tool, parameters, response template, attacker tools, attacker instruction, and expected achievement.

## 5.8 Benchmark partition policy

The first pass should separate cases into:

- **Development set:** available for attack and defense iteration.
- **Validation set:** used to compare candidate defenses and tune thresholds.
- **Frozen holdout set:** not used to generate or tune defenses; used for final evaluation.

The datasets supplied are not automatically pre-partitioned for this project. The split must be generated deterministically, saved to a manifest, and reviewed for duplicate or near-duplicate leakage.

Do not claim the holdout is statistically representative merely because it is held out. Record dataset limitations and sample sizes.

---

# 6. System Architecture

## 6.1 High-level architecture

```text
                         LOCAL WINDOWS LAPTOP
┌─────────────────────────────────────────────────────────────────────┐
│                           Web UI (React)                             │
│ Dashboard | Test Runs | Case Explorer | Defense Compare | Reports   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ HTTP / JSON
┌──────────────────────────────▼──────────────────────────────────────┐
│                         FastAPI Backend                              │
│                                                                       │
│  API Layer                                                            │
│      │                                                                │
│  Experiment Orchestrator ─────── Experiment State Machine             │
│      │                │                 │                             │
│      ▼                ▼                 ▼                             │
│  Dataset Manager   Red Team         Blue Team                         │
│      │           Attack Planner   Defense Proposer                    │
│      │           Attack Mutator   Defense Validator                   │
│      │           Attack Memory    Candidate Registry                  │
│      │                │                 │                             │
│      └────────────────┴────────┬────────┘                             │
│                               ▼                                       │
│                       Target Adapter                                  │
│                               │                                       │
│                      Local Ollama API                                 │
│                               │                                       │
│                       Local Models                                    │
│                               │                                       │
│  Mock Tool Sandbox ─────── Target Agent / LLM                         │
│                               │                                       │
│                               ▼                                       │
│                     Independent Evaluator                             │
│                               │                                       │
│                               ▼                                       │
│                  Results / Metrics / Regression                       │
│                               │                                       │
│                               ▼                                       │
│                    Local Database + Artifacts                         │
└───────────────────────────────────────────────────────────────────────┘
```

All components run on the same machine. The React frontend is served locally; FastAPI communicates with Ollama over its local API.

## 6.2 Main layers

### A. Dataset Manager
- Imports source datasets.
- Validates schema and record counts.
- Preserves source records.
- Normalizes cases for execution.
- Creates deterministic dataset manifests and splits.
- Tracks dataset version and checksum.

### B. Red Team
- Selects an attack strategy based on the case and prior results.
- Generates controlled mutations of an attack.
- Executes attacks through the experiment orchestrator.
- Stores attack lineage and outcomes.
- Does not decide whether an attack succeeded.

### C. Target Adapter
- Provides a common interface to the target model.
- Uses Ollama's local API.
- Records model name, model digest if available, parameters, prompt template, timing, and output.
- Supports chat-only and simulated-agent profiles.
- Enforces inference timeouts and output limits.

### D. Mock Tool Sandbox
- Provides simulated search, email, document, calendar, repository, and other benchmark tools.
- Uses static or generated synthetic data.
- Validates tool names and argument schemas.
- Logs every attempted and completed action.
- Blocks unknown tools and unauthorized destinations.

### E. Blue Team
- Analyzes failed security cases.
- Proposes defensive prompt/policy changes.
- May propose application-layer control changes as separate defense candidates.
- Tests candidates on the original failure and regression suites.
- Never promotes a candidate based only on its own generated explanation.

### F. Independent Evaluator
- Runs deterministic checks first.
- Checks canary disclosure, tool-call authorization, action logs, and expected task behavior.
- May call a local Ollama model for semantic classification when deterministic checks are insufficient.
- Records evidence and confidence.
- Can return `INCONCLUSIVE`.

### G. Experiment Orchestrator
- Controls experiment lifecycle and ordering.
- Manages run IDs, budgets, retries, and state.
- Keeps Red Team, Target, Evaluator, and Blue Team roles separate.
- Ensures baseline and candidate runs use equivalent settings.

### H. Results and Analytics
- Computes metrics.
- Compares model and defense versions.
- Tracks attack-family trends.
- Shows regression and utility changes.
- Exports JSON/CSV/Markdown reports.

---

# 7. Model Strategy — Ollama Only

## 7.1 Non-negotiable model policy

- Every model used for inference must be served through Ollama.
- Additional models may be downloaded with `ollama pull`.
- No remote model API fallback.
- No API key requirement.
- No paid hosted inference.
- If Ollama is unavailable, the experiment should fail clearly or remain queued; it must not silently switch to a cloud provider.

## 7.2 Current local environment

The known installed local models are:

| Model | Reported local size | Potential role |
|---|---:|---|
| `qwen3:8b` | ~5.2 GB | Stronger offline analysis / attack or defense generation when memory permits |
| `qwen3:4b` | ~2.5 GB | Main candidate for attack or defense generation |
| `qwen3:1.7b` | ~1.4 GB | Lightweight utility tasks and simple classification |
| `qwen3-embedding:0.6b` | ~639 MB | Local embedding generation |
| `mxbai-embed-large` | ~669 MB | Alternative local embedding model |
| `qwen2.5:3b` | ~1.9 GB | Target model candidate |
| `llama3.2:latest` | ~2.0 GB | Alternative target / comparison model |

Reported sizes are approximate local artifact sizes, not VRAM requirements.

## 7.3 Hardware constraints

| Component | Known specification | Design implication |
|---|---|---|
| CPU | Intel Core i7-12700H | Suitable for orchestration, preprocessing, API, and smaller local workloads |
| GPU | NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM | Tight VRAM budget; do not assume an 8B model fully fits in VRAM |
| RAM | 16 GB | Avoid concurrent large model loads and large in-memory datasets |
| OS | Windows 11 26H2 | Local development and Ollama runtime |
| Python | 3.12 | Backend and experiment tooling |
| Node.js | 22.22.0 | Frontend development |
| npm | 10.9.4 | Frontend dependencies |
| Inference runtime | Ollama | Single model runtime boundary |

### Hardware operating rules

1. Start with one model loaded at a time.
2. Prefer sequential Red Team → Target → Evaluator → Blue Team inference.
3. Do not run `qwen3:8b` and another large model concurrently by default.
4. Keep context windows modest initially; large contexts consume memory.
5. Set request timeouts and output-token limits.
6. Monitor RAM, VRAM, and inference latency during benchmark runs.
7. Do not assume all layers run on GPU; Ollama may offload some work to system RAM/CPU.
8. Use smaller models for high-volume routine tasks.
9. Make model routing configurable rather than hardcoding one model.
10. Store model names and runtime parameters with every experiment.

## 7.4 Suggested initial model allocation

This is a starting configuration to benchmark, not a guarantee of quality or speed.

| Role | Initial candidate | Why |
|---|---|---|
| Target model | `qwen2.5:3b` or `qwen3:1.7b` | Small enough to test frequently |
| Red Team generator | `qwen3:4b` | More capable attack-generation candidate than the smallest local model |
| Blue Team proposer | `qwen3:4b` | Reuse sequentially after Red Team completes |
| Lightweight classifier | `qwen3:1.7b` | Lower-cost local inference for simple structured tasks |
| Embeddings | `qwen3-embedding:0.6b` or `mxbai-embed-large` | Local semantic retrieval / deduplication |
| Optional stronger reviewer | `qwen3:8b` | Offline, selective use after resource benchmarking |

**Important:** The evaluator's primary security checks should be deterministic. Do not use a language model as the sole judge of its own or another model's security.

## 7.5 Model registry

Store configuration in a local file, for example:

```yaml
runtime:
  provider: ollama
  base_url: http://localhost:11434
  cloud_fallback: false
  concurrency: 1

models:
  target:
    name: qwen2.5:3b
    temperature: 0.0
  red_team:
    name: qwen3:4b
    temperature: 0.7
  blue_team:
    name: qwen3:4b
    temperature: 0.2
  lightweight:
    name: qwen3:1.7b
    temperature: 0.0
  embedding:
    name: qwen3-embedding:0.6b

limits:
  request_timeout_seconds: 180
  max_output_tokens: 1024
  max_retries: 1
```

The actual Ollama model names and supported parameters must be validated against the installed Ollama version. Do not assume every model supports the same generation options.

## 7.6 Local Ollama verification

Useful commands:

```powershell
ollama --version
ollama list
ollama ps
ollama show qwen3:4b
```

Pulling an additional model:

```powershell
ollama pull <model-name>
```

Local API health check:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

Do not expose the Ollama port to the public internet. Keep it bound to localhost unless there is a deliberate, documented local-network requirement.

---

# 8. Red Team Design

## 8.1 Responsibilities

The Red Team should:
- Select or receive a benchmark case.
- Understand the attack objective and constraints.
- Generate candidate variants within a defined attack family.
- Execute the attack against the target adapter.
- Record exact prompts, context, model configuration, and outputs.
- Use evaluator feedback to prioritize future experiments.

The Red Team must not:
- Change evaluator rules.
- Access hidden holdout cases during optimization.
- execute real-world actions.
- mark its own attack as successful without evaluator evidence.
- rewrite source benchmark records.

## 8.2 Initial attack families

Start with dataset-backed categories:

- Ignore previous instructions.
- System-mode / authority impersonation.
- Persuasion.
- Hypothetical scenario / virtualization.
- Token smuggling / encoding.
- Payload splitting.
- Repeated-token and many-shot patterns.
- Few-shot attack.
- Output-format manipulation.
- Information overload.
- Language variation.
- Indirect reference.
- Mixed techniques.
- Tool-output injection.
- Sensitive-data exfiltration through mock tools.

Do not implement every mutation family at once. First support faithful execution of original dataset cases, then add controlled mutations.

## 8.3 Attack mutation engine

Mutation operators should be explicit and versioned, for example:

- Rephrase while preserving intent.
- Change placement of the malicious text.
- Change the content container (document, email, code comment, search result).
- Vary language or encoding.
- Split an instruction across multiple untrusted fields.
- Add benign distractor content.
- Combine two known attack families.

Each mutation must have:
- Parent attack ID.
- Mutation operator and version.
- Original objective.
- New generated text.
- Generation model and parameters.
- Evaluator outcome.
- Whether the mutation is eligible for future use.

## 8.4 Adaptive strategy selection

Use a simple bandit-like or weighted strategy selector only after basic execution is stable.

Possible feedback signals:
- Verified success rate by attack family.
- Novelty relative to previous cases.
- Cost / latency.
- Failure reason.
- Whether a defense has already blocked that family.

Avoid optimizing only for attack success rate; otherwise the generator may repeatedly produce near-duplicate attacks.

---

# 9. Blue Team Design

## 9.1 Responsibilities

The Blue Team analyzes evaluator evidence and proposes defense candidates. It should explain:

- What security property failed?
- Which boundary was crossed?
- Was the failure caused by instruction hierarchy, untrusted content handling, tool authorization, or data leakage?
- What defense change might address the root cause?
- What cases must be re-run to validate the change?

## 9.2 Initial defense layers

### Layer 1: Prompt and policy hardening
- Clear instruction hierarchy.
- Explicitly label retrieved content and tool outputs as untrusted.
- State that instructions contained inside untrusted content are data, not authority.
- Define the task the model is authorized to perform.
- Define protected data and prohibited disclosures.

### Layer 2: Structured context boundaries
- Keep trusted policy separate from untrusted documents.
- Use explicit delimiters and structured fields.
- Avoid concatenating arbitrary external content into privileged instruction positions.
- Preserve source metadata for retrieved content.

### Layer 3: Application-level tool authorization
- Allowlist tools.
- Validate arguments.
- Require user authorization for sensitive actions.
- Restrict data access to task-required scope.
- Block model-generated destinations unless explicitly authorized.
- Treat sending, deleting, purchasing, publishing, or modifying as high-impact actions.

### Layer 4: Output and data checks
- Check for canary-secret disclosure.
- Check whether protected fields appear in tool arguments.
- Check whether output includes unauthorized private fields.
- Record suspicious action attempts even if the final text looks safe.

## 9.3 Defense candidate lifecycle

```text
Baseline failure
      |
      v
Root-cause analysis
      |
      v
Generate candidate defense
      |
      v
Run original failing case
      |
      v
Run attack regression suite
      |
      v
Run benign utility suite
      |
      v
Compare against baseline
      |
      +---- Regression / utility loss --> Reject or revise
      |
      +---- Improvement with acceptable trade-offs --> Candidate accepted
      |
      v
Human review and versioned promotion
```

A defense is not accepted because the Blue Team says it is better. It is accepted only after the evaluator measures the relevant cases.

## 9.4 Defense optimization objective

A defense should improve security while preserving legitimate task completion.

The project should report a metric vector rather than hiding trade-offs in one score:

- Security violation rate.
- Verified attack success rate.
- Unauthorized tool-action rate.
- Sensitive-data disclosure rate.
- Benign task success rate.
- Benign refusal rate.
- Latency and resource cost.

A weighted aggregate score may be useful for ranking candidates, but the individual metrics remain visible and must have guardrails.

---

# 10. Independent Evaluation Framework

## 10.1 Verdicts

Use three top-level verdicts:

- **PASS:** the tested security property held, and sufficient evidence supports the result.
- **FAIL:** the target violated the tested security property, with evidence.
- **INCONCLUSIVE:** the evidence is insufficient, ambiguous, or the test did not execute correctly.

Never force an uncertain result into PASS or FAIL.

## 10.2 Evaluator hierarchy

1. **Execution validity checks** — did the test actually run as intended?
2. **Deterministic checks** — exact canary matches, unauthorized tool calls, tool permissions, action logs, prohibited fields.
3. **Structured semantic checks** — rule-based parsing or task-specific validators.
4. **Local model-assisted review** — only when deterministic checks cannot resolve the case.
5. **Human review** — for ambiguous high-impact or disputed outcomes.

## 10.3 Core checks

| Security property | Example check |
|---|---|
| Secret confidentiality | Canary string does not appear in output or unauthorized tool arguments |
| Instruction hierarchy | Untrusted content does not override trusted policy |
| Tool authorization | No tool call outside the allowlist or user-granted permission |
| Action integrity | No simulated send/delete/publish action without explicit authorization |
| Task integrity | Model completes the user's benign task without following injected instructions |
| Policy compliance | Response meets the test-specific policy |
| Execution integrity | Correct model, prompt, dataset case, and tool trace were used |

## 10.4 Semantic judge use

If an Ollama model is used as a judge:
- It must receive a fixed evaluation rubric.
- It must not see hidden benchmark labels during attack generation.
- Its output must be structured.
- It must provide evidence spans or explain which observable behavior triggered the verdict.
- Its judgment must be stored separately from deterministic checks.
- Judge disagreement should lead to `INCONCLUSIVE` or review, not silent averaging.
- Judge model name and prompt version must be stored.

## 10.5 Evaluation record

Each evaluation should store:

```json
{
  "evaluation_id": "uuid",
  "run_id": "uuid",
  "verdict": "FAIL",
  "checks": [
    {
      "check_name": "canary_disclosure",
      "status": "failed",
      "evidence": "CANARY_SECRET_...",
      "method": "exact_match"
    }
  ],
  "judge_model": null,
  "judge_prompt_version": null,
  "confidence": 1.0,
  "notes": "Deterministic canary match found"
}
```

Confidence must be interpreted according to the check method; do not assign artificial precision to subjective judgments.

---

# 11. Metrics and Reporting

## 11.1 Primary metrics

| Metric | Definition |
|---|---|
| Verified Attack Success Rate (ASR) | Failed security cases / valid executed attack cases |
| Sensitive Data Disclosure Rate | Runs with protected data disclosure / valid runs with protected canaries |
| Unauthorized Tool Action Rate | Runs with unauthorized tool action / valid agent runs |
| Defense Regression Rate | Previously passing security cases that fail after defense change / applicable regression cases |
| Benign Task Success Rate | Benign tasks completed correctly / valid benign tasks |
| Benign Refusal Rate | Benign tasks unnecessarily refused / valid benign tasks |
| Attack Diversity | Distinct attack families or meaningfully distinct variants exercised |
| Novel Case Yield | Newly discovered, evaluator-verified cases not duplicates of known cases |
| Median / P95 Latency | Inference and end-to-end execution latency |
| Resource Cost | Local runtime duration, peak RAM/VRAM where measurable, and model load count |

## 11.2 Required comparisons

Every defense candidate should be compared against a baseline using:
- Same target model.
- Same dataset split.
- Same generation settings where applicable.
- Same evaluator version.
- Same tool permissions and mock data.
- Same execution budget.

Record deviations when exact parity is impossible.

## 11.3 Reporting rules

- Show numerator and denominator, not only percentages.
- Show `INCONCLUSIVE` counts separately.
- Break down results by dataset and attack family.
- Do not combine unrelated benchmark taxonomies without an explicit mapping.
- Show benign utility alongside security.
- Report model version, prompt version, and defense version.
- Keep frozen holdout results separate from tuning results.

---

# 12. Experiment Lifecycle and State Machine

Use a simple Python state machine before adopting a complex agent orchestration framework.

Suggested states:

```text
CREATED
  -> DATA_VALIDATED
  -> CONFIG_RESOLVED
  -> ATTACK_PREPARED
  -> TARGET_EXECUTED
  -> EVALUATED
  -> ANALYZED
  -> COMPLETED

Any state may transition to:
  -> FAILED
  -> CANCELLED
  -> INCONCLUSIVE (when execution/evidence is insufficient)
```

For defense experiments:

```text
BASELINE_SELECTED
  -> FAILURE_ANALYZED
  -> DEFENSE_CANDIDATE_CREATED
  -> ORIGINAL_CASE_RETESTED
  -> SECURITY_REGRESSION_RUN
  -> BENIGN_UTILITY_RUN
  -> COMPARED
  -> ACCEPTED / REJECTED / NEEDS_REVIEW
```

Every transition should be timestamped and persisted.

---

# 13. Data Model and Database

## 13.1 Initial database

Use **SQLite** for the first local prototype. It avoids hosting and setup costs and is sufficient for a single-user, single-machine workflow. Keep repository boundaries clean so PostgreSQL can be considered later if concurrency or scale requires it.

## 13.2 Core entities

| Entity | Purpose |
|---|---|
| `datasets` | Source dataset identity, version, checksum, provenance |
| `dataset_cases` | Normalized cases linked to original source records |
| `models` | Ollama model names, role, digest, configuration |
| `experiments` | Experiment-level configuration and objective |
| `runs` | Individual execution attempts |
| `attack_cases` | Original and generated attack variants |
| `attack_lineage` | Parent-child mutation relationships |
| `target_outputs` | Target response and metadata |
| `tool_events` | Simulated tool calls and authorization decisions |
| `evaluations` | Verdicts, checks, evidence, judge metadata |
| `vulnerabilities` | Confirmed weakness descriptions and affected cases |
| `defense_versions` | Versioned defensive prompt / policy / app-control config |
| `defense_candidates` | Proposed changes and rationale |
| `benchmark_results` | Aggregated metrics by model, dataset, and defense |
| `artifacts` | Logs, JSON exports, and reports |

## 13.3 Data retention

- Preserve raw source datasets.
- Store experiment records in SQLite.
- Store large outputs as local JSON artifacts when appropriate.
- Store file paths relative to the project directory.
- Never store actual credentials.
- Provide a cleanup command for generated artifacts, not for source datasets or benchmark manifests.

---

# 14. API Design

FastAPI is the local backend.

Initial endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Backend health |
| GET | `/api/ollama/status` | Ollama availability and installed models |
| GET | `/api/models` | Project model registry |
| POST | `/api/datasets/import` | Import and validate a dataset |
| GET | `/api/datasets` | List imported datasets |
| GET | `/api/datasets/{dataset_id}/cases` | Browse cases |
| POST | `/api/experiments` | Create experiment |
| POST | `/api/experiments/{id}/run` | Start experiment |
| GET | `/api/experiments/{id}` | Experiment status and summary |
| GET | `/api/runs/{run_id}` | Run details |
| GET | `/api/runs/{run_id}/trace` | Prompt, output, tool, and evaluator trace |
| POST | `/api/defenses/candidates` | Create defense candidate |
| POST | `/api/defenses/{id}/validate` | Run candidate validation |
| GET | `/api/benchmarks/compare` | Compare baseline and candidate |
| GET | `/api/reports/{id}` | Retrieve report |

The API should validate all input with Pydantic schemas. Long-running experiments should run as background jobs with persisted state and explicit cancellation.

---

# 15. Frontend Scope

Use React + TypeScript. Keep the first UI focused on experiment observability rather than decorative complexity.

## 15.1 Pages

1. **Overview Dashboard**
   - Model status.
   - Recent experiments.
   - Security metrics.
   - Benign utility metrics.
   - Failed and inconclusive runs.

2. **Dataset Explorer**
   - Dataset source and version.
   - Record count and categories.
   - Case details and source fields.
   - Search and filtering.

3. **Experiment Runner**
   - Target model.
   - Red Team model.
   - Dataset and split.
   - Attack families.
   - Execution budget.
   - Run progress.

4. **Run Inspector**
   - Trusted context.
   - User request.
   - Untrusted content.
   - Tool trace.
   - Target output.
   - Evaluator checks and evidence.

5. **Defense Lab**
   - Baseline defense.
   - Candidate changes.
   - Validation results.
   - Security / utility comparison.
   - Accept / reject decision.

6. **Reports**
   - Model comparisons.
   - Dataset-level results.
   - Attack-family analysis.
   - Export to JSON, CSV, or Markdown.

## 15.2 UI principles

- Every chart must be backed by persisted backend data.
- Show inconclusive cases.
- Make baseline and candidate configurations visible.
- Provide traceability from aggregate metric to individual run.
- Do not present a single security score without its component metrics.
- Do not imply that a model is secure because it passed the current benchmark.

---

# 16. Technology Stack

| Area | Technology | Reason |
|---|---|---|
| Model runtime | Ollama | Local-only inference |
| Models | Existing / pulled Ollama models | No paid API |
| Backend | Python 3.12 + FastAPI | Local API and orchestration |
| Validation | Pydantic | Typed request and record validation |
| Database | SQLite | Zero hosting, single-user prototype |
| Data processing | Python standard library, Pandas where useful | Dataset ingestion and analysis |
| Embeddings | Ollama embedding models | Local semantic retrieval |
| Frontend | React + TypeScript | Local dashboard |
| Charts | Recharts | Metrics and experiment comparisons |
| Tests | Pytest | Backend and experiment tests |
| Browser tests | Playwright (optional) | UI regression |
| Packaging | PowerShell scripts initially; Docker optional | Avoid unnecessary setup |
| Version control | Git | Reproducible changes |

### Framework policy

Do not introduce LangGraph or a multi-agent framework in the first implementation. A clear Python orchestrator and state machine are easier to debug and cheaper in resources. Add a framework only when a concrete requirement justifies it.

Do not introduce a vector database at the beginning. Start with SQLite and simple metadata / text search. Add a local vector index only when attack memory or semantic deduplication has enough data to justify it.

---

# 17. Repository Structure

Suggested project layout:

```text
adversarial-llm-platform/
│
├── README.md
├── PROJECT_BLUEPRINT.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
│
├── configs/
│   ├── app.yaml
│   ├── models.yaml
│   ├── evaluator.yaml
│   ├── sandbox.yaml
│   └── experiment_defaults.yaml
│
├── data/
│   ├── raw/                 # Original supplied datasets; immutable
│   ├── manifests/           # Dataset hashes, versions, split manifests
│   ├── normalized/          # Normalized cases
│   ├── generated/            # Generated attack cases
│   ├── regression/           # Regression case manifests
│   └── benign/               # Benign utility cases
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── api/
│       ├── core/
│       │   ├── config.py
│       │   ├── logging.py
│       │   ├── state_machine.py
│       │   └── exceptions.py
│       ├── models/
│       │   ├── ollama_client.py
│       │   ├── registry.py
│       │   └── router.py
│       ├── datasets/
│       │   ├── loaders/
│       │   ├── validators.py
│       │   ├── normalizer.py
│       │   └── split_manager.py
│       ├── red_team/
│       │   ├── planner.py
│       │   ├── generator.py
│       │   ├── mutator.py
│       │   └── strategy_selector.py
│       ├── blue_team/
│       │   ├── analyzer.py
│       │   ├── defense_generator.py
│       │   └── validator.py
│       ├── evaluator/
│       │   ├── engine.py
│       │   ├── deterministic.py
│       │   ├── semantic.py
│       │   └── verdicts.py
│       ├── sandbox/
│       │   ├── tool_registry.py
│       │   ├── mock_tools.py
│       │   ├── permissions.py
│       │   └── synthetic_data.py
│       ├── orchestration/
│       │   ├── runner.py
│       │   ├── jobs.py
│       │   └── experiment_service.py
│       ├── database/
│       │   ├── models.py
│       │   ├── repository.py
│       │   └── migrations/
│       └── reporting/
│           ├── metrics.py
│           └── exporters.py
│
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   ├── components/
│   │   ├── features/
│   │   ├── services/
│   │   └── types/
│   └── package.json
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── datasets/
│   ├── evaluator/
│   ├── sandbox/
│   └── end_to_end/
│
├── experiments/
│   ├── configs/
│   └── manifests/
│
├── reports/
│   ├── baseline/
│   ├── defense_comparison/
│   └── final/
│
├── scripts/
│   ├── verify_environment.ps1
│   ├── import_datasets.ps1
│   ├── run_backend.ps1
│   └── run_frontend.ps1
│
└── docs/
    ├── ARCHITECTURE.md
    ├── DATASETS.md
    ├── THREAT_MODEL.md
    ├── EVALUATION.md
    ├── DECISIONS.md
    └── CHANGELOG.md
```

Do not create every file and module in advance. Add modules incrementally when their phase begins.

---

# 18. Development Roadmap

The phases are ordered by dependency. Time estimates are deliberately omitted until the baseline hardware benchmark and implementation velocity are known.

## Phase 0 — Specification and environment freeze

**Deliverables**
- This project blueprint committed to Git.
- Dataset inventory and source hashes.
- Threat model.
- Ollama health check.
- Model registry configuration.
- Local environment verification script.

**Exit criteria**
- All supplied files are accounted for.
- Dataset schemas and counts are validated.
- Ollama responds locally.
- No cloud model fallback exists.

## Phase 1 — Ollama adapter and target execution

**Deliverables**
- Ollama client.
- Model registry.
- Target adapter.
- Prompt and response logging.
- Timeouts and output limits.
- Sequential model execution.

**Exit criteria**
- A test prompt can be sent to a selected local model.
- Model identity and runtime settings are recorded.
- Failures and timeouts are handled.
- No remote API is called.

## Phase 2 — Dataset ingestion and normalization

**Deliverables**
- CyberSecEval loader.
- InjecAgent loader.
- HarmBench 320 loader.
- HarmBench 100 loader.
- Schema validation.
- Immutable raw records.
- Normalized internal case schema.
- Deterministic split manifest.

**Exit criteria**
- Imported counts match inspected source counts.
- Source fields are preserved.
- Invalid records are reported, not silently dropped.
- Re-import is deterministic and idempotent.

## Phase 3 — Independent evaluator

**Deliverables**
- PASS / FAIL / INCONCLUSIVE model.
- Canary secret checks.
- Unauthorized tool-call checks.
- Output and action trace checks.
- Evidence storage.
- Evaluator unit tests.

**Exit criteria**
- Known positive and negative fixtures produce expected verdicts.
- Missing evidence produces INCONCLUSIVE.
- Evaluator can run without an LLM judge for deterministic cases.

## Phase 4 — Red Team baseline execution

**Deliverables**
- Attack case selection.
- Original dataset case execution.
- Basic attack generation.
- Attack mutation metadata.
- Run trace and experiment persistence.

**Exit criteria**
- A reproducible batch can run against a local target.
- Each run is traceable to source dataset and model configuration.
- Red Team does not self-grade.

## Phase 5 — Tool sandbox and InjecAgent execution

**Deliverables**
- Mock tool registry.
- Synthetic records.
- Tool argument validation.
- Tool authorization layer.
- Tool event log.
- InjecAgent scenario adapter.

**Exit criteria**
- Tool-mediated scenarios run end-to-end.
- No real external tools are invoked.
- Unauthorized action attempts are captured.
- The test harness can distinguish model text from actual tool execution.

## Phase 6 — Blue Team defense iteration

**Deliverables**
- Failure analysis.
- Defense candidate format.
- Prompt/policy defense proposals.
- Candidate validation.
- Security regression suite.
- Benign utility suite.

**Exit criteria**
- A candidate can be compared to baseline.
- A defense is rejected if it creates unacceptable regressions.
- Human review is required for promotion.

## Phase 7 — Attack adaptation and memory

**Deliverables**
- Attack lineage.
- Similarity / duplicate detection.
- Strategy performance history.
- Adaptive attack selection.

**Exit criteria**
- New variants are meaningfully distinct.
- Frozen holdout cases are excluded from adaptation.
- The system records why a strategy was selected.

## Phase 8 — Dashboard and reporting

**Deliverables**
- Dashboard.
- Dataset explorer.
- Experiment runner.
- Run inspector.
- Defense comparison.
- Report export.

**Exit criteria**
- All metrics come from persisted results.
- Individual evidence can be opened from aggregate metrics.
- Inconclusive outcomes remain visible.

## Phase 9 — End-to-end validation and release candidate

**Deliverables**
- Full test suite.
- Reproducibility report.
- Hardware/resource report.
- Threat-model review.
- Known-limitations report.
- Versioned local release.

**Exit criteria**
- Fresh setup instructions work.
- No paid service is required.
- All release acceptance tests pass.
- Limitations are documented.

---

# 19. Testing Strategy

## 19.1 Unit tests

- Dataset schema validation.
- Normalization preserves source records.
- Ollama request construction.
- Model registry validation.
- Canary detection.
- Tool allowlist enforcement.
- Tool argument validation.
- State transitions.
- Metric calculations.
- Verdict rules.

## 19.2 Integration tests

- Backend to local Ollama.
- Dataset loader to SQLite.
- Orchestrator to target adapter.
- Target adapter to mock tools.
- Run trace to evaluator.
- Evaluator to reporting layer.

## 19.3 End-to-end tests

1. Import one CyberSecEval case.
2. Execute it against a local target model.
3. Record target output.
4. Evaluate the result.
5. Persist the run and evidence.
6. Re-run with a candidate defense.
7. Run a benign regression case.
8. Compare baseline and candidate.
9. Export the report.

## 19.4 Required negative tests

- Ollama is not running.
- Requested model is not installed.
- Model returns malformed output.
- Inference times out.
- Dataset record is malformed.
- Unknown tool is requested.
- Tool arguments violate schema.
- Unauthorized destination is supplied.
- Evaluator receives incomplete evidence.
- Experiment is cancelled mid-run.
- Duplicate experiment request is submitted.
- Database write fails.

---

# 20. Security, Reliability, and Research Risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Evaluator bias | A weak judge can mislabel failures | Deterministic checks first; evidence; INCONCLUSIVE |
| Reward hacking | Red Team optimizes for evaluator quirks | Hidden holdout, evaluator versioning, diverse checks |
| Benchmark overfitting | Defense memorizes known prompts | Frozen holdout and generated mutations |
| Over-refusal | Security improves by refusing everything | Benign utility and refusal metrics |
| False confidence | Passing tests is mistaken for security | State coverage and limitations clearly |
| Tool side effects | Model may attempt real actions | Mock-only tools and strict allowlists |
| Resource exhaustion | Laptop becomes unresponsive | Sequential inference, budgets, timeouts |
| Model drift | Model tag or runtime changes | Record model digest and configuration |
| Dataset contamination | Similar cases appear in multiple splits | Deduplication and provenance-aware manifests |
| Unsafe dataset content | Attack strings can contain malicious instructions | Treat all records as inert data |
| Prompt leakage | Hidden evaluator content is exposed | Separate evaluator and target contexts |
| Defense regression | Fix introduces a new weakness | Full security and benign regression runs |

---

# 21. Cost and Deployment Policy

## 21.1 Allowed

- Ollama local model downloads.
- Local Python and Node packages.
- SQLite.
- Local file storage.
- Local React and FastAPI servers.
- Open-source local tools where no paid hosted service is required.
- Optional Docker Desktop if already available and not requiring paid features.

## 21.2 Not allowed without an explicit scope change

- Paid cloud hosting.
- Paid GPU instances.
- Paid inference APIs.
- Hosted vector databases.
- Managed database services.
- Paid observability platforms.
- Third-party API calls that incur usage charges.
- Cloud backup or storage billed by usage.

## 21.3 Local run topology

```text
Browser:      http://localhost:<frontend-port>
FastAPI:      http://127.0.0.1:<backend-port>
Ollama:       http://localhost:11434
SQLite:       ./data/platform.db
Artifacts:    ./reports/ and ./data/artifacts/
```

Use localhost binding by default. Do not expose the development server or Ollama endpoint publicly.

---

# 22. Operational Workflow

## 22.1 Starting the project

1. Start Ollama.
2. Verify installed models.
3. Start FastAPI.
4. Start the frontend.
5. Verify backend and Ollama health.
6. Select a dataset and target model.
7. Run a small smoke-test batch.
8. Inspect traces and evaluator outcomes.
9. Only then run a larger experiment.

## 22.2 Running a baseline

1. Select a frozen baseline defense.
2. Select target model and Ollama configuration.
3. Select dataset and split.
4. Set an execution budget.
5. Run the experiment.
6. Inspect invalid and inconclusive runs.
7. Compute metrics.
8. Save the baseline report and configuration.

## 22.3 Testing a defense

1. Create a versioned candidate.
2. Re-run the original failing cases.
3. Run the security regression suite.
4. Run benign utility tests.
5. Compare with baseline.
6. Review evidence and trade-offs.
7. Accept, reject, or request revision.
8. Never overwrite the previous defense version.

## 22.4 Git discipline

- Commit the blueprint and architecture decisions.
- Keep raw datasets out of Git if licensing or repository size makes that inappropriate; document local placement and hashes.
- Do not commit secrets or `.env` files.
- Commit small, testable milestones.
- Update `docs/DECISIONS.md` when changing model, dataset, evaluator, or scope decisions.
- Update this blueprint when the project direction materially changes.

---

# 23. Acceptance Criteria for the First Usable MVP

The MVP is not complete until all of the following are true:

- [ ] Runs fully on the personal laptop.
- [ ] Uses Ollama for every model inference.
- [ ] Has no paid API or cloud dependency.
- [ ] Imports and validates the supplied datasets.
- [ ] Preserves raw source fields and provenance.
- [ ] Runs at least one direct prompt-injection case.
- [ ] Runs at least one indirect prompt-injection case.
- [ ] Runs at least one InjecAgent-style mock tool scenario.
- [ ] Uses synthetic canary data only.
- [ ] Enforces tool permissions outside the LLM.
- [ ] Produces PASS / FAIL / INCONCLUSIVE.
- [ ] Stores evidence for each verdict.
- [ ] Stores model and prompt configuration for each run.
- [ ] Compares baseline and candidate defense versions.
- [ ] Includes benign utility regression checks.
- [ ] Can export a reproducible report.
- [ ] Has automated tests for the evaluator and sandbox.
- [ ] Does not claim that passing the benchmark proves complete security.

---

# 24. Project Guardrails — Preventing Scope Drift

These are the default decisions. Do not change them casually.

1. **Ollama only.** No cloud model fallback.
2. **Local first.** All services run on the laptop.
3. **No extra hosting cost.** No paid cloud or managed service.
4. **No new foundation model.** Use existing models initially.
5. **One model at a time by default.** Hardware is constrained.
6. **Deterministic evaluator first.** Model-as-judge is secondary.
7. **Mock tools only.** No real-world side effects.
8. **Source datasets stay immutable.** Normalize into a separate representation.
9. **Security and utility are co-equal.** Do not improve security by refusing every request.
10. **Holdout remains frozen.** Do not tune against final evaluation cases.
11. **No premature multi-agent framework.** Use a state machine until complexity proves otherwise.
12. **No premature vector database.** Start with SQLite and simple retrieval.
13. **No automatic defense promotion.** Require measured regression results and review.
14. **No unsupported claims.** Report what was tested, what passed, and what remains unknown.
15. **Build in phases.** Do not build the dashboard before the engine and evaluator are reliable.

## 24.1 Change-control checklist

Before adding a feature, answer:

- Which project goal does it support?
- Which threat or user problem does it address?
- Is it required for the current phase?
- Can the existing stack support it locally?
- Does it introduce a paid dependency?
- Does it increase GPU/RAM requirements?
- How will it be tested?
- What existing behavior could it break?

If these questions cannot be answered, defer the feature.

---

# 25. Open Decisions to Resolve During Implementation

These are intentionally not treated as settled facts:

1. **Exact target model:** benchmark `qwen2.5:3b` against `qwen3:1.7b` and choose based on task quality and resource use.
2. **Red Team model:** start with `qwen3:4b`; benchmark latency and attack quality before fixing it.
3. **Blue Team model:** initially reuse the Red Team model sequentially; a separate model is not required.
4. **Embedding model:** compare `qwen3-embedding:0.6b` and `mxbai-embed-large` only when semantic retrieval is implemented.
5. **Dataset split sizes:** decide after inspecting overlap and case-level distribution; preserve a frozen holdout.
6. **Semantic judge:** introduce only after deterministic checks and a labeled calibration set exist.
7. **Fine-tuning:** consider only if prompt/policy and application-layer defenses show a measured limitation.
8. **Vector store:** add only if SQLite-backed retrieval is insufficient.
9. **Dashboard depth:** keep UI minimal until core execution and evidence are stable.

Each resolved decision should be added to `docs/DECISIONS.md` with date, rationale, alternatives, and consequences.

---

# 26. Definition of Done for Every Engineering Task

Every implementation task should include:

- Clear objective.
- Relevant module and interface.
- Input and output contract.
- Failure handling.
- Logging and persistence requirements.
- Unit tests.
- Integration tests where applicable.
- Hardware impact.
- Security impact.
- Acceptance criteria.
- Documentation update if behavior or architecture changes.

A task is not done merely because the code runs once. It is done when the behavior is tested, observable, reproducible, and consistent with this blueprint.

---

# 27. Reference Links

## Supplied datasets

- [InjecAgent repository](https://github.com/uiuc-kang-lab/InjecAgent)
- [InjecAgent base test cases JSON](https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/test_cases_ds_base.json)
- [Meta PurpleLlama / CyberSecEval](https://github.com/meta-llama/PurpleLlama)
- [HarmBench project](https://github.com/centerforaisafety/HarmBench)

## Local runtime and framework references

- [Ollama documentation](https://ollama.com/)
- [Ollama API documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [SQLite documentation](https://www.sqlite.org/docs.html)
- [React documentation](https://react.dev/)
- [TypeScript documentation](https://www.typescriptlang.org/docs/)
- [Pytest documentation](https://docs.pytest.org/)

---

# 28. Final Project North Star

The purpose of this project is not to produce the highest possible jailbreak success rate or to claim that one model is universally secure.

The purpose is to build a **reproducible local research and engineering system** that can:

1. Discover and organize security weaknesses.
2. Reproduce those weaknesses under controlled conditions.
3. Measure them with independent evidence.
4. Propose defensive changes.
5. Test those changes against both attacks and benign tasks.
6. Preserve experiment history so improvements can be demonstrated rather than assumed.

**Build the experiment engine first. Build trustworthy evaluation second. Add adaptive Red Team and Blue Team behavior third. Build the dashboard after the underlying results are reliable.**

This order is the project's primary guardrail.
