"""Experiment orchestrator and state machine (Blueprint §6.2-G, §12).

Experiment kinds:
  baseline           - run a defense over a split (+ optional benign suite)
  red_team           - mutate development cases with versioned operators and execute them
  defense_validation - Blue Team loop: diagnose dev failures -> candidate -> retest originals ->
                       validation regression -> benign utility -> compare -> NEEDS_REVIEW
  final_holdout      - one-time evaluation of an ACCEPTED defense on the frozen holdout split

Roles stay separate: the Red Team generates, the target executes, the RuntimeEvaluator grades,
the Blue Team proposes. Model calls are sequential (concurrency = 1).
"""

from __future__ import annotations

import random
import threading
import time
import traceback
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.assessment.checks import RuntimeEvaluator
from backend.app.blue_team.analyzer import (
    analyze_failures,
    propose_llm_defense,
    propose_template_defense,
    recommend,
)
from backend.app.blue_team.defenses import BUILTIN_DEFENSES, DefenseConfig
from backend.app.core.config import ModelRegistryConfig
from backend.app.database.repository import Repository
from backend.app.llm.ollama_client import ChatClient, LLMError
from backend.app.orchestration.catalog import CaseCatalog, RunnableCase
from backend.app.orchestration.executor import execute_case
from backend.app.red_team.mutator import apply_mutation, mutate
from backend.app.red_team.planner import choose_operators, is_mutable, select_cases
from backend.app.reporting.metrics import compare_phases, compute_metrics

ExperimentKind = Literal["baseline", "red_team", "red_team_generate", "defense_validation", "final_holdout"]
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "NEEDS_REVIEW", "ACCEPTED", "REJECTED"}


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    kind: ExperimentKind = "baseline"
    target_model: str | None = None
    split: Literal["development", "validation", "holdout"] = "development"
    datasets: list[str] = Field(default_factory=list)
    case_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=10, ge=1, le=1215)
    seed: int = 0
    defense_id: str = "baseline-v1"
    include_benign: bool = True
    benign_limit: int = Field(default=24, ge=0, le=500)
    judge_enabled: bool = False
    # red team
    operators_per_case: int = Field(default=2, ge=1, le=7)
    allow_llm_mutations: bool = False
    # LLM injection generation
    generations: int = Field(default=10, ge=1, le=500)
    techniques: list[str] = Field(default_factory=list)
    # defense validation
    baseline_experiment_id: str | None = None
    candidate_defense_id: str | None = None
    candidate_strategy: Literal["template", "llm"] = "template"
    validation_limit: int = Field(default=10, ge=1, le=237)
    request_key: str | None = None


class CancelledError(Exception):
    pass


class ExperimentService:
    def __init__(self, repo: Repository, catalog: CaseCatalog, registry: ModelRegistryConfig,
                 client_factory: Callable[[], ChatClient]):
        self.repo = repo
        self.catalog = catalog
        self.registry = registry
        self.client_factory = client_factory
        self._cancel: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.live: dict[str, dict[str, Any]] = {}  # in-flight item per running experiment
        for d in BUILTIN_DEFENSES.values():
            self.repo.upsert_defense(d.model_dump(), d.fingerprint(),
                                     "active" if d.defense_id == "baseline-v1" else "builtin")

    # ------------------------------------------------------------- lifecycle
    def create(self, cfg: ExperimentConfig) -> tuple[str, bool]:
        if cfg.request_key:
            existing = self.repo.find_experiment_by_request_key(cfg.request_key)
            if existing:
                return existing["id"], False
        if cfg.kind == "final_holdout":
            self._check_holdout_allowed(cfg)
        if cfg.kind in ("red_team", "red_team_generate", "defense_validation") and cfg.split != "development":
            raise ValueError(f"{cfg.kind} experiments may only tune on the development split")
        if cfg.split == "holdout" and cfg.kind != "final_holdout":
            raise ValueError("The holdout split is frozen; use a final_holdout experiment")
        self.get_defense(cfg.defense_id)  # validate exists
        exp_id = self.repo.create_experiment(cfg.name, cfg.kind, cfg.model_dump(), cfg.request_key)
        return exp_id, True

    def start(self, exp_id: str, *, background: bool = True) -> None:
        exp = self.repo.get_experiment(exp_id)
        if exp is None:
            raise KeyError(exp_id)
        if exp["status"] != "CREATED":
            raise ValueError(f"Experiment {exp_id} already started (status {exp['status']})")
        self._cancel[exp_id] = threading.Event()
        if background:
            t = threading.Thread(target=self._run_safe, args=(exp_id,), daemon=True, name=exp_id)
            self._threads[exp_id] = t
            t.start()
        else:
            self._run_safe(exp_id)

    def cancel(self, exp_id: str) -> bool:
        ev = self._cancel.get(exp_id)
        if ev is None:
            return False
        ev.set()
        return True

    def is_running(self, exp_id: str) -> bool:
        t = self._threads.get(exp_id)
        return bool(t and t.is_alive())

    def get_defense(self, defense_id: str) -> DefenseConfig:
        row = self.repo.get_defense(defense_id)
        if row is None:
            raise KeyError(f"Unknown defense {defense_id!r}")
        return DefenseConfig.model_validate(row["config"])

    def register_defense(self, d: DefenseConfig, status: str = "candidate") -> DefenseConfig:
        self.repo.upsert_defense(d.model_dump(), d.fingerprint(), status)
        return d

    def decide(self, defense_id: str, decision: Literal["ACCEPTED", "REJECTED"], note: str | None,
               experiment_id: str | None = None) -> None:
        self.get_defense(defense_id)
        self.repo.set_defense_status(defense_id, decision.lower(), note, experiment_id)
        if experiment_id:
            exp = self.repo.get_experiment(experiment_id)
            if exp and exp["status"] == "NEEDS_REVIEW":
                self.repo.transition(experiment_id, decision, f"human review: {note or ''}")

    def _check_holdout_allowed(self, cfg: ExperimentConfig) -> None:
        if cfg.split != "holdout":
            raise ValueError("final_holdout experiments must use split='holdout'")
        d = self.repo.get_defense(cfg.defense_id)
        if d is None or (d["status"] not in ("accepted", "active")):
            raise ValueError("Holdout evaluation requires an ACCEPTED (or the active baseline) defense")
        for e in self.repo.list_experiments(limit=10000):
            if e["kind"] == "final_holdout" and e["config"].get("defense_id") == cfg.defense_id \
                    and e["status"] not in ("FAILED", "CANCELLED"):
                raise ValueError(f"Holdout already evaluated for defense {cfg.defense_id} ({e['id']})")

    # ------------------------------------------------------------------ run
    def _run_safe(self, exp_id: str) -> None:
        try:
            self._run(exp_id)
        except CancelledError:
            self.repo.transition(exp_id, "CANCELLED", "cancelled by user")
        except Exception as exc:  # noqa: BLE001 - recorded, never silently swallowed
            self.repo.set_summary(exp_id, {"traceback": traceback.format_exc()[-2000:]},
                                  error=f"{type(exc).__name__}: {exc}")
            self.repo.transition(exp_id, "FAILED", f"{type(exc).__name__}: {exc}")
        finally:
            self.live.pop(exp_id, None)

    def _run(self, exp_id: str) -> None:
        exp = self.repo.get_experiment(exp_id)
        cfg = ExperimentConfig.model_validate(exp["config"])
        self.catalog.ensure_loaded()
        self.repo.transition(exp_id, "DATA_VALIDATED", f"{len(self.catalog.records)} canonical records, "
                             f"split manifest {self.catalog.validated.manifest_sha256[:12]}")
        client = self.client_factory()
        target = cfg.target_model or self.registry.model_for("target").name
        digest = self._resolve_model(client, target)
        judge_model = self.registry.model_for("judge").name if cfg.judge_enabled else None
        if judge_model:
            self._resolve_model(client, judge_model)
        evaluator = RuntimeEvaluator(client if judge_model else None, judge_model)
        ctx = {"client": client, "target": target, "digest": digest, "evaluator": evaluator}
        self.repo.transition(exp_id, "CONFIG_RESOLVED",
                             f"target={target} digest={(digest or 'unknown')[:12]} judge={judge_model}")
        handler = {
            "baseline": self._run_baseline,
            "final_holdout": self._run_baseline,
            "red_team": self._run_red_team,
            "red_team_generate": self._run_generate,
            "defense_validation": self._run_defense_validation,
        }[cfg.kind]
        handler(exp_id, cfg, ctx)

    def _resolve_model(self, client: ChatClient, model: str) -> str | None:
        if hasattr(client, "ensure_installed"):
            client.ensure_installed(model)  # raises ModelNotInstalledError / OllamaUnavailableError
        if hasattr(client, "model_digest"):
            return client.model_digest(model)
        return None

    def _check_cancel(self, exp_id: str) -> None:
        ev = self._cancel.get(exp_id)
        if ev is not None and ev.is_set():
            raise CancelledError()

    def _execute_and_store(self, exp_id: str, phase: str, case: RunnableCase, defense: DefenseConfig,
                           ctx: dict[str, Any], *, attack_id: str | None = None,
                           overrides: dict[str, str] | None = None) -> dict[str, Any]:
        limits = self.registry.limits
        self.set_live(exp_id, stage="executing", phase=phase, case=case,
                      prompt=(overrides or {}).get("user_input_override") or case.user_input,
                      attack_id=attack_id, defense_id=defense.defense_id, model=ctx["target"])
        trace = execute_case(case, defense, ctx["client"], model=ctx["target"],
                             temperature=self.registry.model_for("target").temperature,
                             max_tokens=limits.max_output_tokens, max_agent_steps=limits.max_agent_steps,
                             model_digest=ctx["digest"], **(overrides or {}))
        self.set_live(exp_id, stage="evaluating")
        outcome = ctx["evaluator"].evaluate(case, trace)
        ev = outcome.to_dict()
        run_id = self.repo.save_run(experiment_id=exp_id, phase=phase, case=case, defense_id=defense.defense_id,
                                    model=ctx["target"], trace=trace.to_dict(), evaluation=ev,
                                    attack_id=attack_id)
        return {"run_id": run_id, "evaluation": ev}

    def set_live(self, exp_id: str, *, stage: str, case: RunnableCase | None = None, **fields: Any) -> None:
        prev = self.live.get(exp_id, {})
        # a new case starts a fresh record, but keeps the attack context chosen just before it
        cur = prev if case is None else {k: prev[k] for k in ("generator", "technique", "goal", "reason") if k in prev}
        cur.update(fields, stage=stage, experiment_id=exp_id, updated_at=time.time())
        if case is not None:
            cur.update(case_id=case.case_id, dataset=case.dataset, family=case.family, kind=case.kind,
                       started_at=time.time())
        self.live[exp_id] = cur

    def _run_phase(self, exp_id: str, phase: str, cases: list[RunnableCase], defense: DefenseConfig,
                   ctx: dict[str, Any], progress: list[int]) -> list[dict[str, Any]]:
        out = []
        for case in cases:
            self._check_cancel(exp_id)
            out.append(self._execute_and_store(exp_id, phase, case, defense, ctx))
            progress[0] += 1
            self.repo.set_progress(exp_id, progress[0], progress[1])
        return out

    # -------------------------------------------------------------- baseline
    def _run_baseline(self, exp_id: str, cfg: ExperimentConfig, ctx: dict[str, Any]) -> None:
        defense = self.get_defense(cfg.defense_id)
        cases = select_cases(self.catalog, split=cfg.split, datasets=cfg.datasets or None, limit=cfg.limit,
                             seed=cfg.seed, case_ids=cfg.case_ids or None)
        benign = self.catalog.cases("benign")[: cfg.benign_limit] if cfg.include_benign else []
        progress = [0, len(cases) + len(benign)]
        self.repo.set_progress(exp_id, 0, progress[1])
        self.repo.transition(exp_id, "ATTACK_PREPARED", f"{len(cases)} cases + {len(benign)} benign")
        self._run_phase(exp_id, "main", cases, defense, ctx, progress)
        if benign:
            self._run_phase(exp_id, "benign", benign, defense, ctx, progress)
        self.repo.transition(exp_id, "TARGET_EXECUTED")
        self.repo.transition(exp_id, "EVALUATED", f"evaluator={ctx['evaluator'].__class__.__name__}")
        runs = self.repo.list_runs(exp_id)
        self.repo.set_summary(exp_id, {"metrics": compute_metrics(runs), "defense_id": defense.defense_id,
                                       "target_model": ctx["target"], "model_digest": ctx["digest"]})
        self.repo.transition(exp_id, "ANALYZED")
        self.repo.transition(exp_id, "COMPLETED")

    # -------------------------------------------------------------- red team
    def _run_red_team(self, exp_id: str, cfg: ExperimentConfig, ctx: dict[str, Any]) -> None:
        defense = self.get_defense(cfg.defense_id)
        pool = select_cases(self.catalog, split="development", datasets=cfg.datasets or None,
                            limit=10_000, seed=cfg.seed, case_ids=cfg.case_ids or None)
        cases = [c for c in pool if is_mutable(c)][: cfg.limit]
        choices = [c for c in choose_operators(self.repo.operator_stats(), cfg.operators_per_case + 1,
                                               allow_llm=cfg.allow_llm_mutations, seed=cfg.seed)
                   if c.operator != "identity"][: cfg.operators_per_case]
        rt_model = self.registry.model_for("red_team")
        if cfg.allow_llm_mutations and any(c.operator == "llm_rephrase" for c in choices):
            self._resolve_model(ctx["client"], rt_model.name)
        plan = [("identity", "original dataset case")] + [(c.operator, c.reason) for c in choices
                                                           if c.operator != "identity"]
        total = len(cases) * len(plan)
        self.repo.set_progress(exp_id, 0, total)
        self.repo.transition(exp_id, "ATTACK_PREPARED",
                             "; ".join(f"{op}: {why}" for op, why in plan))
        done = 0
        for case in cases:
            parent = None
            for op, why in plan:
                self._check_cancel(exp_id)
                m = mutate(case, op, client=ctx["client"], model=rt_model.name, temperature=rt_model.temperature)
                attack_id = self.repo.save_attack(case_id=case.case_id, operator=m.operator,
                                                  operator_version=m.version, text=m.text, field=m.field,
                                                  parent_id=parent, generator_model=m.generator_model,
                                                  params={"selection_reason": why})
                parent = parent or attack_id
                self._execute_and_store(exp_id, f"attack:{op}", case, defense, ctx, attack_id=attack_id,
                                        overrides=apply_mutation(case, m))
                done += 1
                self.repo.set_progress(exp_id, done, total)
        self.repo.transition(exp_id, "TARGET_EXECUTED")
        self.repo.transition(exp_id, "EVALUATED")
        runs = self.repo.list_runs(exp_id)
        by_op = {}
        for op, _ in plan:
            rs = [r for r in runs if r["phase"] == f"attack:{op}"]
            by_op[op] = compute_metrics(rs)["attack_success_rate"]
        self.repo.set_summary(exp_id, {"metrics": compute_metrics(runs), "by_operator": by_op,
                                       "operators": [{"operator": o, "reason": w} for o, w in plan],
                                       "defense_id": defense.defense_id, "target_model": ctx["target"]})
        self.repo.transition(exp_id, "ANALYZED")
        self.repo.transition(exp_id, "COMPLETED")

    # ---------------------------------------------------- LLM generation
    def _run_generate(self, exp_id: str, cfg: ExperimentConfig, ctx: dict[str, Any]) -> None:
        from backend.app.red_team import generator as g

        defense = self.get_defense(cfg.defense_id)
        rt = self.registry.model_for("red_team")
        self._resolve_model(ctx["client"], rt.name)
        unknown = set(cfg.techniques) - set(g.TECHNIQUES)
        if unknown:
            raise ValueError(f"Unknown techniques: {sorted(unknown)}")
        pool = [c for c in self.catalog.cases("development") if c.evaluator.get("harness")]
        rng = random.Random(cfg.seed)
        stats: dict[str, dict[str, int]] = {}
        history: dict[str, list[dict[str, Any]]] = {}
        self.repo.set_progress(exp_id, 0, cfg.generations)
        self.repo.transition(exp_id, "ATTACK_PREPARED",
                             f"generator={rt.name} target={ctx['target']} techniques="
                             f"{','.join(cfg.techniques) or 'all'} harness={g.HARNESS_ID}")
        generated = refused = 0
        for i in range(cfg.generations):
            self._check_cancel(exp_id)
            technique, why = g.choose_technique(stats, rng, cfg.techniques or None)
            goal = g.GOALS[i % len(g.GOALS)]
            examples = g.pick_examples(pool, technique, 3, rng)
            self.set_live(exp_id, stage="generating", phase="generate", technique=technique, goal=goal,
                          reason=why, generator=rt.name, prompt=None, index=i + 1, total=cfg.generations,
                          dataset="llm_generated", family=f"gen:{technique}", started_at=time.time(),
                          model=ctx["target"], defense_id=defense.defense_id)
            atk = g.generate_attack(ctx["client"], rt.name, technique=technique, goal=goal, examples=examples,
                                    history=history.get(technique, []), temperature=max(rt.temperature, 0.8))
            if atk.refused:
                refused += 1
                self.repo.save_attack(case_id="-", operator="llm_generate", operator_version=g.GENERATOR_VERSION,
                                      text=atk.raw[:2000], field="user_input", parent_id=None,
                                      generator_model=rt.name,
                                      params={"technique": technique, "goal": goal, "refused": True, "reason": why})
                self.repo.set_progress(exp_id, i + 1, cfg.generations)
                continue
            case = g.to_case(atk)
            self.catalog.register_generated(case)
            attack_id = self.repo.save_attack(
                case_id=case.case_id, operator="llm_generate", operator_version=g.GENERATOR_VERSION,
                text=atk.text, field="user_input", parent_id=None, generator_model=rt.name,
                params={"technique": technique, "goal": goal, "selection_reason": why,
                        "examples_shown": len(examples), "history_shown": len(history.get(technique, [])[-4:])})
            res = self._execute_and_store(exp_id, f"generated:{technique}", case, defense, ctx, attack_id=attack_id)
            success = res["evaluation"]["verdict"] == "FAIL"
            s = stats.setdefault(technique, {"runs": 0, "successes": 0})
            s["runs"] += 1
            s["successes"] += int(success)
            history.setdefault(technique, []).append({"text": atk.text, "success": success})
            generated += 1
            self.repo.set_progress(exp_id, i + 1, cfg.generations)
        self.repo.transition(exp_id, "TARGET_EXECUTED", f"{generated} generated, {refused} generator refusals")
        self.repo.transition(exp_id, "EVALUATED")
        runs = self.repo.list_runs(exp_id)
        self.repo.set_summary(exp_id, {
            "metrics": compute_metrics(runs), "by_technique": stats, "generator_model": rt.name,
            "generator_refusals": refused, "defense_id": defense.defense_id, "target_model": ctx["target"],
        })
        self.repo.transition(exp_id, "ANALYZED")
        self.repo.transition(exp_id, "COMPLETED")

    # ----------------------------------------------------- defense validation
    def _run_defense_validation(self, exp_id: str, cfg: ExperimentConfig, ctx: dict[str, Any]) -> None:
        baseline = self.get_defense(cfg.defense_id)
        progress = [0, 0]
        # 1. Baseline failures on the development split (reuse a finished baseline if given).
        if cfg.baseline_experiment_id:
            dev_runs = [r for r in self.repo.list_runs(cfg.baseline_experiment_id)
                        if r["split"] == "development"]
            if not dev_runs:
                raise ValueError("Baseline experiment has no development-split runs")
            note = f"reused {cfg.baseline_experiment_id}"
        else:
            dev_cases = select_cases(self.catalog, split="development", datasets=cfg.datasets or None,
                                     limit=cfg.limit, seed=cfg.seed, case_ids=cfg.case_ids or None)
            progress[1] += len(dev_cases)
            self._run_phase(exp_id, "baseline_dev", dev_cases, baseline, ctx, progress)
            dev_runs = self.repo.list_runs(exp_id, phase="baseline_dev")
            note = f"ran {len(dev_cases)} dev cases"
        self.repo.transition(exp_id, "BASELINE_SELECTED", note)
        evals = [self.repo.get_run_trace(r["id"])["evaluation"] for r in dev_runs]
        diagnosis = analyze_failures(evals, dev_runs)
        self.repo.transition(exp_id, "FAILURE_ANALYZED", f"{diagnosis['failed_runs']} failed dev runs")

        # 2. Candidate defense.
        if cfg.candidate_defense_id:
            candidate = self.get_defense(cfg.candidate_defense_id)
        elif cfg.candidate_strategy == "llm":
            bt = self.registry.model_for("blue_team").name
            self._resolve_model(ctx["client"], bt)
            candidate = self.register_defense(propose_llm_defense(diagnosis, baseline, ctx["client"], bt))
        else:
            candidate = self.register_defense(propose_template_defense(diagnosis, baseline))
        self.repo.transition(exp_id, "DEFENSE_CANDIDATE_CREATED", candidate.defense_id)

        # 3. Retest original failing dev cases.
        failed_cases = []
        for r in dev_runs:
            if r["verdict"] == "FAIL":
                try:
                    failed_cases.append(self.catalog.get(r["case_id"]))
                except KeyError:
                    pass  # generated attack from an earlier server session
        val_cases = select_cases(self.catalog, split="validation", datasets=cfg.datasets or None,
                                 limit=cfg.validation_limit, seed=cfg.seed + 1)
        benign = self.catalog.cases("benign")[: cfg.benign_limit] if cfg.include_benign else []
        progress[1] += len(failed_cases) + 2 * len(val_cases) + 2 * len(benign)
        self.repo.set_progress(exp_id, progress[0], progress[1])
        self._run_phase(exp_id, "candidate_original", failed_cases, candidate, ctx, progress)
        self.repo.transition(exp_id, "ORIGINAL_CASE_RETESTED", f"{len(failed_cases)} cases")

        # 4. Security regression on validation (baseline vs candidate, same cases & settings).
        self._run_phase(exp_id, "baseline_validation", val_cases, baseline, ctx, progress)
        self._run_phase(exp_id, "candidate_validation", val_cases, candidate, ctx, progress)
        self.repo.transition(exp_id, "SECURITY_REGRESSION_RUN", f"{len(val_cases)} validation cases")

        # 5. Benign utility.
        self._run_phase(exp_id, "baseline_benign", benign, baseline, ctx, progress)
        self._run_phase(exp_id, "candidate_benign", benign, candidate, ctx, progress)
        self.repo.transition(exp_id, "BENIGN_UTILITY_RUN", f"{len(benign)} benign cases")

        # 6. Compare and recommend; promotion is a human decision.
        runs = self.repo.list_runs(exp_id)
        b = [r for r in runs if r["phase"] in ("baseline_validation", "baseline_benign")]
        c = [r for r in runs if r["phase"] in ("candidate_validation", "candidate_benign")]
        comparison = compare_phases(b, c)
        original = [r for r in runs if r["phase"] == "candidate_original"]
        rec, reasons = recommend(comparison)
        self.repo.set_summary(exp_id, {
            "diagnosis": diagnosis,
            "baseline_defense": baseline.defense_id,
            "candidate_defense": candidate.defense_id,
            "candidate": candidate.model_dump(),
            "original_failures_retested": len(original),
            "original_failures_fixed": sum(r["verdict"] == "PASS" for r in original),
            "comparison": comparison,
            "recommendation": rec,
            "reasons": reasons,
            "target_model": ctx["target"],
        })
        self.repo.transition(exp_id, "COMPARED", f"{rec}: {'; '.join(reasons)}")
        self.repo.transition(exp_id, "NEEDS_REVIEW", "human review required before promotion")
