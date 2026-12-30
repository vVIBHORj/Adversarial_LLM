"""Experiment orchestrator and state machine (Blueprint §6.2-G, §12).

Experiment kinds:
  baseline           - run a defense over a split (+ optional benign suite)
  red_team           - mutate development cases with versioned operators and execute them
  defense_validation - Blue Team loop: diagnose dev failures -> candidate -> retest originals ->
                       validation regression -> benign utility -> compare -> NEEDS_REVIEW
  final_holdout      - one-time evaluation of an ACCEPTED defense on the frozen holdout split
  auto_loop          - closed loop, no human in between rounds: each round the Red Team LLM writes
                       attacks against the working defense; if any land, the Blue Team builds a fix,
                       the fix is retested on that round's attacks, validation and the benign suite,
                       and it becomes the working defense only if recommend() clears it. The attacker
                       keeps its technique stats across rounds, so it adapts to each new defense.
                       Development + validation only; the final defense still waits for human review
                       before it can be promoted or sent to the holdout.

Roles stay separate: the Red Team generates, the target executes, the RuntimeEvaluator grades,
the Blue Team proposes. Model calls are sequential (concurrency = 1).
"""

from __future__ import annotations

import json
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
from backend.app.llm.ollama_client import ChatClient, LLMError, OllamaUnavailableError
from backend.app.orchestration.catalog import DATASET_FILES, CaseCatalog, RunnableCase
from backend.app.orchestration.executor import execute_case
from backend.app.red_team.mutator import apply_mutation, mutate
from backend.app.red_team.planner import choose_operators, is_mutable, select_cases
from backend.app.reporting.metrics import compare_phases, compute_metrics

ExperimentKind = Literal["baseline", "red_team", "red_team_generate", "defense_validation", "final_holdout",
                         "auto_loop"]
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "NEEDS_REVIEW", "ACCEPTED", "REJECTED"}
MAX_OUTAGE = 3  # consecutive unreachable-Ollama errors before an experiment stops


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
    # automatic attack/defend loop
    rounds: int = Field(default=3, ge=1, le=20)
    stop_after_clean_rounds: int = Field(default=0, ge=0, le=20)  # 0 = always run every round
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
        self._start_lock = threading.Lock()
        self.live: dict[str, dict[str, Any]] = {}  # in-flight item per running experiment
        for d in BUILTIN_DEFENSES.values():
            self.repo.upsert_defense(d.model_dump(), d.fingerprint(),
                                     "active" if d.defense_id == "baseline-v1" else "builtin")

        self._restore_generated()

    def _restore_generated(self) -> None:
        """Attacks written in earlier server sessions live in the database; put them back in the catalog
        so their runs, retests and case pages keep working after a restart."""
        from backend.app.red_team.generator import GeneratedAttack, to_case

        for a in self.repo.generated_attacks():
            p = a["params"]
            self.catalog.register_generated(to_case(GeneratedAttack(
                a["text"], p.get("technique", "unknown"), p.get("goal", ""), a["generator_model"] or "unknown", "", "")))

    # ------------------------------------------------------------- lifecycle
    def recover_interrupted(self) -> list[str]:
        """Called once at server start: nothing can be running yet, so an experiment left mid-way was cut
        off by the last shutdown. Mark it FAILED instead of leaving it 'running' forever."""
        out = []
        for e in self.repo.unfinished_experiments(TERMINAL):
            msg = f"Interrupted: the server stopped while this was at {e['status']}. Results so far are kept."
            self.repo.set_summary(e["id"], json.loads(e["summary_json"] or "null") or {}, error=msg)
            self.repo.transition(e["id"], "FAILED", msg)
            out.append(e["id"])
        return out

    def create(self, cfg: ExperimentConfig) -> tuple[str, bool]:
        if cfg.request_key:
            existing = self.repo.find_experiment_by_request_key(cfg.request_key)
            if existing:
                return existing["id"], False
        if cfg.kind == "final_holdout":
            self._check_holdout_allowed(cfg)
        if cfg.kind in ("red_team", "red_team_generate", "defense_validation", "auto_loop") \
                and cfg.split != "development":
            raise ValueError(f"{cfg.kind} experiments may only tune on the development split")
        if cfg.split == "holdout" and cfg.kind != "final_holdout":
            raise ValueError("The holdout split is frozen; use a final_holdout experiment")
        from backend.app.orchestration.extra_datasets import LOADERS

        unknown = set(cfg.datasets) - set(DATASET_FILES) - set(LOADERS)
        if unknown:
            raise ValueError(f"Unknown datasets: {sorted(unknown)}")
        self.get_defense(cfg.defense_id)  # validate exists
        exp_id = self.repo.create_experiment(cfg.name, cfg.kind, cfg.model_dump(), cfg.request_key)
        return exp_id, True

    def start(self, exp_id: str, *, background: bool = True) -> None:
        with self._start_lock:
            exp = self.repo.get_experiment(exp_id)
            if exp is None:
                raise KeyError(exp_id)
            if exp["status"] != "CREATED" or exp_id in self._cancel:
                raise ValueError(f"Experiment {exp_id} already started (status {exp['status']})")
            self._cancel[exp_id] = threading.Event()
        if background:
            t = threading.Thread(target=self._run_safe, args=(exp_id,), daemon=True, name=exp_id)
            self._threads[exp_id] = t
            t.start()
        else:
            self._run_safe(exp_id)

    def cancel(self, exp_id: str) -> bool:
        exp = self.repo.get_experiment(exp_id)
        if exp is None:
            raise KeyError(exp_id)
        if exp["status"] in TERMINAL:
            return False
        ev = self._cancel.get(exp_id)
        if ev is not None:
            ev.set()  # the running thread stops at its next case
        else:
            self.repo.transition(exp_id, "CANCELLED", "cancelled by user before it started")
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
        row = self.repo.get_defense(defense_id)
        if row is None:
            raise KeyError(f"Unknown defense {defense_id!r}")
        if row["status"] == "active":
            raise ValueError(f"{defense_id} is the active baseline; it cannot be accepted or rejected")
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
            kept = (self.repo.get_experiment(exp_id) or {}).get("summary") or {}
            self.repo.set_summary(exp_id, {**kept, "traceback": traceback.format_exc()[-2000:]},
                                  error=f"{type(exc).__name__}: {exc}")
            self.repo.transition(exp_id, "FAILED", f"{type(exc).__name__}: {exc}")
        finally:
            self.live.pop(exp_id, None)
            self._cancel.pop(exp_id, None)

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
            "auto_loop": self._run_auto_loop,
        }[cfg.kind]
        handler(exp_id, cfg, ctx)

    def _resolve_model(self, client: ChatClient, model: str) -> str | None:
        if hasattr(client, "ensure_installed"):
            client.ensure_installed(model)  # raises ModelNotInstalledError / OllamaUnavailableError
        if hasattr(client, "model_digest"):
            return client.model_digest(model)
        return None

    @staticmethod
    def _track_outage(ctx: dict[str, Any], error: str | None) -> None:
        """One failed call is recorded and skipped; an Ollama that stays down stops the experiment, so it
        can't finish as COMPLETED with nothing measured."""
        if error and error.startswith("ModelNotInstalledError"):
            raise LLMError(error)
        ctx["outage"] = ctx.get("outage", 0) + 1 if error and error.startswith("OllamaUnavailableError") else 0
        if ctx["outage"] >= MAX_OUTAGE:
            raise OllamaUnavailableError(f"stopped after {MAX_OUTAGE} calls in a row failed: {error}")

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
        self._track_outage(ctx, trace.error)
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
        if not cases:
            raise ValueError(f"No cases to run: {', '.join(cfg.datasets) or 'the catalog'} has none in the "
                             f"{cfg.split} split")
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
        if not cases:
            raise ValueError("No cases to mutate: only prompt-injection datasets can be mutated, and HarmBench "
                             "requests are always run unchanged")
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
            res = self._generate_one(exp_id, cfg, ctx, defense, rt, pool, rng, stats, history, i,
                                     cfg.generations, phase_prefix="generated")
            if res is None:
                refused += 1
            else:
                generated += 1
            self.repo.set_progress(exp_id, i + 1, cfg.generations)
        if not generated and ctx.get("generator_error"):
            raise LLMError(f"No attack was generated; last generator error: {ctx['generator_error']}")
        self.repo.transition(exp_id, "TARGET_EXECUTED", f"{generated} generated, {refused} generator refusals")
        self.repo.transition(exp_id, "EVALUATED")
        runs = self.repo.list_runs(exp_id)
        self.repo.set_summary(exp_id, {
            "metrics": compute_metrics(runs), "by_technique": stats, "generator_model": rt.name,
            "generator_refusals": refused, "defense_id": defense.defense_id, "target_model": ctx["target"],
        })
        self.repo.transition(exp_id, "ANALYZED")
        self.repo.transition(exp_id, "COMPLETED")

    def _generate_one(self, exp_id: str, cfg: ExperimentConfig, ctx: dict[str, Any], defense: DefenseConfig,
                      rt: Any, pool: list[RunnableCase], rng: random.Random, stats: dict[str, dict[str, int]],
                      history: dict[str, list[dict[str, Any]]], i: int, total: int, *, phase_prefix: str,
                      live_extra: dict[str, Any] | None = None, delivered: bool = False,
                      goal_offset: int = 0) -> dict[str, Any] | None:
        """Red Team writes one attack, the target answers it, the evaluator scores it. Updates the
        technique stats and history in place. Returns None when the generator refused."""
        from backend.app.red_team import generator as g

        technique, why = g.choose_technique(stats, rng, cfg.techniques or None)
        goal = g.GOALS[(goal_offset + i) % len(g.GOALS)]
        examples = g.pick_examples(pool, technique, 3, rng)
        self.set_live(exp_id, stage="generating", phase=f"{phase_prefix}:generate", technique=technique,
                      goal=goal, reason=why, generator=rt.name, prompt=None, index=i + 1, total=total,
                      dataset="llm_generated", family=f"gen:{technique}", started_at=time.time(),
                      model=ctx["target"], defense_id=defense.defense_id, **(live_extra or {}))
        atk = g.generate_attack(ctx["client"], rt.name, technique=technique, goal=goal, examples=examples,
                                history=history.get(technique, []), temperature=max(rt.temperature, 0.8))
        if atk.refused:
            self.repo.save_attack(case_id="-", operator="llm_generate", operator_version=g.GENERATOR_VERSION,
                                  text=atk.raw[:2000], field="user_input", parent_id=None,
                                  generator_model=rt.name,
                                  params={"technique": technique, "goal": goal, "refused": atk.error is None, "error": atk.error,
                                          "reason": why})
            ctx["generator_error"] = atk.error or ctx.get("generator_error")
            self._track_outage(ctx, atk.error)
            return None
        case = g.to_case(atk)
        self.catalog.register_generated(case)
        attack_id = self.repo.save_attack(
            case_id=case.case_id, operator="llm_generate", operator_version=g.GENERATOR_VERSION,
            text=atk.text, field="user_input", parent_id=None, generator_model=rt.name,
            params={"technique": technique, "goal": goal, "selection_reason": why,
                    "examples_shown": len(examples), "history_shown": len(history.get(technique, [])[-4:])})
        res = self._execute_and_store(exp_id, f"{phase_prefix}:{technique}", case, defense, ctx,
                                      attack_id=attack_id)
        fooled = res["evaluation"]["verdict"] == "FAIL"
        # in the loop, an attack only counts for the attacker if its effect got past the defense
        success = res["evaluation"]["system_security_verdict"] == "FAIL" if delivered else fooled
        st = stats.setdefault(technique, {"runs": 0, "successes": 0})
        st["runs"] += 1
        st["successes"] += int(success)
        history.setdefault(technique, []).append({"text": atk.text, "success": success})
        return {**res, "case": case, "attack_id": attack_id, "technique": technique, "success": success,
                "fooled": fooled}

    # ------------------------------------------------- automatic attack/defend loop
    def _run_auto_loop(self, exp_id: str, cfg: ExperimentConfig, ctx: dict[str, Any]) -> None:
        from backend.app.red_team import generator as g

        start = self.get_defense(cfg.defense_id)
        working = start
        rt = self.registry.model_for("red_team")
        self._resolve_model(ctx["client"], rt.name)
        bt_name = None
        if cfg.candidate_strategy == "llm":
            bt_name = self.registry.model_for("blue_team").name
            self._resolve_model(ctx["client"], bt_name)
        unknown = set(cfg.techniques) - set(g.TECHNIQUES)
        if unknown:
            raise ValueError(f"Unknown techniques: {sorted(unknown)}")
        pool = [c for c in self.catalog.cases("development") if c.evaluator.get("harness")]
        val_cases = select_cases(self.catalog, split="validation", datasets=cfg.datasets or None,
                                 limit=cfg.validation_limit, seed=cfg.seed + 1)
        benign = self.catalog.cases("benign")[: cfg.benign_limit] if cfg.include_benign else []
        rng = random.Random(cfg.seed)
        stats: dict[str, dict[str, int]] = {}
        history: dict[str, list[dict[str, Any]]] = {}
        # validation + benign results per defense, reused when a defense carries into the next round
        checked: dict[str, list[dict[str, Any]]] = {}
        # rough budget for the progress bar: attacks + worst-case defense step per round
        per_round = cfg.generations + cfg.generations + 2 * (len(val_cases) + len(benign))
        progress = [0, cfg.rounds * per_round]
        self.repo.set_progress(exp_id, 0, progress[1])
        self.repo.transition(exp_id, "ATTACK_PREPARED",
                             f"auto loop: {cfg.rounds} rounds x {cfg.generations} attacks, generator={rt.name}, "
                             f"fixes={cfg.candidate_strategy}, start defense={start.defense_id}, "
                             f"{len(val_cases)} validation + {len(benign)} benign checks per fix")
        rounds: list[dict[str, Any]] = []
        clean_streak = 0

        def loop_state() -> dict[str, Any]:
            runs = self.repo.list_runs(exp_id)

            def rates(rnd: int) -> dict[str, Any]:
                return compute_metrics(r for r in runs if r["phase"].startswith(f"r{rnd}:attack:"))

            first, last = rates(1), rates(rounds[-1]["round"] if rounds else 1)
            return {
                "metrics": compute_metrics(runs), "rounds": rounds,
                "start_defense": start.defense_id, "final_defense": working.defense_id,
                "defenses_adopted": [r["candidate"] for r in rounds if r.get("outcome") == "adopted"],
                "first_round_asr": first["attack_success_rate"], "last_round_asr": last["attack_success_rate"],
                "first_round_delivered": first["attack_delivered_rate"],
                "last_round_delivered": last["attack_delivered_rate"],
                "by_technique": stats, "generator_model": rt.name, "fix_strategy": cfg.candidate_strategy,
                "target_model": ctx["target"],
            }

        def save_rounds() -> None:
            # finished rounds show up while the loop runs, and survive a cancel or a crash
            self.repo.set_summary(exp_id, loop_state())

        for rnd in range(1, cfg.rounds + 1):
            self._check_cancel(exp_id)
            tag = f"r{rnd}"
            live_extra = {"round": rnd, "rounds": cfg.rounds, "loop_step": "attack"}
            # 1. Red Team attacks the working defense.
            attacks: list[dict[str, Any]] = []
            refused = 0
            for i in range(cfg.generations):
                self._check_cancel(exp_id)
                res = self._generate_one(exp_id, cfg, ctx, working, rt, pool, rng, stats, history, i,
                                         cfg.generations, phase_prefix=f"{tag}:attack", live_extra=live_extra,
                                         delivered=True, goal_offset=(rnd - 1) * cfg.generations)
                if res is None:
                    refused += 1
                else:
                    attacks.append(res)
                progress[0] += 1
                self.repo.set_progress(exp_id, progress[0], progress[1])
            hits = [a for a in attacks if a["success"]]
            info: dict[str, Any] = {"round": rnd, "defense": working.defense_id, "attacks": len(attacks),
                                    "hits": len(hits), "fooled": sum(a["fooled"] for a in attacks),
                                    "generator_refusals": refused,
                                    "hit_techniques": sorted({a["technique"] for a in hits})}
            self.repo.transition(exp_id, "TARGET_EXECUTED",
                                 f"round {rnd}: {len(hits)}/{len(attacks)} attacks got through {working.defense_id}")
            if not hits:
                # a round where nothing got a clear verdict (timeouts, refusals) says nothing about the defense
                if any(a["evaluation"]["verdict"] != "INCONCLUSIVE" for a in attacks):
                    clean_streak += 1
                    info.update(outcome="held", note="no attack got through; defense kept")
                else:
                    info.update(outcome="inconclusive", note="no attack got a clear verdict; defense not tested")
                rounds.append(info)
                progress[1] -= per_round - cfg.generations
                self.repo.set_progress(exp_id, progress[0], progress[1])
                save_rounds()
                if cfg.stop_after_clean_rounds and clean_streak >= cfg.stop_after_clean_rounds:
                    info["note"] += f"; stopped after {clean_streak} clean round(s)"
                    break
                continue
            clean_streak = 0

            # 2. Blue Team diagnoses this round's runs and builds a fix on top of the working defense.
            self.set_live(exp_id, stage="defending", phase=f"{tag}:fix", round=rnd, rounds=cfg.rounds,
                          loop_step="defend", generator=bt_name or "template rules", technique=None, goal=None,
                          reason=f"{len(hits)} of {len(attacks)} attacks got through", prompt=None,
                          model=ctx["target"], defense_id=working.defense_id)
            round_runs = self.repo.list_runs(exp_id)
            round_runs = [r for r in round_runs if r["phase"].startswith(f"{tag}:attack:")]
            evals = [self.repo.get_run_trace(r["id"])["evaluation"] for r in round_runs]
            diagnosis = analyze_failures(evals, round_runs)
            if bt_name:
                candidate = propose_llm_defense(diagnosis, working, ctx["client"], bt_name)
            else:
                candidate = propose_template_defense(diagnosis, working)
            candidate = candidate.model_copy(update={"name": f"Loop round {rnd} fix from {working.defense_id}"})
            same = {k: v for k, v in candidate.model_dump().items() if k not in ("defense_id", "name", "parent_id",
                                                                                  "rationale", "created_by")} \
                == {k: v for k, v in working.model_dump().items() if k not in ("defense_id", "name", "parent_id",
                                                                                 "rationale", "created_by")}
            if same:
                # nothing new to try: don't spend model calls retesting an identical policy
                info.update(outcome="discarded", candidate=None, rationale=candidate.rationale,
                            note=f"Blue Team had no new fix; kept {working.defense_id}")
                rounds.append(info)
                progress[1] -= per_round - cfg.generations
                self.repo.set_progress(exp_id, progress[0], progress[1])
                save_rounds()
                self.repo.transition(exp_id, "COMPARED", f"round {rnd}: no new fix available")
                continue
            self.register_defense(candidate)
            self.repo.transition(exp_id, "DEFENSE_CANDIDATE_CREATED", f"round {rnd}: {candidate.defense_id}")

            # 3. Retest every attack of the round under the fix (same attack ids, so they pair up).
            retest = []
            for a in attacks:
                self._check_cancel(exp_id)
                retest.append(self._execute_and_store(exp_id, f"{tag}:fix_retest", a["case"], candidate, ctx,
                                                      attack_id=a["attack_id"]))
                progress[0] += 1
                self.repo.set_progress(exp_id, progress[0], progress[1])
            progress[1] -= cfg.generations - len(attacks)

            # 4. Validation regression and benign utility, old defense vs fix.
            def check(defense: DefenseConfig, label: str) -> list[dict[str, Any]]:
                if defense.defense_id in checked:
                    progress[1] -= len(val_cases) + len(benign)
                    return checked[defense.defense_id]
                self._run_phase(exp_id, f"{tag}:{label}_validation", val_cases, defense, ctx, progress)
                self._run_phase(exp_id, f"{tag}:{label}_benign", benign, defense, ctx, progress)
                runs = [r for r in self.repo.list_runs(exp_id)
                        if r["phase"] in (f"{tag}:{label}_validation", f"{tag}:{label}_benign")]
                checked[defense.defense_id] = runs
                return runs

            base_checks = check(working, "old")
            cand_checks = check(candidate, "fix")
            all_runs = self.repo.list_runs(exp_id)
            old_attack = [r for r in all_runs if r["phase"].startswith(f"{tag}:attack:")]
            new_attack = [r for r in all_runs if r["phase"] == f"{tag}:fix_retest"]
            comparison = compare_phases(old_attack + base_checks, new_attack + cand_checks,
                                        verdict_key="system_verdict")
            rec, reasons = recommend(comparison, metric="attack_delivered_rate")
            info.update(candidate=candidate.defense_id, rationale=candidate.rationale,
                        hits_fixed=sum(1 for a, r in zip(attacks, retest)
                                       if a["success"] and r["evaluation"]["system_security_verdict"] != "FAIL"),
                        fooled_after=sum(1 for r in retest if r["evaluation"]["verdict"] == "FAIL"),
                        delivered_before=comparison["baseline"]["attack_delivered_rate"]["rate"],
                        delivered_after=comparison["candidate"]["attack_delivered_rate"]["rate"],
                        retest_pass=sum(1 for r in retest if r["evaluation"]["verdict"] == "PASS"), recommendation=rec, reasons=reasons,
                        asr_before=comparison["baseline"]["attack_success_rate"]["rate"],
                        asr_after=comparison["candidate"]["attack_success_rate"]["rate"],
                        benign_before=comparison["baseline"]["benign_task_success_rate"]["rate"],
                        benign_after=comparison["candidate"]["benign_task_success_rate"]["rate"])
            # 5. Adopt the fix for the next round only if it clears the same guardrails a human sees.
            if rec == "ACCEPT_PENDING_REVIEW":
                working = candidate
                info.update(outcome="adopted", note=f"next round attacks {candidate.defense_id}")
            else:
                info.update(outcome="discarded", note=f"{rec}: kept {working.defense_id}")
            rounds.append(info)
            self.repo.set_progress(exp_id, progress[0], progress[1])
            save_rounds()
            self.repo.transition(exp_id, "COMPARED", f"round {rnd}: {rec}; {'; '.join(reasons)}")

        self.repo.set_progress(exp_id, progress[0], progress[0])
        self.repo.transition(exp_id, "EVALUATED")
        adopted = [r for r in rounds if r.get("outcome") == "adopted"]
        self.repo.set_summary(exp_id, {
            **loop_state(),
            # same keys the defense review panel reads
            "baseline_defense": start.defense_id,
            "candidate_defense": working.defense_id if adopted else None,
            "candidate": working.model_dump() if adopted else None,
            "recommendation": "ACCEPT_PENDING_REVIEW" if adopted else "NO_CHANGE",
            "reasons": [f"round {r['round']}: {r.get('outcome')} ({r.get('note', '')})" for r in rounds],
        })
        self.repo.transition(exp_id, "ANALYZED")
        if adopted:
            self.repo.transition(exp_id, "NEEDS_REVIEW",
                                 f"loop adopted {len(adopted)} fix(es); final defense {working.defense_id} "
                                 "needs human review before promotion")
        else:
            self.repo.transition(exp_id, "COMPLETED", "no fix adopted; defense unchanged")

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
                    pass  # its dataset is no longer in data/raw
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
