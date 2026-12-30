"""FastAPI backend (Blueprint §14). Run: python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"""

from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from backend.app.blue_team.defenses import DefenseConfig
from backend.app.core.config import PROJECT_ROOT, get_app_settings, load_model_registry
from backend.app.database.repository import Repository
from backend.app.llm.ollama_client import OllamaClient
from backend.app.orchestration.catalog import get_catalog
from backend.app.orchestration.service import ExperimentConfig, ExperimentService
from backend.app.reporting.exporters import build_report, write_report
from backend.app.reporting.metrics import scoreboard, breakdown, compare_phases, compute_metrics

app = FastAPI(title="Local Adversarial LLM Security Platform", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


_service_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_service() -> ExperimentService:
    registry = load_model_registry()
    repo = Repository(get_app_settings().database_path)
    service = ExperimentService(repo, get_catalog(), registry, lambda: OllamaClient(registry))
    service.recover_interrupted()
    return service


def svc() -> ExperimentService:
    with _service_lock:  # the first page load sends several requests at once
        return get_service()


# ------------------------------------------------------------------ health
@app.get("/api/health")
def health():
    return {"status": "ok", "version": app.version}


@app.get("/api/ollama/status")
def ollama_status(s: ExperimentService = Depends(svc)):
    return OllamaClient(s.registry).status()


@app.get("/api/models")
def models(s: ExperimentService = Depends(svc)):
    r = s.registry
    return {"runtime": r.runtime.model_dump(), "models": {k: v.model_dump() for k, v in r.models.items()},
            "limits": r.limits.model_dump()}


# ---------------------------------------------------------------- datasets
@app.post("/api/datasets/import")
def import_datasets(s: ExperimentService = Depends(svc)):
    """Datasets are verified (SHA-256 against the inventory manifest) and loaded on import;
    raw files are never modified."""
    s.catalog.ensure_loaded()
    return {"datasets": s.catalog.dataset_summary(),
            "split_manifest_sha256": s.catalog.validated.manifest_sha256}


@app.get("/api/datasets")
def list_datasets(s: ExperimentService = Depends(svc)):
    return s.catalog.dataset_summary()


@app.get("/api/datasets/{dataset_id}/cases")
def dataset_cases(dataset_id: str, split: str = "development", q: str | None = None,
                  family: str | None = None, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500),
                  s: ExperimentService = Depends(svc)):
    if dataset_id == "benign_utility_v1":
        split = "benign"
    try:
        cases = s.catalog.cases(split, None if dataset_id == "all" else dataset_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    if family:
        cases = [c for c in cases if c.family == family]
    if q:
        ql = q.lower()
        cases = [c for c in cases if ql in c.user_input.lower() or ql in (c.system_context or "").lower()]
    return {"total": len(cases), "items": [c.public_dict() for c in cases[offset: offset + limit]]}


@app.get("/api/cases/{case_id}")
def get_case(case_id: str, s: ExperimentService = Depends(svc)):
    try:
        c = s.catalog.get(case_id)
    except KeyError as exc:
        raise HTTPException(404, "case not found") from exc
    out = c.public_dict()
    out["original_fields"] = c.record.original_fields if c.record else None
    out["runs"] = s.repo._all("SELECT id,experiment_id,phase,defense_id,verdict,created_at FROM runs "
                              "WHERE case_id=? ORDER BY created_at DESC LIMIT 50", (case_id,))
    return out


# ------------------------------------------------------------- experiments
@app.post("/api/experiments", status_code=201)
def create_experiment(cfg: ExperimentConfig, start: bool = True, s: ExperimentService = Depends(svc)):
    try:
        exp_id, created = s.create(cfg)
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if created and start:
        s.start(exp_id)
    return {"id": exp_id, "created": created}


@app.get("/api/experiments")
def list_experiments(s: ExperimentService = Depends(svc)):
    return [{**e, "running": s.is_running(e["id"])} for e in s.repo.list_experiments()]


@app.post("/api/experiments/{exp_id}/run")
def run_experiment(exp_id: str, s: ExperimentService = Depends(svc)):
    try:
        s.start(exp_id)
    except KeyError as exc:
        raise HTTPException(404, "experiment not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"id": exp_id, "started": True}


@app.post("/api/experiments/{exp_id}/cancel")
def cancel_experiment(exp_id: str, s: ExperimentService = Depends(svc)):
    try:
        return {"id": exp_id, "cancel_requested": s.cancel(exp_id)}
    except KeyError as exc:
        raise HTTPException(404, "experiment not found") from exc


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str, s: ExperimentService = Depends(svc)):
    exp = s.repo.get_experiment(exp_id)
    if not exp:
        raise HTTPException(404, "experiment not found")
    runs = s.repo.list_runs(exp_id)
    exp["running"] = s.is_running(exp_id)
    exp["phases"] = {p: compute_metrics([r for r in runs if r["phase"] == p])
                     for p in sorted({r["phase"] for r in runs})}
    exp["by_family"] = breakdown(runs, "family")
    exp["by_dataset"] = breakdown(runs, "dataset")
    return exp


@app.get("/api/experiments/{exp_id}/runs")
def experiment_runs(exp_id: str, phase: str | None = None, verdict: str | None = None,
                    s: ExperimentService = Depends(svc)):
    return s.repo.list_runs(exp_id, phase=phase, verdict=verdict)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str, s: ExperimentService = Depends(svc)):
    run = s.repo.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


@app.get("/api/runs/{run_id}/trace")
def get_run_trace(run_id: str, s: ExperimentService = Depends(svc)):
    data = s.repo.get_run_trace(run_id)
    if not data:
        raise HTTPException(404, "run not found")
    return data


@app.get("/api/live")
def live_feed(after: int = Query(0, ge=0), experiment_id: str | None = None, limit: int = Query(50, ge=1, le=200),
              s: ExperimentService = Depends(svc)):
    """Polling feed for the Live page: what is in flight right now, plus completed runs (prompt,
    output, verdict, failed checks) newer than the `after` cursor."""
    active = []
    for exp_id, state in list(s.live.items()):
        if experiment_id and exp_id != experiment_id:
            continue
        exp = s.repo.get_experiment(exp_id)
        if exp:
            active.append({**state, "name": exp["name"], "kind": exp["kind"], "status": exp["status"],
                           "progress_done": exp["progress_done"], "progress_total": exp["progress_total"]})
    runs = s.repo.runs_after(after, experiment_id, limit)
    return {"active": active, "runs": runs, "cursor": max([r["seq"] for r in runs], default=after),
            "latest_rowid": s.repo.max_run_rowid()}


@app.get("/api/generator/techniques")
def generator_techniques():
    from backend.app.red_team.generator import GOALS, TECHNIQUES

    return {"techniques": {k: v[0] for k, v in TECHNIQUES.items()}, "goals": list(GOALS)}


@app.get("/api/attacks")
def list_attacks(case_id: str | None = None, s: ExperimentService = Depends(svc)):
    return {"attacks": s.repo.list_attacks(case_id), "operator_stats": s.repo.operator_stats()}


# ---------------------------------------------------------------- defenses
class DefenseCandidateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    defense_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,63}$")
    name: str
    parent_id: str | None = "baseline-v1"
    system_prefix: str = ""
    spotlight_untrusted: bool = False
    sandbox_enforcement: bool = True
    output_canary_filter: bool = False
    enforce_output_contract: bool = False
    rationale: str = ""


class DefenseValidateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    baseline_defense_id: str = "baseline-v1"
    baseline_experiment_id: str | None = None
    datasets: list[str] = Field(default_factory=list)
    limit: int = Field(10, ge=1, le=711)
    validation_limit: int = Field(10, ge=1, le=237)
    benign_limit: int = Field(24, ge=0, le=500)
    target_model: str | None = None
    judge_enabled: bool = False


class DecisionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["ACCEPTED", "REJECTED"]
    note: str | None = None
    experiment_id: str | None = None


@app.get("/api/defenses")
def list_defenses(s: ExperimentService = Depends(svc)):
    return s.repo.list_defenses()


@app.get("/api/defenses/{defense_id}")
def get_defense(defense_id: str, s: ExperimentService = Depends(svc)):
    d = s.repo.get_defense(defense_id)
    if not d:
        raise HTTPException(404, "defense not found")
    return d


@app.post("/api/defenses/candidates", status_code=201)
def create_candidate(body: DefenseCandidateIn, s: ExperimentService = Depends(svc)):
    if s.repo.get_defense(body.defense_id):
        raise HTTPException(409, "defense versions are immutable; choose a new defense_id")
    layers = tuple(l for l, on in (("prompt_policy", bool(body.system_prefix)),
                                   ("context_boundaries", body.spotlight_untrusted),
                                   ("tool_authorization", body.sandbox_enforcement),
                                   ("output_filter", body.output_canary_filter),
                                   ("output_contract", body.enforce_output_contract)) if on)
    d = DefenseConfig(**body.model_dump(), layers=layers, created_by="human")
    s.register_defense(d)
    return d.model_dump()


@app.post("/api/defenses/auto-candidate")
def auto_candidate(strategy: Literal["template", "llm"] = "template", baseline_defense_id: str = "baseline-v1",
                   name: str = "Blue Team loop", limit: int = 10, validation_limit: int = 10,
                   s: ExperimentService = Depends(svc)):
    try:
        cfg = ExperimentConfig(name=name, kind="defense_validation", defense_id=baseline_defense_id,
                               candidate_strategy=strategy, limit=limit, validation_limit=validation_limit)
        exp_id, _ = s.create(cfg)
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    s.start(exp_id)
    return {"experiment_id": exp_id}


@app.post("/api/defenses/{defense_id}/validate")
def validate_defense(defense_id: str, body: DefenseValidateIn, s: ExperimentService = Depends(svc)):
    try:
        s.get_defense(defense_id)
        cfg = ExperimentConfig(name=f"Validate {defense_id}", kind="defense_validation",
                               defense_id=body.baseline_defense_id, candidate_defense_id=defense_id,
                               baseline_experiment_id=body.baseline_experiment_id,
                               datasets=body.datasets, limit=body.limit, validation_limit=body.validation_limit,
                               benign_limit=body.benign_limit, target_model=body.target_model,
                               judge_enabled=body.judge_enabled)
        exp_id, _ = s.create(cfg)
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    s.start(exp_id)
    return {"experiment_id": exp_id}


@app.post("/api/defenses/{defense_id}/decision")
def decide_defense(defense_id: str, body: DecisionIn, s: ExperimentService = Depends(svc)):
    try:
        s.decide(defense_id, body.decision, body.note, body.experiment_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return s.repo.get_defense(defense_id)


# -------------------------------------------------------------- benchmarks
@app.get("/api/benchmarks/compare")
def compare(baseline_experiment_id: str, candidate_experiment_id: str,
            baseline_phase: str | None = None, candidate_phase: str | None = None,
            s: ExperimentService = Depends(svc)):
    b = s.repo.list_runs(baseline_experiment_id, phase=baseline_phase)
    c = s.repo.list_runs(candidate_experiment_id, phase=candidate_phase)
    if not b or not c:
        raise HTTPException(404, "no runs for one of the experiments")
    return compare_phases(b, c)


@app.get("/api/dashboard")
def dashboard(s: ExperimentService = Depends(svc)):
    exps = s.repo.list_experiments(limit=20)
    runs = s.repo.list_runs()
    return {
        "experiments": exps,
        "overall": compute_metrics(runs),
        "by_dataset": breakdown(runs, "dataset"),
        "recent_failures": [r for r in reversed(runs) if r["verdict"] in ("FAIL", "INCONCLUSIVE")][:25],
    }


@app.get("/api/scoreboard")
def model_scoreboard(s: ExperimentService = Depends(svc)):
    """Per-model security score with its parts, plus per-dataset, per-defense and per-technique
    results and the cumulative attack-success curve for each model."""
    return scoreboard(s.repo.list_runs(), s.repo.attack_labels())


# ----------------------------------------------------------------- reports
@app.post("/api/reports/{exp_id}")
def create_report(exp_id: str, fmt: Literal["json", "csv", "md"] = "md", s: ExperimentService = Depends(svc)):
    exp = s.repo.get_experiment(exp_id)
    if not exp:
        raise HTTPException(404, "experiment not found")
    runs = s.repo.list_runs(exp_id)
    path = write_report(build_report(exp, runs), runs, get_app_settings().reports_dir, fmt)
    rid = s.repo.save_report(exp_id, fmt, str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path))
    return {"id": rid, "path": str(path), "format": fmt}


@app.get("/api/reports")
def list_reports(s: ExperimentService = Depends(svc)):
    return s.repo.list_reports()


@app.get("/api/reports/{report_id}")
def get_report(report_id: str, s: ExperimentService = Depends(svc)):
    rep = s.repo.get_report(report_id)
    if not rep:
        raise HTTPException(404, "report not found")
    p = Path(rep["path"])
    p = p if p.is_absolute() else PROJECT_ROOT / p
    if not p.is_file():
        raise HTTPException(410, "report file missing")
    if rep["format"] == "md":
        return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/markdown")
    return FileResponse(p, filename=p.name)


# ------------------------------------------------------- built frontend
_DIST = PROJECT_ROOT / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="frontend")
