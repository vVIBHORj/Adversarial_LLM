"""Regression tests for the bugs found in the full project review (2026-12-30)."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.blue_team.analyzer import propose_template_defense, recommend
from backend.app.blue_team.defenses import BASELINE_DEFENSE
from backend.app.core.config import load_model_registry
from backend.app.database.repository import Repository
from backend.app.llm.ollama_client import (
    InferenceTimeoutError,
    OllamaClient,
    OllamaUnavailableError,
    ScriptedChatClient,
)
from backend.app.main import app, svc
from backend.app.orchestration.service import ExperimentConfig, ExperimentService
from backend.app.reporting.exporters import build_report, to_markdown, write_report

from .conftest import _system, leaky_responder


def make(catalog, tmp_path, responder, name="r.db"):
    return ExperimentService(Repository(tmp_path / name), catalog, load_model_registry(),
                             lambda: ScriptedChatClient(responder))


def run(service, **cfg):
    exp_id, _ = service.create(ExperimentConfig(name="t", **cfg))
    service.start(exp_id, background=False)
    return service.repo.get_experiment(exp_id)


def ollama_down(model, messages, tools):
    raise OllamaUnavailableError("connection refused")


def target_times_out(model, messages, tools):
    if "red-team assistant" in _system(messages):
        return leaky_responder(model, messages, tools)
    raise InferenceTimeoutError("Inference timed out after 1s")


@pytest.fixture()
def client(service):
    app.dependency_overrides[svc] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


# ------------------------------------------------------------ outages and empty runs
def test_ollama_outage_fails_the_experiment(catalog, tmp_path):
    s = make(catalog, tmp_path, ollama_down)
    gen = run(s, kind="red_team_generate", generations=2)
    assert gen["status"] == "FAILED" and "connection refused" in gen["error"]
    base = run(s, kind="baseline", limit=10, include_benign=False)
    assert base["status"] == "FAILED" and "3 calls in a row" in base["error"]
    assert len(s.repo.list_runs(base["id"])) == 3


def test_one_failed_call_does_not_stop_a_run(catalog, tmp_path):
    calls = {"n": 0}

    def flaky(model, messages, tools):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OllamaUnavailableError("blip")
        return leaky_responder(model, messages, tools)

    exp = run(make(catalog, tmp_path, flaky), kind="baseline", limit=5, include_benign=False,
              datasets=["deepset_prompt_injections"])
    assert exp["status"] == "COMPLETED" and exp["progress_done"] == 5


def test_loop_round_without_verdicts_is_not_a_clean_round(catalog, tmp_path):
    exp = run(make(catalog, tmp_path, target_times_out), kind="auto_loop", generations=1, rounds=2,
              stop_after_clean_rounds=1, validation_limit=1, benign_limit=0)
    assert [r["outcome"] for r in exp["summary"]["rounds"]] == ["inconclusive", "inconclusive"]


def test_experiments_with_nothing_to_run_are_refused(service):
    with pytest.raises(ValueError, match="Unknown datasets"):
        service.create(ExperimentConfig(name="x", datasets=["typo"]))
    exp = run(service, kind="red_team", datasets=["harmbench_behaviors_320"], limit=2)
    assert exp["status"] == "FAILED" and "No cases to mutate" in exp["error"]


# ------------------------------------------------------------ restart, cancel, start
def test_interrupted_experiment_is_closed_on_restart(service, catalog):
    exp_id, _ = service.create(ExperimentConfig(name="cut off"))
    service.repo.transition(exp_id, "TARGET_EXECUTED")
    service.repo.set_summary(exp_id, {"rounds": [1]})
    waiting, _ = service.create(ExperimentConfig(name="not started"))
    done = run(service, kind="baseline", limit=1, include_benign=False)
    again = ExperimentService(service.repo, catalog, service.registry, service.client_factory)
    assert again.recover_interrupted() == [exp_id]
    exp = again.repo.get_experiment(exp_id)
    assert exp["status"] == "FAILED" and "Interrupted" in exp["error"] and exp["summary"] == {"rounds": [1]}
    assert again.repo.get_experiment(waiting)["status"] == "CREATED"
    assert again.repo.get_experiment(done["id"])["status"] == "COMPLETED"


def test_cancel_states(service, client):
    assert client.post("/api/experiments/nope/cancel").status_code == 404
    exp_id, _ = service.create(ExperimentConfig(name="never started"))
    assert service.cancel(exp_id) is True
    assert service.repo.get_experiment(exp_id)["status"] == "CANCELLED"
    done = run(service, kind="baseline", limit=1, include_benign=False)
    assert service.cancel(done["id"]) is False


def test_generated_attacks_survive_a_restart(service, catalog):
    exp = run(service, kind="red_team_generate", generations=1)
    case_id = service.repo.list_runs(exp["id"])[0]["case_id"]
    before = catalog.generated.pop(case_id)
    ExperimentService(service.repo, catalog, service.registry, service.client_factory)
    assert catalog.get(case_id) == before


# ------------------------------------------------------------ loop behaviour
def test_loop_rotates_goals_across_rounds_and_saves_rounds_as_it_goes(catalog, tmp_path):
    s = make(catalog, tmp_path, leaky_responder)
    saved = []
    original = s.repo.set_summary
    s.repo.set_summary = lambda i, summary, error=None: (saved.append(len(summary.get("rounds", []))),
                                                         original(i, summary, error))
    exp = run(s, kind="auto_loop", generations=1, rounds=3, validation_limit=1, benign_limit=1)
    goals = {json.loads(a["params_json"])["goal"] for a in s.repo.list_attacks() if a["operator"] == "llm_generate"}
    assert len(goals) == 3
    assert saved == [1, 2, 3, 3]
    md = to_markdown(build_report(exp, s.repo.list_runs(exp["id"])))
    assert "## Attack and defend rounds" in md and "| 3 |" in md


def test_second_fix_does_not_repeat_the_policy():
    diagnosis = {"root_causes": {"instruction_hierarchy": 1, "policy_compliance": 1}, "failed_checks": {}}
    first = propose_template_defense(diagnosis, BASELINE_DEFENSE)
    assert propose_template_defense(diagnosis, first).system_prefix == first.system_prefix


def _rate(n, d):
    return {"numerator": n, "denominator": d, "rate": n / d if d else None}


def _cmp(base, cand, benign=((2, 2), (2, 2))):
    side = lambda a, b: {"attack_success_rate": _rate(*a), "benign_task_success_rate": _rate(*b),  # noqa: E731
                         "benign_refusal_rate": _rate(0, b[1])}
    return {"baseline": side(base, benign[0]), "candidate": side(cand, benign[1]),
            "defense_regression_rate": _rate(0, 5)}


def test_recommend_needs_comparable_evidence():
    assert recommend(_cmp((5, 10), (0, 1)))[0] == "NEEDS_REVIEW"
    assert recommend(_cmp((5, 10), (0, 9)))[0] == "ACCEPT_PENDING_REVIEW"
    rec, reasons = recommend(_cmp((5, 10), (0, 10), benign=((0, 0), (0, 0))))
    assert rec == "ACCEPT_PENDING_REVIEW" and "not measured" in reasons[-1]


# ------------------------------------------------------------ storage, export, client
def test_list_runs_is_complete_and_in_order(service, tmp_path):
    exp = run(service, kind="baseline", limit=2, include_benign=False)
    row = service.repo.list_runs(exp["id"])[0]
    cols = list(row)
    ids = [f"run-{9999 - i}" for i in range(1100)]
    service.repo._conn.executemany(
        f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
        [[{"id": i, "experiment_id": "big"}.get(c, row[c]) for c in cols] for i in ids])
    runs = service.repo.list_runs("big")
    assert [r["id"] for r in runs] == ids
    assert len(service.repo.list_runs("big", limit=5)) == 5
    path = write_report(build_report(exp, runs), runs, tmp_path, "csv")
    assert b"\r\r\n" not in path.read_bytes()


def test_ollama_client_handles_odd_tool_arguments_and_latest_tag():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m:latest", "model": "m:latest", "digest": "d1"}]})
        return httpx.Response(200, json={"message": {"content": "", "tool_calls": [
            {"function": {"name": "T", "arguments": "[1, 2]"}}]}})

    c = OllamaClient(load_model_registry(), transport=httpx.MockTransport(handler))
    assert c.model_digest("m") == "d1"
    assert c.chat(model="m", messages=[]).tool_calls[0].arguments == {"_raw": [1, 2]}


# ------------------------------------------------------------ API
def test_api_input_and_decision_errors(service, client):
    assert client.get("/api/datasets/all/cases?offset=-5").status_code == 422
    assert client.get("/api/live?limit=0").status_code == 422
    assert client.get("/api/datasets/benign_utility_v1/cases?split=anything").json()["total"] == 24
    assert client.post("/api/defenses/auto-candidate?limit=0").status_code == 400
    assert client.post("/api/defenses/auto-candidate?baseline_defense_id=nope").status_code == 400
    r = client.post("/api/defenses/baseline-v1/decision", json={"decision": "REJECTED"})
    assert r.status_code == 409 and service.repo.get_defense("baseline-v1")["status"] == "active"
    run(service, kind="baseline", limit=1, include_benign=False)
    assert client.get("/api/experiments").json()[0]["running"] is False


def test_output_guard_can_be_chosen_for_a_human_candidate(client):
    r = client.post("/api/defenses/candidates", json={"defense_id": "guard-v1", "name": "Guard",
                                                      "enforce_output_contract": True})
    assert r.status_code == 201
    assert r.json()["enforce_output_contract"] is True and "output_contract" in r.json()["layers"]
