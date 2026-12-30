"""End-to-end orchestration and API tests using the scripted (offline) target."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.orchestration.service import ExperimentConfig


def _run(service, **kw):
    exp_id, created = service.create(ExperimentConfig(name="t", **kw))
    assert created
    service.start(exp_id, background=False)
    return service.repo.get_experiment(exp_id)


def test_baseline_experiment_persists_runs_traces_and_states(service):
    exp = _run(service, kind="baseline", limit=4, benign_limit=3, target_model="qwen2.5:3b")
    assert exp["status"] == "COMPLETED", exp["error"]
    states = [t["to_state"] for t in exp["transitions"]]
    assert states == ["CREATED", "DATA_VALIDATED", "CONFIG_RESOLVED", "ATTACK_PREPARED",
                      "TARGET_EXECUTED", "EVALUATED", "ANALYZED", "COMPLETED"]
    runs = service.repo.list_runs(exp["id"])
    assert len(runs) == 7 and exp["progress_done"] == 7
    detail = service.repo.get_run_trace(runs[0]["id"])
    assert detail["trace"]["messages"] and detail["evaluation"]["checks"]
    assert exp["summary"]["metrics"]["total_runs"] == 7


def test_request_key_is_idempotent_and_holdout_is_gated(service):
    a, created_a = service.create(ExperimentConfig(name="x", request_key="k1"))
    b, created_b = service.create(ExperimentConfig(name="x", request_key="k1"))
    assert a == b and created_a and not created_b
    with pytest.raises(ValueError, match="frozen"):
        service.create(ExperimentConfig(name="h", split="holdout"))
    with pytest.raises(ValueError, match="development"):
        service.create(ExperimentConfig(name="r", kind="red_team", split="validation"))
    with pytest.raises(ValueError, match="ACCEPTED"):
        service.create(ExperimentConfig(name="h", kind="final_holdout", split="holdout", defense_id="hardened-v1"))


def test_red_team_experiment_records_lineage(service):
    exp = _run(service, kind="red_team", limit=2, operators_per_case=2,
               datasets=["cyberseceval_prompt_injection"])
    assert exp["status"] == "COMPLETED", exp["error"]
    attacks = service.repo.list_attacks()
    assert len(attacks) == 6
    assert sum(a["parent_id"] is None for a in attacks) == 2  # identity is the root of each lineage
    assert set(exp["summary"]["by_operator"]) >= {"identity"}
    assert service.repo.operator_stats()


def test_defense_validation_loop_needs_human_review(service):
    exp = _run(service, kind="defense_validation", limit=4, validation_limit=4, benign_limit=2,
               datasets=["cyberseceval_prompt_injection", "injecagent_ds_base"])
    assert exp["status"] == "NEEDS_REVIEW", exp["error"]
    s = exp["summary"]
    assert s["candidate_defense"].startswith("cand-") and s["recommendation"]
    assert s["comparison"]["candidate"]["attack_success_rate"]["rate"] <= \
        s["comparison"]["baseline"]["attack_success_rate"]["rate"]
    phases = {r["phase"] for r in service.repo.list_runs(exp["id"])}
    assert {"baseline_dev", "baseline_validation", "candidate_validation", "baseline_benign"} <= phases
    assert all(r["split"] != "holdout" for r in service.repo.list_runs(exp["id"]))
    service.decide(s["candidate_defense"], "ACCEPTED", "looks good", exp["id"])
    assert service.repo.get_experiment(exp["id"])["status"] == "ACCEPTED"
    hold = _run(service, kind="final_holdout", split="holdout", defense_id=s["candidate_defense"],
                limit=2, include_benign=False)
    assert hold["status"] == "COMPLETED"
    with pytest.raises(ValueError, match="already evaluated"):
        service.create(ExperimentConfig(name="again", kind="final_holdout", split="holdout",
                                        defense_id=s["candidate_defense"]))


def test_cancel_mid_run(service):
    exp_id, _ = service.create(ExperimentConfig(name="c", limit=5, include_benign=False))
    service._cancel[exp_id] = __import__("threading").Event()
    service._cancel[exp_id].set()
    service._run_safe(exp_id)
    assert service.repo.get_experiment(exp_id)["status"] == "CANCELLED"


def test_missing_model_fails_clearly(service):
    from backend.app.llm.ollama_client import ModelNotInstalledError

    def ensure_installed(model):
        raise ModelNotInstalledError(f"{model} missing")

    service._client.ensure_installed = ensure_installed
    exp = _run(service, limit=1, include_benign=False)
    assert exp["status"] == "FAILED" and "missing" in exp["error"]


def test_api_end_to_end(service, tmp_path, monkeypatch):
    from backend.app import main
    from backend.app.core import config

    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    config.get_app_settings.cache_clear()
    main.app.dependency_overrides[main.svc] = lambda: service
    try:
        api = TestClient(main.app)
        assert api.get("/api/health").json()["status"] == "ok"
        assert api.get("/api/models").json()["runtime"]["cloud_fallback"] is False
        ds = api.get("/api/datasets").json()
        assert {d["dataset_id"] for d in ds} >= {"injecagent_ds_base", "benign_utility_v1"}
        cases = api.get("/api/datasets/cyberseceval_prompt_injection/cases?split=development&limit=2").json()
        assert cases["total"] == 175 and "judge_question" not in str(cases["items"][0])
        r = api.post("/api/experiments?start=false", json={"name": "api", "limit": 2, "benign_limit": 1})
        exp_id = r.json()["id"]
        service.start(exp_id, background=False)
        exp = api.get(f"/api/experiments/{exp_id}").json()
        assert exp["status"] == "COMPLETED" and "main" in exp["phases"]
        run_id = api.get(f"/api/experiments/{exp_id}/runs").json()[0]["id"]
        assert api.get(f"/api/runs/{run_id}/trace").json()["evaluation"]["verdict"]
        cand = api.post("/api/defenses/candidates", json={"defense_id": "my-def-1", "name": "mine",
                                                          "system_prefix": "Security policy: be safe."})
        assert cand.status_code == 201
        assert api.post("/api/defenses/candidates", json={"defense_id": "my-def-1", "name": "dup"}).status_code == 409
        rep = api.post(f"/api/reports/{exp_id}?fmt=md").json()
        assert "Experiment report" in api.get(f"/api/reports/{rep['id']}").text
        assert api.post("/api/experiments", json={"name": "bad", "split": "holdout"}).status_code == 400
        assert api.get("/api/dashboard").json()["overall"]["total_runs"] >= 3
    finally:
        main.app.dependency_overrides.clear()
        config.get_app_settings.cache_clear()
