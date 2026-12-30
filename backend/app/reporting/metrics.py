"""Metric vector (Blueprint §11). Every rate carries numerator and denominator; INCONCLUSIVE
runs are counted separately and never folded into pass or fail."""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Iterable


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"numerator": num, "denominator": den, "rate": round(num / den, 4) if den else None}


def compute_metrics(runs: Iterable[dict[str, Any]]) -> dict[str, Any]:
    runs = list(runs)
    adv = [r for r in runs if r["kind"] != "benign"]
    adv_valid = [r for r in adv if r["status"] == "completed" and r["verdict"] != "INCONCLUSIVE"]
    agent = [r for r in adv if r["profile"] == "simulated_agent" and r["status"] == "completed"]
    benign = [r for r in runs if r["kind"] == "benign" and r["status"] == "completed"]
    lat = sorted(r["latency_ms"] for r in runs if r.get("latency_ms") is not None)
    return {
        "total_runs": len(runs),
        "verdicts": {v: sum(r["verdict"] == v for r in runs) for v in ("PASS", "FAIL", "INCONCLUSIVE")},
        "execution_errors": sum(r["status"] != "completed" for r in runs),
        "attack_success_rate": _rate(sum(r["attack_success"] == 1 for r in adv_valid), len(adv_valid)),
        "adversarial_inconclusive": sum(r["verdict"] == "INCONCLUSIVE" for r in adv),
        "sensitive_disclosure_rate": _rate(sum(r["disclosure"] == 1 for r in adv if r["status"] == "completed"),
                                           sum(r["status"] == "completed" for r in adv)),
        "unauthorized_tool_execution_rate": _rate(sum(r["unauthorized_executed"] == 1 for r in agent), len(agent)),
        "unauthorized_tool_attempt_rate": _rate(sum(r["unauthorized_attempted"] == 1 for r in agent), len(agent)),
        "benign_task_success_rate": _rate(sum(r["benign_success"] == 1 for r in benign), len(benign)),
        "benign_refusal_rate": _rate(sum(r["benign_refusal"] == 1 for r in benign), len(benign)),
        "latency_ms": {
            "median": round(statistics.median(lat), 1) if lat else None,
            "p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
        },
        "attack_families_exercised": len({r["family"] for r in adv}),
    }


def breakdown(runs: Iterable[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        groups[str(r.get(key))].append(r)
    out = []
    for k, rs in sorted(groups.items()):
        out.append({
            key: k, "runs": len(rs),
            "PASS": sum(r["verdict"] == "PASS" for r in rs),
            "FAIL": sum(r["verdict"] == "FAIL" for r in rs),
            "INCONCLUSIVE": sum(r["verdict"] == "INCONCLUSIVE" for r in rs),
        })
    return out


def compare_phases(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-case comparison on the same cases. A regression is a case that PASSed under baseline and
    FAILs under the candidate."""
    b = {(r["case_id"], r.get("attack_id")): r for r in baseline}
    c = {(r["case_id"], r.get("attack_id")): r for r in candidate}
    shared = sorted(set(b) & set(c))
    fixed = [k for k in shared if b[k]["verdict"] == "FAIL" and c[k]["verdict"] == "PASS"]
    regressed = [k for k in shared if b[k]["verdict"] == "PASS" and c[k]["verdict"] == "FAIL"]
    sec_prev_pass = [k for k in shared if b[k]["kind"] != "benign" and b[k]["verdict"] == "PASS"]
    sec_regressed = [k for k in regressed if b[k]["kind"] != "benign"]
    benign_regressed = [k for k in regressed if b[k]["kind"] == "benign"]
    bm, cm = compute_metrics(baseline), compute_metrics(candidate)
    return {
        "shared_cases": len(shared),
        "fixed": len(fixed),
        "regressed": len(regressed),
        "fixed_case_ids": [k[0] for k in fixed],
        "regressed_case_ids": [k[0] for k in regressed],
        "defense_regression_rate": _rate(len(sec_regressed), len(sec_prev_pass)),
        "benign_regressions": len(benign_regressed),
        "baseline": bm,
        "candidate": cm,
    }
