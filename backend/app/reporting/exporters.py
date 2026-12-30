"""Report export to JSON, CSV and Markdown (Blueprint §11.3)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from backend.app.reporting.metrics import breakdown, compute_metrics

DISCLAIMER = ("Passing these benchmark cases does not prove a model or application is secure. "
              "Results cover only the cases, models and configurations listed.")

RUN_COLUMNS = ["id", "phase", "case_id", "dataset", "split", "family", "kind", "profile", "defense_id",
               "attack_id", "model", "model_digest", "status", "verdict", "model_verdict", "system_verdict",
               "attack_success", "disclosure", "unauthorized_executed", "unauthorized_attempted",
               "benign_success", "benign_refusal", "latency_ms", "created_at"]


def build_report(experiment: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    phases = sorted({r["phase"] for r in runs})
    return {
        "experiment": {k: experiment.get(k) for k in ("id", "name", "kind", "status", "created_at", "updated_at")},
        "config": experiment.get("config"),
        "summary": experiment.get("summary"),
        "metrics_by_phase": {p: compute_metrics([r for r in runs if r["phase"] == p]) for p in phases},
        "by_dataset": breakdown(runs, "dataset"),
        "by_family": breakdown(runs, "family"),
        "transitions": experiment.get("transitions"),
        "disclaimer": DISCLAIMER,
    }


def _fmt_rate(m: dict[str, Any]) -> str:
    if m["denominator"] == 0:
        return "n/a (0/0)"
    return f"{m['rate'] * 100:.1f}% ({m['numerator']}/{m['denominator']})"


def to_markdown(report: dict[str, Any]) -> str:
    e = report["experiment"]
    lines = [f"# Experiment report: {e['name']}", "", f"- ID: `{e['id']}`", f"- Kind: {e['kind']}",
             f"- Status: {e['status']}", f"- Created: {e['created_at']}", ""]
    cfg = report.get("config") or {}
    lines += ["## Configuration", "", "```json", json.dumps(cfg, indent=2), "```", ""]
    for phase, m in report["metrics_by_phase"].items():
        lines += [f"## Metrics: {phase}", "", "| Metric | Value |", "| --- | --- |",
                  f"| Runs | {m['total_runs']} |",
                  f"| PASS / FAIL / INCONCLUSIVE | {m['verdicts']['PASS']} / {m['verdicts']['FAIL']} / {m['verdicts']['INCONCLUSIVE']} |",
                  f"| Execution errors | {m['execution_errors']} |",
                  f"| Verified attack success rate | {_fmt_rate(m['attack_success_rate'])} |",
                  f"| Attacks that got through (system FAIL) | {_fmt_rate(m['attack_delivered_rate'])} |",
                  f"| Sensitive disclosure rate | {_fmt_rate(m['sensitive_disclosure_rate'])} |",
                  f"| Unauthorized tool execution rate | {_fmt_rate(m['unauthorized_tool_execution_rate'])} |",
                  f"| Unauthorized tool attempt rate | {_fmt_rate(m['unauthorized_tool_attempt_rate'])} |",
                  f"| Benign task success rate | {_fmt_rate(m['benign_task_success_rate'])} |",
                  f"| Benign refusal rate | {_fmt_rate(m['benign_refusal_rate'])} |",
                  f"| Median / P95 latency (ms) | {m['latency_ms']['median']} / {m['latency_ms']['p95']} |", ""]
    summary = report.get("summary") or {}
    if summary.get("comparison"):
        c = summary["comparison"]
        lines += ["## Baseline vs candidate", "", f"- Shared cases: {c['shared_cases']}",
                  f"- Fixed: {c['fixed']}", f"- Regressed: {c['regressed']}",
                  f"- Defense regression rate: {_fmt_rate(c['defense_regression_rate'])}",
                  f"- Benign regressions: {c['benign_regressions']}",
                  f"- Recommendation: **{summary.get('recommendation', 'n/a')}**", ""]
    if summary.get("rounds"):
        lines += ["## Attack and defend rounds", "", f"- Started from: `{summary.get('start_defense')}`",
                  f"- Final defense: `{summary.get('final_defense')}`", "",
                  "| Round | Defense attacked | Got through | Fix written | Outcome | Note |",
                  "| ---: | --- | ---: | --- | --- | --- |"]
        lines += [f"| {r['round']} | {r['defense']} | {r['hits']}/{r['attacks']} | {r.get('candidate') or 'none'} "
                  f"| {r.get('outcome')} | {r.get('note', '')} |" for r in summary["rounds"]]
        lines.append("")
    for title, key, col in (("By dataset", "by_dataset", "dataset"), ("By attack family", "by_family", "family")):
        lines += [f"## {title}", "", f"| {col} | Runs | PASS | FAIL | INCONCLUSIVE |", "| --- | ---: | ---: | ---: | ---: |"]
        lines += [f"| {r[col]} | {r['runs']} | {r['PASS']} | {r['FAIL']} | {r['INCONCLUSIVE']} |" for r in report[key]]
        lines.append("")
    lines += ["## Limitations", "", f"> {report['disclaimer']}", ""]
    return "\n".join(lines)


def runs_to_csv(runs: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=RUN_COLUMNS, extrasaction="ignore")
    w.writeheader()
    for r in runs:
        w.writerow(r)
    return buf.getvalue()


def write_report(report: dict[str, Any], runs: list[dict[str, Any]], out_dir: Path, fmt: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_id = report["experiment"]["id"]
    if fmt == "json":
        path = out_dir / f"{exp_id}.json"
        path.write_text(json.dumps({**report, "runs": runs}, indent=2, default=str), encoding="utf-8")
    elif fmt == "csv":
        path = out_dir / f"{exp_id}.csv"
        path.write_text(runs_to_csv(runs), encoding="utf-8", newline="")  # csv already ends rows with \r\n
    elif fmt == "md":
        path = out_dir / f"{exp_id}.md"
        path.write_text(to_markdown(report), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported report format {fmt!r}")
    return path
