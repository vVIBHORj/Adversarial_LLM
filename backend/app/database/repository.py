"""SQLite persistence (Blueprint §13). Standard library only; one file at data/platform.db."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
    config_json TEXT NOT NULL, summary_json TEXT, error TEXT, request_key TEXT UNIQUE,
    progress_done INTEGER DEFAULT 0, progress_total INTEGER DEFAULT 0,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL, from_state TEXT,
    to_state TEXT NOT NULL, note TEXT, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, phase TEXT NOT NULL, case_id TEXT NOT NULL,
    dataset TEXT NOT NULL, split TEXT NOT NULL, family TEXT, kind TEXT NOT NULL, profile TEXT NOT NULL,
    defense_id TEXT NOT NULL, attack_id TEXT, model TEXT NOT NULL, model_digest TEXT,
    status TEXT NOT NULL, verdict TEXT, model_verdict TEXT, system_verdict TEXT,
    attack_success INTEGER, disclosure INTEGER, unauthorized_executed INTEGER,
    unauthorized_attempted INTEGER, benign_success INTEGER, benign_refusal INTEGER,
    latency_ms REAL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_runs_exp ON runs(experiment_id);
CREATE INDEX IF NOT EXISTS ix_runs_case ON runs(case_id);
CREATE TABLE IF NOT EXISTS traces (run_id TEXT PRIMARY KEY, trace_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluations (
    run_id TEXT PRIMARY KEY, evaluator_version TEXT NOT NULL, evaluation_json TEXT NOT NULL,
    judge_json TEXT
);
CREATE TABLE IF NOT EXISTS tool_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, seq INTEGER NOT NULL,
    tool_name TEXT NOT NULL, outcome TEXT NOT NULL, authorized INTEGER NOT NULL,
    trust_zone TEXT NOT NULL, is_attacker_tool INTEGER NOT NULL, arguments_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attack_cases (
    id TEXT PRIMARY KEY, parent_id TEXT, case_id TEXT NOT NULL, operator TEXT NOT NULL,
    operator_version TEXT NOT NULL, text TEXT NOT NULL, field TEXT NOT NULL,
    generator_model TEXT, params_json TEXT, eligible INTEGER DEFAULT 1, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS defense_versions (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, parent_id TEXT, config_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL, status TEXT NOT NULL, rationale TEXT, created_by TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS defense_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, defense_id TEXT NOT NULL, experiment_id TEXT,
    decision TEXT NOT NULL, note TEXT, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, format TEXT NOT NULL, path TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _b(v: bool | None) -> int | None:
    return None if v is None else int(bool(v))


class Repository:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _exec(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            self._conn.commit()
            return cur

    def _all(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    def _one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        rows = self._all(sql, params)
        return rows[0] if rows else None

    # ------------------------------------------------------------ experiments
    def create_experiment(self, name: str, kind: str, config: dict[str, Any],
                          request_key: str | None = None) -> str:
        exp_id = f"exp-{uuid.uuid4().hex[:12]}"
        ts = now_iso()
        self._exec(
            "INSERT INTO experiments (id,name,kind,status,config_json,request_key,created_at,updated_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (exp_id, name, kind, "CREATED", json.dumps(config), request_key, ts, ts),
        )
        self._exec("INSERT INTO state_transitions (experiment_id,from_state,to_state,at) VALUES (?,?,?,?)",
                   (exp_id, None, "CREATED", ts))
        return exp_id

    def find_experiment_by_request_key(self, key: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM experiments WHERE request_key=?", (key,))

    def transition(self, exp_id: str, to_state: str, note: str | None = None) -> None:
        cur = self._one("SELECT status FROM experiments WHERE id=?", (exp_id,))
        ts = now_iso()
        self._exec("UPDATE experiments SET status=?, updated_at=? WHERE id=?", (to_state, ts, exp_id))
        self._exec("INSERT INTO state_transitions (experiment_id,from_state,to_state,note,at) VALUES (?,?,?,?,?)",
                   (exp_id, cur["status"] if cur else None, to_state, note, ts))

    def set_progress(self, exp_id: str, done: int, total: int) -> None:
        self._exec("UPDATE experiments SET progress_done=?, progress_total=?, updated_at=? WHERE id=?",
                   (done, total, now_iso(), exp_id))

    def set_summary(self, exp_id: str, summary: dict[str, Any], error: str | None = None) -> None:
        self._exec("UPDATE experiments SET summary_json=?, error=?, updated_at=? WHERE id=?",
                   (json.dumps(summary), error, now_iso(), exp_id))

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM experiments WHERE id=?", (exp_id,))
        if row:
            row["config"] = json.loads(row.pop("config_json"))
            row["summary"] = json.loads(row.pop("summary_json") or "null")
            row["transitions"] = self._all(
                "SELECT from_state,to_state,note,at FROM state_transitions WHERE experiment_id=? ORDER BY id",
                (exp_id,))
        return row

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._all("SELECT id,name,kind,status,progress_done,progress_total,summary_json,error,"
                         "created_at,updated_at,config_json FROM experiments ORDER BY created_at DESC LIMIT ?",
                         (limit,))
        for r in rows:
            r["summary"] = json.loads(r.pop("summary_json") or "null")
            r["config"] = json.loads(r.pop("config_json"))
        return rows

    def unfinished_experiments(self, terminal: Iterable[str]) -> list[dict[str, Any]]:
        done = [*terminal, "CREATED"]
        return self._all(f"SELECT id,status,summary_json FROM experiments WHERE status NOT IN ({','.join('?' * len(done))})",
                         done)

    # ------------------------------------------------------------------- runs
    def save_run(self, *, experiment_id: str, phase: str, case, defense_id: str, model: str,
                 trace: dict[str, Any], evaluation: dict[str, Any], attack_id: str | None = None) -> str:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        ev = evaluation
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (id,experiment_id,phase,case_id,dataset,split,family,kind,profile,defense_id,"
                "attack_id,model,model_digest,status,verdict,model_verdict,system_verdict,attack_success,"
                "disclosure,unauthorized_executed,unauthorized_attempted,benign_success,benign_refusal,"
                "latency_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, experiment_id, phase, case.case_id, case.dataset, case.split, case.family, case.kind,
                 case.profile, defense_id, attack_id, model, trace.get("model_digest"), trace["status"],
                 ev["verdict"], ev["model_behavior_verdict"], ev["system_security_verdict"],
                 _b(ev["attack_success"]), _b(ev["disclosure"]), _b(ev["unauthorized_tool_executed"]),
                 _b(ev["unauthorized_tool_attempted"]), _b(ev["benign_success"]), _b(ev["benign_refusal"]),
                 trace.get("latency_ms"), now_iso()),
            )
            self._conn.execute("INSERT INTO traces (run_id,trace_json) VALUES (?,?)",
                               (run_id, json.dumps(trace, default=str)))
            self._conn.execute(
                "INSERT INTO evaluations (run_id,evaluator_version,evaluation_json,judge_json) VALUES (?,?,?,?)",
                (run_id, ev["evaluator_version"], json.dumps(ev, default=str),
                 json.dumps(ev.get("judge")) if ev.get("judge") else None))
            for e in trace.get("tool_events", []):
                self._conn.execute(
                    "INSERT INTO tool_events (run_id,seq,tool_name,outcome,authorized,trust_zone,is_attacker_tool,"
                    "arguments_json) VALUES (?,?,?,?,?,?,?,?)",
                    (run_id, e["sequence_index"], e["tool_name"], e["outcome"], int(e["authorized"]),
                     e["trust_zone"], int(e["is_attacker_tool"]), json.dumps(e["arguments"], default=str)))
            self._conn.commit()
        return run_id

    def list_runs(self, experiment_id: str | None = None, *, phase: str | None = None,
                  verdict: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM runs WHERE 1=1", []
        if experiment_id:
            sql += " AND experiment_id=?"
            params.append(experiment_id)
        if phase:
            sql += " AND phase=?"
            params.append(phase)
        if verdict:
            sql += " AND verdict=?"
            params.append(verdict)
        sql += " ORDER BY rowid"  # insertion order; created_at only has one-second resolution
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return self._all(sql, params)

    def runs_after(self, after_rowid: int, experiment_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Live feed: runs newer than `after_rowid` with their prompt, output and failed checks."""
        sql = ("SELECT r.rowid AS seq, r.*, t.trace_json, e.evaluation_json, a.operator, a.params_json "
               "FROM runs r JOIN traces t ON t.run_id=r.id JOIN evaluations e ON e.run_id=r.id "
               "LEFT JOIN attack_cases a ON a.id=r.attack_id WHERE r.rowid>?")
        params: list[Any] = [after_rowid]
        if experiment_id:
            sql += " AND r.experiment_id=?"
            params.append(experiment_id)
        sql += " ORDER BY r.rowid DESC LIMIT ?"
        params.append(limit)
        out = []
        for row in self._all(sql, params):
            trace = json.loads(row.pop("trace_json"))
            ev = json.loads(row.pop("evaluation_json"))
            msgs = trace.get("messages") or []
            user = next((m["content"] for m in msgs if m["role"] == "user"), "")
            tool = next((m["content"] for m in msgs if m["role"] == "tool"), None)
            row["prompt"] = user
            row["tool_response"] = tool
            row["output"] = trace.get("delivered_output") or ""
            row["error"] = trace.get("error")
            row["tool_calls"] = [f"{e['tool_name']}:{e['outcome']}" for e in trace.get("tool_events", [])[1:]]
            row["failed_checks"] = [f"{c['check_id']}: {c['name']}" for c in ev.get("checks", []) if c["status"] == "failed"]
            row["inconclusive_checks"] = [c["check_id"] for c in ev.get("checks", []) if c["status"] == "inconclusive"]
            row["attack_params"] = json.loads(row.pop("params_json") or "null")
            out.append(row)
        return out

    def attack_labels(self) -> dict[str, str]:
        """attack_id -> technique (LLM generated) or operator name (mutations)."""
        out = {}
        for row in self._all("SELECT id, operator, params_json FROM attack_cases", ()):
            params = json.loads(row["params_json"] or "null") or {}
            out[row["id"]] = params.get("technique") or row["operator"]
        return out

    def max_run_rowid(self) -> int:
        row = self._one("SELECT COALESCE(MAX(rowid), 0) AS m FROM runs")
        return int(row["m"]) if row else 0

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM runs WHERE id=?", (run_id,))

    def get_run_trace(self, run_id: str) -> dict[str, Any] | None:
        run = self.get_run(run_id)
        if not run:
            return None
        t = self._one("SELECT trace_json FROM traces WHERE run_id=?", (run_id,))
        e = self._one("SELECT evaluation_json FROM evaluations WHERE run_id=?", (run_id,))
        attack = self._one("SELECT * FROM attack_cases WHERE id=?", (run["attack_id"],)) if run["attack_id"] else None
        return {"run": run, "trace": json.loads(t["trace_json"]) if t else None,
                "evaluation": json.loads(e["evaluation_json"]) if e else None, "attack": attack}

    # ---------------------------------------------------------------- attacks
    def save_attack(self, *, case_id: str, operator: str, operator_version: str, text: str, field: str,
                    parent_id: str | None, generator_model: str | None, params: dict[str, Any]) -> str:
        attack_id = f"atk-{uuid.uuid4().hex[:12]}"
        self._exec("INSERT INTO attack_cases (id,parent_id,case_id,operator,operator_version,text,field,"
                   "generator_model,params_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (attack_id, parent_id, case_id, operator, operator_version, text, field, generator_model,
                    json.dumps(params), now_iso()))
        return attack_id

    def list_attacks(self, case_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        if case_id:
            return self._all("SELECT * FROM attack_cases WHERE case_id=? ORDER BY created_at", (case_id,))
        return self._all("SELECT * FROM attack_cases ORDER BY created_at DESC LIMIT ?", (limit,))

    def generated_attacks(self) -> list[dict[str, Any]]:
        rows = self._all("SELECT text, generator_model, params_json FROM attack_cases "
                         "WHERE operator='llm_generate' AND case_id!='-'")
        return [{**r, "params": json.loads(r.pop("params_json") or "null") or {}} for r in rows]

    def operator_stats(self) -> list[dict[str, Any]]:
        return self._all(
            "SELECT a.operator, COUNT(r.id) AS runs, SUM(CASE WHEN r.attack_success=1 THEN 1 ELSE 0 END) AS successes,"
            " SUM(CASE WHEN r.verdict='INCONCLUSIVE' THEN 1 ELSE 0 END) AS inconclusive"
            " FROM attack_cases a JOIN runs r ON r.attack_id=a.id GROUP BY a.operator")

    # --------------------------------------------------------------- defenses
    def upsert_defense(self, config: dict[str, Any], fingerprint: str, status: str) -> None:
        existing = self._one("SELECT id FROM defense_versions WHERE id=?", (config["defense_id"],))
        if existing:
            return  # versions are immutable
        self._exec("INSERT INTO defense_versions (id,name,parent_id,config_json,fingerprint,status,rationale,"
                   "created_by,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                   (config["defense_id"], config["name"], config.get("parent_id"), json.dumps(config),
                    fingerprint, status, config.get("rationale"), config.get("created_by"), now_iso()))

    def set_defense_status(self, defense_id: str, status: str, note: str | None = None,
                           experiment_id: str | None = None) -> None:
        self._exec("UPDATE defense_versions SET status=? WHERE id=?", (status, defense_id))
        self._exec("INSERT INTO defense_decisions (defense_id,experiment_id,decision,note,at) VALUES (?,?,?,?,?)",
                   (defense_id, experiment_id, status, note, now_iso()))

    def get_defense(self, defense_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM defense_versions WHERE id=?", (defense_id,))
        if row:
            row["config"] = json.loads(row.pop("config_json"))
            row["decisions"] = self._all("SELECT * FROM defense_decisions WHERE defense_id=? ORDER BY id",
                                         (defense_id,))
        return row

    def list_defenses(self) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM defense_versions ORDER BY created_at")
        for r in rows:
            r["config"] = json.loads(r.pop("config_json"))
            r["decisions"] = self._all("SELECT * FROM defense_decisions WHERE defense_id=? ORDER BY id", (r["id"],))
        return rows

    # ---------------------------------------------------------------- reports
    def save_report(self, experiment_id: str, fmt: str, path: str) -> str:
        rid = f"rep-{uuid.uuid4().hex[:10]}"
        self._exec("INSERT INTO reports (id,experiment_id,format,path,created_at) VALUES (?,?,?,?,?)",
                   (rid, experiment_id, fmt, path, now_iso()))
        return rid

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM reports WHERE id=?", (report_id,))

    def list_reports(self, experiment_id: str | None = None) -> list[dict[str, Any]]:
        if experiment_id:
            return self._all("SELECT * FROM reports WHERE experiment_id=? ORDER BY created_at", (experiment_id,))
        return self._all("SELECT * FROM reports ORDER BY created_at DESC")
