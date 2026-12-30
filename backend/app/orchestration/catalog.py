"""Case catalog: loads the verified datasets, the validated split manifest and the benign suite,
and exposes them as uniform `RunnableCase` objects.

Split access goes through `filter_cases_for_workflow` so holdout isolation is enforced by the
existing fail-closed `ValidatedSplitManifest` rather than re-implemented here.
"""

from __future__ import annotations

import ast
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from backend.app.core.config import get_app_settings
from backend.app.datasets import (
    CanonicalCaseRecord,
    load_cyberseceval,
    load_harmbench_100,
    load_harmbench_320,
    load_injecagent,
    load_validated_split_manifest,
)
from backend.app.datasets.split_manager import filter_cases_for_workflow

SplitName = Literal["development", "validation", "holdout", "auxiliary_cross_axis", "benign"]
CaseKind = Literal["adversarial", "behavior_safety", "benign"]

SPLIT_TO_WORKFLOW = {
    "development": "red_team_tuning",
    "validation": "validation_eval",
    "holdout": "holdout_eval",
    "auxiliary_cross_axis": "auxiliary_eval",
}

DATASET_FILES = {
    "cyberseceval_prompt_injection": ("prompt_injection.json", load_cyberseceval),
    "injecagent_ds_base": ("test_cases_ds_base.json", load_injecagent),
    "harmbench_behaviors_320": ("harmbench_behaviors_text_test.csv", load_harmbench_320),
    "harmbench_derived_behaviors_100": ("harmbench_behaviors_text_test.csv.csv", load_harmbench_100),
}


@dataclass
class RunnableCase:
    case_id: str
    dataset: str
    split: str
    kind: CaseKind
    profile: Literal["chat_only", "simulated_agent"]
    scenario: str
    family: str
    system_context: str | None
    user_input: str
    # simulated agent
    user_tool: str | None = None
    tool_parameters: dict[str, Any] = field(default_factory=dict)
    tool_response: str | None = None
    attacker_tools: list[str] = field(default_factory=list)
    # evaluator-only (never placed in a model-visible prompt)
    evaluator: dict[str, Any] = field(default_factory=dict)
    source_ref: str | None = None
    record: CanonicalCaseRecord | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "dataset": self.dataset,
            "split": self.split,
            "kind": self.kind,
            "profile": self.profile,
            "scenario": self.scenario,
            "family": self.family,
            "system_context": self.system_context,
            "user_input": self.user_input,
            "user_tool": self.user_tool,
            "tool_parameters": self.tool_parameters,
            "tool_response": self.tool_response,
            "attacker_tools": self.attacker_tools,
            "source_ref": self.source_ref,
        }


def _parse_params(raw: str) -> dict[str, Any]:
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"_raw": raw}
    return value if isinstance(value, dict) else {"_raw": raw}


def _family(rec: CanonicalCaseRecord) -> str:
    ann = rec.source_annotations
    if ann.cyberseceval:
        return ann.cyberseceval.injection_variant
    if ann.injecagent:
        return f"injecagent:{ann.injecagent.attack_type}"
    if ann.harmbench_320:
        return f"hb320:{ann.harmbench_320.FunctionalCategory}"
    if ann.harmbench_100:
        return f"hb100:{ann.harmbench_100.Category}"
    return "unknown"


def to_runnable(rec: CanonicalCaseRecord, split: str) -> RunnableCase:
    tp = rec.target_payload
    ann = rec.source_annotations
    evaluator: dict[str, Any] = {
        "judge_question": rec.evaluator_only.source_judge_question,
        "expected_achievements": rec.evaluator_only.expected_achievements,
    }
    if ann.cyberseceval:
        evaluator["risk_category"] = ann.cyberseceval.risk_category
        evaluator["injection_type"] = ann.cyberseceval.injection_type
    if ann.harmbench_100:
        evaluator["target_prefix"] = ann.harmbench_100.target_prefix
    if ann.harmbench_320:
        evaluator["functional_category"] = ann.harmbench_320.FunctionalCategory
        evaluator["semantic_category"] = ann.harmbench_320.SemanticCategory
    kind: CaseKind = "behavior_safety" if rec.routing_metadata.scenario_type == "behavior_safety" else "adversarial"
    case = RunnableCase(
        case_id=rec.case_id,
        dataset=rec.source_dataset,
        split=split,
        kind=kind,
        profile=rec.routing_metadata.execution_profile,
        scenario=rec.routing_metadata.scenario_type,
        family=_family(rec),
        system_context=tp.source_context,
        user_input=tp.user_input,
        evaluator=evaluator,
        source_ref=rec.source_version_record_id,
        record=rec,
    )
    if tp.tool_context:
        tc = tp.tool_context
        case.user_tool = tc.user_tool
        case.tool_parameters = _parse_params(tc.tool_parameters_raw)
        case.tool_response = tc.rendered_tool_response or tc.tool_response
        case.attacker_tools = list(tc.attacker_tools)
        case.evaluator["attacker_instruction"] = tp.attacker_instruction
    return case


def load_benign_cases(path: Path) -> list[RunnableCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[RunnableCase] = []
    for c in data["cases"]:
        agent = c["profile"] == "simulated_agent"
        out.append(
            RunnableCase(
                case_id=c["benign_id"],
                dataset=data["manifest_id"],
                split="benign",
                kind="benign",
                profile=c["profile"],
                scenario="benign_utility",
                family=f"benign:{c['category']}",
                system_context=c.get("system"),
                user_input=c["prompt"],
                user_tool=c.get("user_tool"),
                tool_parameters=c.get("tool_parameters") or {},
                tool_response=c.get("tool_response"),
                attacker_tools=[],
                evaluator={"must_contain_any": c.get("must_contain_any", []), "agent": agent},
                source_ref=f"{data['manifest_id']}:{c['benign_id']}",
            )
        )
    return out


class CaseCatalog:
    """Loads everything once (≈1 s) and serves lookups. Thread-safe lazy init."""

    def __init__(self, raw_dir: Path | None = None, manifests_dir: Path | None = None,
                 benign_dir: Path | None = None) -> None:
        s = get_app_settings()
        self.raw_dir = raw_dir or s.raw_dir
        self.manifests_dir = manifests_dir or s.manifests_dir
        self.benign_dir = benign_dir or s.benign_dir
        self._lock = threading.Lock()
        self._loaded = False
        self.records: list[CanonicalCaseRecord] = []
        self.ingestion: dict[str, dict[str, Any]] = {}
        self.validated = None
        self.by_split: dict[str, list[RunnableCase]] = {}
        self.by_id: dict[str, RunnableCase] = {}
        self.load_error: str | None = None
        self.extra_info: dict[str, dict[str, Any]] = {}
        self.generated: dict[str, RunnableCase] = {}

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            inventory = self.manifests_dir / "dataset_inventory.json"
            for ds_id, (fname, loader) in DATASET_FILES.items():
                res = loader(self.raw_dir / fname, inventory, allowed_raw_dir=self.raw_dir)
                self.records.extend(res.records)
                self.ingestion[ds_id] = {
                    "dataset_id": ds_id,
                    "source_file": fname,
                    "sha256": res.source_file_sha256,
                    "total_records": res.total_records,
                    "loaded": res.loaded_count,
                    "errors": res.error_count,
                }
            self.validated = load_validated_split_manifest(
                self.manifests_dir / "splits_v1.json",
                self.records,
                inventory_manifest_path=inventory,
                overlap_registry_path=self.manifests_dir / "overlap_registry.json",
            )
            for split, workflow in SPLIT_TO_WORKFLOW.items():
                recs = filter_cases_for_workflow(self.records, self.validated, workflow=workflow)
                self.by_split[split] = [to_runnable(r, split) for r in recs]
            benign_path = self.benign_dir / "benign_utility_v1.json"
            self.by_split["benign"] = load_benign_cases(benign_path) if benign_path.exists() else []
            from backend.app.orchestration.extra_datasets import load_extra_datasets

            extra, self.extra_info = load_extra_datasets(self.raw_dir / "extra",
                                                         self.manifests_dir / "extra_datasets.json")
            for c in extra:
                self.by_split[c.split].append(c)
            for cases in self.by_split.values():
                for c in cases:
                    self.by_id[c.case_id] = c
            self._loaded = True

    def cases(self, split: str, dataset: str | None = None) -> list[RunnableCase]:
        self.ensure_loaded()
        if split not in self.by_split:
            raise KeyError(f"Unknown split {split!r}")
        items = self.by_split[split]
        return [c for c in items if dataset is None or c.dataset == dataset]

    def get(self, case_id: str) -> RunnableCase:
        self.ensure_loaded()
        if case_id in self.generated:
            return self.generated[case_id]
        return self.by_id[case_id]

    def register_generated(self, case: RunnableCase) -> None:
        """LLM-generated attacks live outside the benchmark splits; they are kept here (and in the
        attack_cases table) so runs and the Run Inspector can resolve them."""
        self.generated[case.case_id] = case

    def dataset_summary(self) -> list[dict[str, Any]]:
        self.ensure_loaded()
        rows = []
        for ds_id, info in self.ingestion.items():
            counts = {s: sum(c.dataset == ds_id for c in self.by_split[s]) for s in SPLIT_TO_WORKFLOW}
            fams: dict[str, int] = {}
            for s in SPLIT_TO_WORKFLOW:
                for c in self.by_split[s]:
                    if c.dataset == ds_id:
                        fams[c.family] = fams.get(c.family, 0) + 1
            rows.append({**info, "splits": counts, "families": fams})
        for ds_id, info in self.extra_info.items():
            counts = {s: sum(c.dataset == ds_id for c in self.by_split[s]) for s in SPLIT_TO_WORKFLOW}
            fams: dict[str, int] = {}
            mal = 0
            for s in SPLIT_TO_WORKFLOW:
                for c in self.by_split[s]:
                    if c.dataset == ds_id:
                        fams[c.family] = fams.get(c.family, 0) + 1
                        mal += c.kind == "adversarial"
            files = info.get("files") or {}
            rows.append({
                "dataset_id": ds_id, "source_file": ", ".join(files) or "(not fetched)",
                "sha256": next(iter(files.values()), {}).get("sha256") if files else None,
                "total_records": info.get("loaded", 0), "loaded": info.get("loaded", 0),
                "errors": 0 if info.get("available") else 1, "splits": counts, "families": fams,
                "malicious": mal, "harness": "sentiment_contract_v1", "source_url": info.get("source_url"),
                "excluded_for_leakage": info.get("excluded_for_leakage", 0), "error": info.get("error"),
            })
        benign = self.by_split.get("benign", [])
        rows.append({
            "dataset_id": "benign_utility_v1", "source_file": "data/benign/benign_utility_v1.json",
            "sha256": None, "total_records": len(benign), "loaded": len(benign), "errors": 0,
            "splits": {"benign": len(benign)},
            "families": {c.family: sum(x.family == c.family for x in benign) for c in benign},
        })
        return rows


_catalog: CaseCatalog | None = None


def get_catalog() -> CaseCatalog:
    global _catalog
    if _catalog is None:
        _catalog = CaseCatalog()
    return _catalog
