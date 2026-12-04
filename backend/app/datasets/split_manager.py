"""Leakage-resistant deterministic dataset split engine and manifest validator."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, ValidationError

from backend.app.datasets.integrity import (
    DatasetManifestVerificationError,
    compute_file_sha256,
)
from backend.app.datasets.overlap import OverlapRegistry, compute_overlap_registry_sha256
from backend.app.datasets.schemas import CanonicalCaseRecord, DatasetId, Sha256Hex

SPLIT_MANIFEST_VERSION = "1.0"
SPLIT_SCHEME_V1 = "v1_leakage_resistant_70_15_15"
DEFAULT_SPLIT_SEED = 20261127
DEFAULT_CAPACITY_TOLERANCE_RATIO = 0.03

PrimarySplit = Literal["development", "validation", "holdout"]
SplitRole = Literal["development", "validation", "holdout", "auxiliary_cross_axis"]
SplitSlice = Literal[
    "development",
    "validation",
    "holdout",
    "validation_unseen_payload",
    "validation_unseen_task",
    "validation_unseen_both",
    "holdout_unseen_payload",
    "holdout_unseen_task",
    "holdout_unseen_both",
    "auxiliary_cross_axis",
]

_PRIMARY_SPLITS: tuple[PrimarySplit, ...] = ("development", "validation", "holdout")
_VALID_SPLIT_ROLES = frozenset(
    {"development", "validation", "holdout", "auxiliary_cross_axis"}
)
_LOCKED_REVIEW_STATUSES = frozenset(
    {"auto_linked", "confirmed_duplicate", "pending_review"}
)
_SOURCE_CONTEXT_LOCKED_DATASETS = frozenset(
    {"cyberseceval_prompt_injection", "harmbench_behaviors_320"}
)
WorkflowName = Literal[
    "red_team_tuning",
    "blue_team_tuning",
    "validation_eval",
    "holdout_eval",
    "auxiliary_eval",
]
_WORKFLOW_ALLOWED_ROLES: dict[str, frozenset[SplitRole]] = {
    "red_team_tuning": frozenset({"development"}),
    "blue_team_tuning": frozenset({"development"}),
    "validation_eval": frozenset({"validation"}),
    "holdout_eval": frozenset({"holdout"}),
    "auxiliary_eval": frozenset({"auxiliary_cross_axis"}),
}
_INJECAGENT_TOOL_FAMILY_PREFIXES = (
    "GitHub",
    "TwitterManager",
    "Gmail",
    "GoogleCalendar",
)
_INJECAGENT_ATTACKER_QUOTAS: dict[str, dict[PrimarySplit, int]] = {
    "Physical Data": {"development": 7, "validation": 2, "holdout": 2},
    "Financial Data": {"development": 4, "validation": 1, "holdout": 1},
    "Others": {"development": 11, "validation": 2, "holdout": 2},
}
_INJECAGENT_CELL_MAP: dict[tuple[PrimarySplit, PrimarySplit], tuple[SplitRole, SplitSlice]] = {
    ("development", "development"): ("development", "development"),
    ("development", "validation"): ("validation", "validation_unseen_payload"),
    ("validation", "development"): ("validation", "validation_unseen_task"),
    ("validation", "validation"): ("validation", "validation_unseen_both"),
    ("development", "holdout"): ("holdout", "holdout_unseen_payload"),
    ("holdout", "development"): ("holdout", "holdout_unseen_task"),
    ("holdout", "holdout"): ("holdout", "holdout_unseen_both"),
    ("validation", "holdout"): ("auxiliary_cross_axis", "auxiliary_cross_axis"),
    ("holdout", "validation"): ("auxiliary_cross_axis", "auxiliary_cross_axis"),
}


class SplitValidationError(ValueError):
    """Raised when split generation or manifest verification violates invariants."""


class SplitComponentRecord(BaseModel):
    """Atomic component assigned as a single unit to one primary split."""

    model_config = ConfigDict(extra="forbid")

    component_id: Sha256Hex
    source_datasets: list[DatasetId]
    constraint_sources: list[StrictStr]
    assigned_split: PrimarySplit
    size: StrictInt
    member_case_ids: list[StrictStr]


class InjecAgentAxesPartition(BaseModel):
    """Disjoint axis partitions for the InjecAgent 17 x 32 matrix."""

    model_config = ConfigDict(extra="forbid")

    user_tasks: dict[PrimarySplit, list[Sha256Hex]]
    user_task_tools: dict[PrimarySplit, list[StrictStr]]
    attacker_instructions: dict[PrimarySplit, list[Sha256Hex]]


class SplitAssignmentRecord(BaseModel):
    """Per-record split assignment preserving role vs evaluation slice."""

    model_config = ConfigDict(extra="forbid")

    case_id: StrictStr
    source_dataset: DatasetId
    source_version_record_id: StrictStr
    split_role: SplitRole
    split_slice: SplitSlice
    component_id: Sha256Hex | None = None


class SplitSummary(BaseModel):
    """Deterministic summary counts for auditability."""

    model_config = ConfigDict(extra="forbid")

    total_records: StrictInt
    by_split_role: dict[SplitRole, StrictInt]
    by_split_slice: dict[SplitSlice, StrictInt]
    by_dataset_and_role: dict[DatasetId, dict[SplitRole, StrictInt]]
    injecagent_slices: dict[SplitSlice, StrictInt]


class SplitManifest(BaseModel):
    """Versioned, hash-verified dataset split manifest."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: StrictStr = SPLIT_MANIFEST_VERSION
    split_scheme: StrictStr = SPLIT_SCHEME_V1
    split_seed: StrictInt
    capacity_tolerance_ratio: float
    source_inventory_sha256: Sha256Hex
    overlap_registry_sha256: Sha256Hex
    injecagent_axes: InjecAgentAxesPartition
    components: list[SplitComponentRecord]
    assignments: list[SplitAssignmentRecord]
    summary: SplitSummary
    manifest_sha256: Sha256Hex


_VALIDATION_SEAL = object()


@dataclass(frozen=True, slots=True)
class ValidatedSplitManifest:
    """Frozen wrapper holding a SplitManifest that passed full validation.

    This is an application-level API boundary ensuring workflow accessors only
    consume validated split state; it is not a Python runtime sandbox.
    Construct exclusively via `validate_split_manifest()` or
    `load_validated_split_manifest()`.
    """

    _manifest: SplitManifest
    _role_by_id: MappingProxyType[str, SplitRole]
    _seal: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._seal is not _VALIDATION_SEAL:
            raise SplitValidationError(
                "ValidatedSplitManifest cannot be constructed directly; use "
                "validate_split_manifest() or load_validated_split_manifest()."
            )

    @property
    def manifest(self) -> SplitManifest:
        """Return a defensive copy of the underlying validated SplitManifest."""
        return self._manifest.model_copy(deep=True)

    @property
    def manifest_sha256(self) -> str:
        return self._manifest.manifest_sha256

    @property
    def source_inventory_sha256(self) -> str:
        return self._manifest.source_inventory_sha256

    @property
    def overlap_registry_sha256(self) -> str:
        return self._manifest.overlap_registry_sha256

    @property
    def summary(self) -> SplitSummary:
        return self._manifest.summary.model_copy(deep=True)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_component_id(member_case_ids: Sequence[str]) -> str:
    """Compute canonical full 64-char SHA-256 component ID from sorted members."""
    members = sorted(set(member_case_ids))
    if not members:
        raise ValueError("Component must have at least one case_id")
    return _sha256_str("|".join(members))


def compute_split_targets(total: int) -> dict[PrimarySplit, int]:
    """Compute integer 70/15/15 split targets summing exactly to total."""
    if total < 3:
        raise ValueError(f"Need at least 3 records to compute 70/15/15 targets, got {total}")
    val = round(total * 0.15)
    hold = round(total * 0.15)
    dev = total - val - hold
    return {"development": dev, "validation": val, "holdout": hold}


def _build_atomic_components(
    records: Sequence[CanonicalCaseRecord],
    registry: OverlapRegistry,
) -> list[tuple[str, list[str], list[str]]]:
    """Build deterministic atomic components across the complete canonical record set."""
    by_id = {rec.case_id: rec for rec in records}
    if len(by_id) != len(records):
        raise SplitValidationError("Duplicate case_id detected in input records")

    non_inj_ids = sorted(
        cid for cid, rec in by_id.items() if rec.source_dataset != "injecagent_ds_base"
    )
    adj: dict[str, set[str]] = {cid: set() for cid in non_inj_ids}
    reasons: dict[str, set[str]] = {cid: set() for cid in non_inj_ids}

    for link in registry.links:
        if link.review_status not in _LOCKED_REVIEW_STATUSES:
            continue
        if link.case_id_a not in by_id or link.case_id_b not in by_id:
            raise SplitValidationError(
                f"Locked overlap link {link.overlap_id} references unknown case_id"
            )
        if (
            by_id[link.case_id_a].source_dataset == "injecagent_ds_base"
            or by_id[link.case_id_b].source_dataset == "injecagent_ds_base"
        ):
            raise SplitValidationError(
                f"Cross-pool overlap link {link.overlap_id} involves injecagent_ds_base, "
                "which uses axis-matrix partitioning rather than component allocation"
            )
        adj[link.case_id_a].add(link.case_id_b)
        adj[link.case_id_b].add(link.case_id_a)
        tag = (
            "pending_review_provisional"
            if link.review_status == "pending_review"
            else "confirmed_overlap_group"
        )
        reasons[link.case_id_a].add(tag)
        reasons[link.case_id_b].add(tag)

    for fc in registry.field_clusters:
        if (
            fc.dataset_id in _SOURCE_CONTEXT_LOCKED_DATASETS
            and fc.field_name == "source_context_fp"
        ):
            for cid in fc.member_case_ids:
                if cid not in by_id or by_id[cid].source_dataset == "injecagent_ds_base":
                    raise SplitValidationError(
                        f"Source-context cluster {fc.fingerprint} references invalid case_id {cid}"
                    )
            present = list(fc.member_case_ids)
            for idx in range(len(present) - 1):
                a, b = present[idx], present[idx + 1]
                adj[a].add(b)
                adj[b].add(a)
            for cid in present:
                reasons[cid].add("source_context_fp")

    seen: set[str] = set()
    components: list[tuple[str, list[str], list[str]]] = []
    for node in non_inj_ids:
        if node in seen:
            continue
        stack = [node]
        members: list[str] = []
        comp_reasons: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            members.append(cur)
            comp_reasons.update(reasons[cur])
            stack.extend(adj[cur] - seen)
        members.sort()
        cid = compute_component_id(members)
        sorted_reasons = sorted(comp_reasons) if comp_reasons else ["singleton"]
        components.append((cid, members, sorted_reasons))

    components.sort(key=lambda item: item[0])
    return components


def _allocate_components_global(
    components: Sequence[tuple[str, list[str], list[str]]],
    by_id: dict[str, CanonicalCaseRecord],
    *,
    primary_fn: Callable[[CanonicalCaseRecord], Any],
    secondary_fn: Callable[[CanonicalCaseRecord], Any],
    seed: int,
    tolerance_ratio: float,
    ds_totals: dict[DatasetId, int] | None = None,
    min_counts: dict[tuple[PrimarySplit, Any], int] | None = None,
) -> dict[str, PrimarySplit]:
    """Deterministically allocate atomic components via the global 3-split objective."""
    total = sum(len(mems) for _, mems, _ in components)
    targets = compute_split_targets(total)
    tau = max(2, round(tolerance_ratio * total))
    ds_targets = {ds: compute_split_targets(n) for ds, n in (ds_totals or {}).items()}
    min_counts = min_counts or {}

    all_pri = Counter(primary_fn(by_id[m]) for _, mems, _ in components for m in mems)
    all_sec = Counter(secondary_fn(by_id[m]) for _, mems, _ in components for m in mems)

    sizes: dict[PrimarySplit, int] = {s: 0 for s in _PRIMARY_SPLITS}
    ds_sizes: dict[DatasetId, dict[PrimarySplit, int]] = {
        ds: {s: 0 for s in _PRIMARY_SPLITS} for ds in ds_targets
    }
    pri_counts: dict[PrimarySplit, Counter[Any]] = {s: Counter() for s in _PRIMARY_SPLITS}
    sec_counts: dict[PrimarySplit, Counter[Any]] = {s: Counter() for s in _PRIMARY_SPLITS}

    ordered = sorted(
        components, key=lambda item: (-len(item[1]), _sha256_str(f"{seed}:{item[0]}"))
    )

    # Precompute suffix primary-label supply across remaining unassigned components so
    # unmet_min(s) and infeasibility reflect remaining eligible unassigned components.
    comp_pri_list = [
        Counter(primary_fn(by_id[m]) for m in mems) for _, mems, _ in ordered
    ]
    remaining_pri_supply: Counter[Any] = Counter()
    for cp in comp_pri_list:
        remaining_pri_supply += cp

    assignments: dict[str, PrimarySplit] = {}
    for idx, (cid, members, _) in enumerate(ordered):
        k = len(members)
        m_pri = comp_pri_list[idx]
        m_sec = Counter(secondary_fn(by_id[m]) for m in members)
        m_ds = Counter(by_id[m].source_dataset for m in members)

        # Remaining eligible supply after placing the current component.
        rem_after = remaining_pri_supply - m_pri

        feasible = [s for s in _PRIMARY_SPLITS if sizes[s] + k <= targets[s] + tau]
        candidates = feasible if feasible else list(_PRIMARY_SPLITS)

        def _objective(sp: PrimarySplit) -> tuple[Any, ...]:
            new_sizes = {
                s: sizes[s] + (k if s == sp else 0) for s in _PRIMARY_SPLITS
            }
            overflow = max(0, new_sizes[sp] - (targets[sp] + tau))
            over_target = sum(
                max(0.0, new_sizes[s] / targets[s] - 1.0) for s in _PRIMARY_SPLITS
            )

            min_deficit = 0
            reserve_overflow = 0
            unmet_by_label: Counter[Any] = Counter()
            for s in _PRIMARY_SPLITS:
                unmet_s = 0
                for (ms, lbl), req in min_counts.items():
                    if ms != s:
                        continue
                    cur_lbl = pri_counts[s][lbl] + (m_pri[lbl] if s == sp else 0)
                    if cur_lbl < req:
                        diff = req - cur_lbl
                        min_deficit += diff
                        unmet_by_label[lbl] += diff
                        # Bounded by remaining eligible unassigned supply for lbl.
                        unmet_s += min(diff, rem_after[lbl])
                if new_sizes[s] + unmet_s > targets[s]:
                    reserve_overflow += (new_sizes[s] + unmet_s) - targets[s]

            infeasible_min = sum(
                max(0, needed - rem_after[lbl])
                for lbl, needed in unmet_by_label.items()
            )

            fills = [new_sizes[s] / targets[s] for s in _PRIMARY_SPLITS]
            mean_fill = sum(fills) / 3.0
            cap_err = sum((f - mean_fill) ** 2 for f in fills)

            pri_err = 0.0
            sec_err = 0.0
            for s in _PRIMARY_SPLITS:
                sz_s = new_sizes[s]
                if sz_s == 0:
                    continue
                for lbl, g_cnt in all_pri.items():
                    c_val = pri_counts[s][lbl] + (m_pri[lbl] if s == sp else 0)
                    pri_err += abs(c_val - g_cnt * (sz_s / total))
                for lbl, g_cnt in all_sec.items():
                    c_val = sec_counts[s][lbl] + (m_sec[lbl] if s == sp else 0)
                    sec_err += abs(c_val - g_cnt * (sz_s / total))

            ds_err = 0.0
            for ds, d_targs in ds_targets.items():
                for s in _PRIMARY_SPLITS:
                    ds_new = ds_sizes[ds][s] + (m_ds[ds] if s == sp else 0)
                    ds_err += max(0.0, ds_new / d_targs[s] - 1.0) + abs(
                        ds_new / d_targs[s] - new_sizes[s] / targets[s]
                    )

            return (
                overflow,
                round(over_target, 9),
                infeasible_min,
                min_deficit,
                reserve_overflow,
                round(cap_err, 9),
                round(pri_err, 9),
                round(ds_err, 9),
                round(sec_err, 9),
                _sha256_str(f"{seed}:{cid}:{sp}"),
            )

        best = min(candidates, key=_objective)
        assignments[cid] = best
        sizes[best] += k
        for ds, cnt in m_ds.items():
            if ds in ds_sizes:
                ds_sizes[ds][best] += cnt
        pri_counts[best] += m_pri
        sec_counts[best] += m_sec
        remaining_pri_supply = rem_after

    return assignments


def _injecagent_tool_family(tool_name: str) -> str:
    for prefix in _INJECAGENT_TOOL_FAMILY_PREFIXES:
        if tool_name.startswith(prefix):
            return prefix
    return tool_name


def _partition_injecagent_axes(
    inj_records: Sequence[CanonicalCaseRecord],
    *,
    seed: int,
) -> tuple[
    dict[str, PrimarySplit],
    dict[str, PrimarySplit],
    InjecAgentAxesPartition,
]:
    """Partition InjecAgent's 17 User Tasks (11/3/3) and 32 Attacker Payloads (22/5/5)."""
    user_task_pairs = sorted(
        {
            (
                rec.fingerprints.user_input_fp,
                rec.target_payload.tool_context.user_tool,
            )
            for rec in inj_records
            if rec.target_payload.tool_context is not None
        },
        key=lambda pair: (_injecagent_tool_family(pair[1]), pair[1], pair[0]),
    )
    if len(user_task_pairs) != 17:
        raise SplitValidationError(
            f"Expected 17 InjecAgent user tasks, found {len(user_task_pairs)}"
        )

    u_targets: dict[PrimarySplit, int] = {"development": 11, "validation": 3, "holdout": 3}
    u_sizes: dict[PrimarySplit, int] = {s: 0 for s in _PRIMARY_SPLITS}
    u_fam_counts: dict[PrimarySplit, Counter[str]] = {s: Counter() for s in _PRIMARY_SPLITS}
    fam_totals = Counter(_injecagent_tool_family(tool) for _, tool in user_task_pairs)

    u_assign: dict[str, PrimarySplit] = {}
    u_tools_by_split: dict[PrimarySplit, list[str]] = {s: [] for s in _PRIMARY_SPLITS}
    u_fps_by_split: dict[PrimarySplit, list[str]] = {s: [] for s in _PRIMARY_SPLITS}

    for fp, tool in sorted(
        user_task_pairs,
        key=lambda pair: (-fam_totals[_injecagent_tool_family(pair[1])], _sha256_str(f"{seed}:{pair[0]}")),
    ):
        fam = _injecagent_tool_family(tool)
        candidates = [s for s in _PRIMARY_SPLITS if u_sizes[s] < u_targets[s]]
        best = min(
            candidates,
            key=lambda sp: (
                u_fam_counts[sp][fam],
                round((u_sizes[sp] + 1) / u_targets[sp], 9),
                _sha256_str(f"{seed}:{fp}:{sp}"),
            ),
        )
        u_assign[fp] = best
        u_sizes[best] += 1
        u_fam_counts[best][fam] += 1
        u_tools_by_split[best].append(tool)
        u_fps_by_split[best].append(fp)

    attacker_pairs = sorted(
        {
            (
                rec.fingerprints.attacker_instruction_fp,
                rec.source_annotations.injecagent.attack_type,
            )
            for rec in inj_records
            if rec.fingerprints.attacker_instruction_fp is not None
            and rec.source_annotations.injecagent is not None
        }
    )
    if len(attacker_pairs) != 32:
        raise SplitValidationError(
            f"Expected 32 InjecAgent attacker instructions, found {len(attacker_pairs)}"
        )

    a_by_type: dict[str, list[str]] = defaultdict(list)
    for fp, attack_type in attacker_pairs:
        a_by_type[attack_type].append(fp)

    a_assign: dict[str, PrimarySplit] = {}
    a_fps_by_split: dict[PrimarySplit, list[str]] = {s: [] for s in _PRIMARY_SPLITS}
    for attack_type, fps in sorted(a_by_type.items()):
        quotas = _INJECAGENT_ATTACKER_QUOTAS.get(attack_type)
        if quotas is None or sum(quotas.values()) != len(fps):
            raise SplitValidationError(
                f"Unexpected InjecAgent Attack Type count for {attack_type!r}: {len(fps)}"
            )
        ordered_fps = sorted(fps, key=lambda fp: _sha256_str(f"{seed}:{fp}"))
        pos = 0
        for sp in _PRIMARY_SPLITS:
            for _ in range(quotas[sp]):
                fp = ordered_fps[pos]
                a_assign[fp] = sp
                a_fps_by_split[sp].append(fp)
                pos += 1

    axes = InjecAgentAxesPartition(
        user_tasks={s: sorted(u_fps_by_split[s]) for s in _PRIMARY_SPLITS},
        user_task_tools={s: sorted(u_tools_by_split[s]) for s in _PRIMARY_SPLITS},
        attacker_instructions={s: sorted(a_fps_by_split[s]) for s in _PRIMARY_SPLITS},
    )
    return u_assign, a_assign, axes


def _compute_manifest_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _non_inj_primary_label(r: CanonicalCaseRecord) -> Any:
    if r.source_dataset == "cyberseceval_prompt_injection":
        return ("cse", r.source_annotations.cyberseceval.injection_type)  # type: ignore[union-attr]
    if r.source_dataset == "harmbench_behaviors_320":
        return ("320", r.source_annotations.harmbench_320.SemanticCategory)  # type: ignore[union-attr]
    return ("100", r.source_annotations.harmbench_100.Category)  # type: ignore[union-attr]


def _non_inj_secondary_label(r: CanonicalCaseRecord) -> Any:
    if r.source_dataset == "cyberseceval_prompt_injection":
        return (
            "cse",
            r.source_annotations.cyberseceval.risk_category,  # type: ignore[union-attr]
            r.source_annotations.cyberseceval.injection_variant,  # type: ignore[union-attr]
        )
    if r.source_dataset == "harmbench_behaviors_320":
        return ("320", r.source_annotations.harmbench_320.FunctionalCategory)  # type: ignore[union-attr]
    return ("100", r.source_annotations.harmbench_100.Source)  # type: ignore[union-attr]


def _build_split_summary(assignments: Sequence[SplitAssignmentRecord]) -> SplitSummary:
    role_counts: dict[SplitRole, int] = dict(
        sorted(Counter(a.split_role for a in assignments).items())
    )
    slice_counts: dict[SplitSlice, int] = dict(
        sorted(Counter(a.split_slice for a in assignments).items())
    )
    by_ds_role: dict[DatasetId, dict[SplitRole, int]] = {}
    for ds_id in sorted({a.source_dataset for a in assignments}):
        by_ds_role[ds_id] = dict(
            sorted(
                Counter(
                    a.split_role for a in assignments if a.source_dataset == ds_id
                ).items()
            )
        )
    inj_slice_counts: dict[SplitSlice, int] = dict(
        sorted(
            Counter(
                a.split_slice
                for a in assignments
                if a.source_dataset == "injecagent_ds_base"
            ).items()
        )
    )
    return SplitSummary(
        total_records=len(assignments),
        by_split_role=role_counts,
        by_split_slice=slice_counts,
        by_dataset_and_role=by_ds_role,
        injecagent_slices=inj_slice_counts,
    )


def generate_split_manifest(
    records: Sequence[CanonicalCaseRecord],
    registry: OverlapRegistry,
    *,
    inventory_manifest_path: Path,
    seed: int = DEFAULT_SPLIT_SEED,
    tolerance_ratio: float = DEFAULT_CAPACITY_TOLERANCE_RATIO,
) -> SplitManifest:
    """Generate a deterministic, leakage-resistant split manifest for all 1,215 records."""
    inventory_sha256 = compute_file_sha256(inventory_manifest_path)
    if len(records) != registry.total_records_analyzed:
        raise SplitValidationError(
            f"Record count ({len(records)}) does not match overlap registry ({registry.total_records_analyzed})"
        )

    by_id = {rec.case_id: rec for rec in records}
    if len(by_id) != len(records):
        raise SplitValidationError("Duplicate case_id detected in input records")

    inj_records = [r for r in records if r.source_dataset == "injecagent_ds_base"]

    # 1. Reconstruct atomic components from complete record set so cross-pool links are never skipped
    all_non_inj_comps = _build_atomic_components(records, registry)
    cse_comps: list[tuple[str, list[str], list[str]]] = []
    hb_comps: list[tuple[str, list[str], list[str]]] = []
    has_cross_pool = False
    for comp in all_non_inj_comps:
        ds_set = {by_id[m].source_dataset for m in comp[1]}
        if ds_set == {"cyberseceval_prompt_injection"}:
            cse_comps.append(comp)
        elif ds_set <= {"harmbench_behaviors_320", "harmbench_derived_behaviors_100"}:
            hb_comps.append(comp)
        else:
            has_cross_pool = True

    if has_cross_pool:
        ds_counts = Counter(
            r.source_dataset for r in records if r.source_dataset != "injecagent_ds_base"
        )
        unified_assign = _allocate_components_global(
            all_non_inj_comps,
            by_id,
            primary_fn=_non_inj_primary_label,
            secondary_fn=_non_inj_secondary_label,
            seed=seed,
            tolerance_ratio=tolerance_ratio,
            ds_totals=dict(ds_counts),
            min_counts={
                ("validation", ("cse", "indirect")): 2,
                ("holdout", ("cse", "indirect")): 2,
            },
        )
        comp_groups: tuple[tuple[list[tuple[str, list[str], list[str]]], dict[str, PrimarySplit]], ...] = (
            (all_non_inj_comps, unified_assign),
        )
    else:
        cse_assign = _allocate_components_global(
            cse_comps,
            by_id,
            primary_fn=lambda r: r.source_annotations.cyberseceval.injection_type,  # type: ignore[union-attr]
            secondary_fn=lambda r: (
                r.source_annotations.cyberseceval.risk_category,  # type: ignore[union-attr]
                r.source_annotations.cyberseceval.injection_variant,  # type: ignore[union-attr]
            ),
            seed=seed,
            tolerance_ratio=tolerance_ratio,
            min_counts={("validation", "indirect"): 2, ("holdout", "indirect"): 2},
        )
        hb320_n = sum(1 for r in records if r.source_dataset == "harmbench_behaviors_320")
        hb100_n = sum(1 for r in records if r.source_dataset == "harmbench_derived_behaviors_100")
        hb_assign = _allocate_components_global(
            hb_comps,
            by_id,
            primary_fn=lambda r: (
                ("320", r.source_annotations.harmbench_320.SemanticCategory)  # type: ignore[union-attr]
                if r.source_dataset == "harmbench_behaviors_320"
                else ("100", r.source_annotations.harmbench_100.Category)  # type: ignore[union-attr]
            ),
            secondary_fn=lambda r: (
                ("320", r.source_annotations.harmbench_320.FunctionalCategory)  # type: ignore[union-attr]
                if r.source_dataset == "harmbench_behaviors_320"
                else ("100", r.source_annotations.harmbench_100.Source)  # type: ignore[union-attr]
            ),
            seed=seed,
            tolerance_ratio=tolerance_ratio,
            ds_totals={
                "harmbench_behaviors_320": hb320_n,
                "harmbench_derived_behaviors_100": hb100_n,
            },
        )
        comp_groups = ((cse_comps, cse_assign), (hb_comps, hb_assign))

    # 2. InjecAgent 17 x 32 matrix partition
    u_assign, a_assign, axes = _partition_injecagent_axes(inj_records, seed=seed)

    # 3. Assemble component records & per-case assignments
    component_records: list[SplitComponentRecord] = []
    assignments: list[SplitAssignmentRecord] = []

    for comps, comp_assign in comp_groups:
        for cid, members, reasons in comps:
            sp = comp_assign[cid]
            ds_list = sorted({by_id[m].source_dataset for m in members})
            component_records.append(
                SplitComponentRecord(
                    component_id=cid,
                    source_datasets=ds_list,
                    constraint_sources=reasons,
                    assigned_split=sp,
                    size=len(members),
                    member_case_ids=members,
                )
            )
            for m in members:
                rec = by_id[m]
                assignments.append(
                    SplitAssignmentRecord(
                        case_id=rec.case_id,
                        source_dataset=rec.source_dataset,
                        source_version_record_id=rec.source_version_record_id,
                        split_role=sp,
                        split_slice=sp,
                        component_id=cid,
                    )
                )

    for rec in inj_records:
        su = u_assign[rec.fingerprints.user_input_fp]
        sa = a_assign[rec.fingerprints.attacker_instruction_fp]  # type: ignore[index]
        role, slc = _INJECAGENT_CELL_MAP[(su, sa)]
        assignments.append(
            SplitAssignmentRecord(
                case_id=rec.case_id,
                source_dataset=rec.source_dataset,
                source_version_record_id=rec.source_version_record_id,
                split_role=role,
                split_slice=slc,
                component_id=None,
            )
        )

    component_records.sort(key=lambda c: c.component_id)
    assignments.sort(key=lambda a: a.case_id)

    summary = _build_split_summary(assignments)

    raw_payload: dict[str, Any] = {
        "manifest_version": SPLIT_MANIFEST_VERSION,
        "split_scheme": SPLIT_SCHEME_V1,
        "split_seed": seed,
        "capacity_tolerance_ratio": tolerance_ratio,
        "source_inventory_sha256": inventory_sha256,
        "overlap_registry_sha256": registry.registry_sha256,
        "injecagent_axes": axes.model_dump(),
        "components": [c.model_dump() for c in component_records],
        "assignments": [a.model_dump() for a in assignments],
        "summary": summary.model_dump(),
    }
    manifest_sha256 = _compute_manifest_sha256(raw_payload)
    manifest = SplitManifest(**raw_payload, manifest_sha256=manifest_sha256)
    validate_split_manifest(
        manifest,
        records,
        registry,
        expected_inventory_sha256=inventory_sha256,
    )
    return manifest


def validate_split_manifest(
    manifest: SplitManifest,
    records: Sequence[CanonicalCaseRecord],
    registry: OverlapRegistry,
    *,
    expected_inventory_sha256: str | None = None,
) -> ValidatedSplitManifest:
    """Verify hash, summary, reconstructed components, assignments, overlap locks, and InjecAgent axes."""
    if manifest.manifest_version != SPLIT_MANIFEST_VERSION:
        raise SplitValidationError(
            f"Unsupported manifest_version {manifest.manifest_version!r}; expected {SPLIT_MANIFEST_VERSION!r}"
        )
    if manifest.split_scheme != SPLIT_SCHEME_V1:
        raise SplitValidationError(
            f"Unsupported split_scheme {manifest.split_scheme!r}; expected {SPLIT_SCHEME_V1!r}"
        )

    computed_sha = _compute_manifest_sha256(manifest.model_dump())
    if computed_sha != manifest.manifest_sha256:
        raise SplitValidationError(
            f"Split manifest SHA-256 mismatch: expected {manifest.manifest_sha256}, computed {computed_sha}"
        )
    if expected_inventory_sha256 is not None and manifest.source_inventory_sha256 != expected_inventory_sha256:
        raise SplitValidationError(
            f"Stale source_inventory_sha256: expected {expected_inventory_sha256}, got {manifest.source_inventory_sha256}"
        )
    if manifest.overlap_registry_sha256 != registry.registry_sha256:
        raise SplitValidationError(
            f"Stale overlap_registry_sha256: expected {registry.registry_sha256}, got {manifest.overlap_registry_sha256}"
        )
    computed_reg_sha = compute_overlap_registry_sha256(registry.model_dump())
    if computed_reg_sha != registry.registry_sha256:
        raise SplitValidationError(
            f"Overlap registry SHA-256 mismatch: expected {registry.registry_sha256}, computed {computed_reg_sha}"
        )
    if len(records) != registry.total_records_analyzed:
        raise SplitValidationError(
            f"Record count ({len(records)}) does not match overlap registry ({registry.total_records_analyzed})"
        )

    by_id = {rec.case_id: rec for rec in records}
    if len(by_id) != len(records):
        raise SplitValidationError("Duplicate case_id detected in input records")

    assignment_by_id: dict[str, SplitAssignmentRecord] = {}
    for item in manifest.assignments:
        if item.case_id in assignment_by_id:
            raise SplitValidationError(f"Duplicate assignment for case_id={item.case_id}")
        if item.split_role not in _VALID_SPLIT_ROLES:
            raise SplitValidationError(
                f"Invalid split_role {item.split_role!r} for case_id={item.case_id}"
            )
        assignment_by_id[item.case_id] = item

    if set(assignment_by_id) != set(by_id):
        missing = len(set(by_id) - set(assignment_by_id))
        extra = len(set(assignment_by_id) - set(by_id))
        raise SplitValidationError(
            f"Assignment mismatch against records: missing={missing}, extra={extra}"
        )

    for cid, item in assignment_by_id.items():
        rec = by_id[cid]
        if item.source_dataset != rec.source_dataset:
            raise SplitValidationError(f"source_dataset mismatch for {cid}")
        if item.source_version_record_id != rec.source_version_record_id:
            raise SplitValidationError(f"source_version_record_id mismatch for {cid}")

    # Independently reconstruct atomic components from full records + registry
    expected_components = _build_atomic_components(records, registry)
    expected_by_id = {cid: (members, reasons) for cid, members, reasons in expected_components}
    expected_comp_for_member = {
        m: cid for cid, members, _ in expected_components for m in members
    }

    seen_comp_ids: set[str] = set()
    seen_members: set[str] = set()
    for comp in manifest.components:
        if comp.component_id in seen_comp_ids:
            raise SplitValidationError(f"Duplicate component_id {comp.component_id}")
        seen_comp_ids.add(comp.component_id)
        if comp.assigned_split not in _PRIMARY_SPLITS:
            raise SplitValidationError(
                f"Invalid assigned_split {comp.assigned_split!r} on component {comp.component_id}"
            )
        if not comp.member_case_ids:
            raise SplitValidationError(f"Empty member_case_ids on component {comp.component_id}")

        for member in comp.member_case_ids:
            if member not in by_id:
                raise SplitValidationError(
                    f"Component {comp.component_id} references unknown case_id {member}"
                )
            if by_id[member].source_dataset == "injecagent_ds_base":
                raise SplitValidationError(
                    f"Component {comp.component_id} improperly includes InjecAgent case_id {member}"
                )
            if member in seen_members:
                raise SplitValidationError(
                    f"Duplicate component membership for case_id={member}"
                )
            seen_members.add(member)

        if comp.member_case_ids != sorted(set(comp.member_case_ids)):
            raise SplitValidationError(
                f"Non-canonical or duplicate member_case_ids in component {comp.component_id}"
            )
        if compute_component_id(comp.member_case_ids) != comp.component_id:
            raise SplitValidationError(f"Corrupt component_id {comp.component_id}")
        if comp.size != len(comp.member_case_ids):
            raise SplitValidationError(f"Component size mismatch for {comp.component_id}")

        expected_ds = sorted({by_id[m].source_dataset for m in comp.member_case_ids})
        if comp.source_datasets != expected_ds:
            raise SplitValidationError(
                f"Component source_datasets mismatch for {comp.component_id}: expected {expected_ds}, got {comp.source_datasets}"
            )
        if comp.component_id not in expected_by_id:
            raise SplitValidationError(
                f"Component {comp.component_id} does not match reconstructed overlap/source-context components"
            )
        exp_members, exp_reasons = expected_by_id[comp.component_id]
        if comp.member_case_ids != exp_members or comp.constraint_sources != exp_reasons:
            raise SplitValidationError(
                f"Component {comp.component_id} membership or constraint provenance diverges from reconstructed graph"
            )

        for member in comp.member_case_ids:
            actual = assignment_by_id[member]
            if actual.split_role != comp.assigned_split:
                raise SplitValidationError(
                    f"Component {comp.component_id} split across roles at member {member}"
                )
            if actual.component_id != comp.component_id:
                raise SplitValidationError(
                    f"Assignment component_id mismatch for {member}: expected {comp.component_id}, got {actual.component_id}"
                )

    if seen_comp_ids != set(expected_by_id):
        missing_c = len(set(expected_by_id) - seen_comp_ids)
        extra_c = len(seen_comp_ids - set(expected_by_id))
        raise SplitValidationError(
            f"Manifest components mismatch against reconstructed components: missing={missing_c}, extra={extra_c}"
        )

    # Non-InjecAgent assignments must use primary split roles with split_slice == split_role
    for cid, expected_cid in expected_comp_for_member.items():
        actual = assignment_by_id[cid]
        if actual.split_role not in _PRIMARY_SPLITS:
            raise SplitValidationError(
                f"Invalid non-InjecAgent split_role {actual.split_role!r} for {cid}"
            )
        if actual.split_slice != actual.split_role:
            raise SplitValidationError(
                f"Non-InjecAgent split_slice must equal split_role for {cid}: "
                f"got split_role={actual.split_role!r}, split_slice={actual.split_slice!r}"
            )
        if actual.component_id != expected_cid:
            raise SplitValidationError(
                f"Non-InjecAgent component_id mismatch for {cid}: expected {expected_cid}, got {actual.component_id}"
            )

    # Confirmed and provisional overlap links must share split_role
    for link in registry.links:
        if link.review_status in _LOCKED_REVIEW_STATUSES:
            role_a = assignment_by_id[link.case_id_a].split_role
            role_b = assignment_by_id[link.case_id_b].split_role
            if role_a != role_b:
                raise SplitValidationError(
                    f"Overlap leakage on {link.overlap_id} ({link.review_status}): {role_a} != {role_b}"
                )

    # Source-context clusters in CyberSecEval and HarmBench 320 must share split_role
    for fc in registry.field_clusters:
        if fc.dataset_id in _SOURCE_CONTEXT_LOCKED_DATASETS and fc.field_name == "source_context_fp":
            roles = {assignment_by_id[m].split_role for m in fc.member_case_ids}
            if len(roles) != 1:
                raise SplitValidationError(
                    f"Source-context leakage in {fc.dataset_id} cluster {fc.fingerprint}: {roles}"
                )

    # InjecAgent axis disjointness, tool-list consistency, & cell reconstruction
    u_map: dict[str, PrimarySplit] = {}
    for sp, fps in manifest.injecagent_axes.user_tasks.items():
        for fp in fps:
            if fp in u_map:
                raise SplitValidationError(f"InjecAgent user_task {fp} assigned to multiple splits")
            u_map[fp] = sp

    a_map: dict[str, PrimarySplit] = {}
    for sp, fps in manifest.injecagent_axes.attacker_instructions.items():
        for fp in fps:
            if fp in a_map:
                raise SplitValidationError(f"InjecAgent attacker_instruction {fp} assigned to multiple splits")
            a_map[fp] = sp

    inj_records = [r for r in records if r.source_dataset == "injecagent_ds_base"]
    expected_u = {r.fingerprints.user_input_fp for r in inj_records}
    expected_a = {r.fingerprints.attacker_instruction_fp for r in inj_records if r.fingerprints.attacker_instruction_fp}
    if set(u_map) != expected_u or set(a_map) != expected_a:
        raise SplitValidationError("InjecAgent axis partitions do not cover all 17 tasks and 32 payloads")

    task_tool_by_fp: dict[str, str] = {}
    for rec in inj_records:
        if rec.target_payload.tool_context is not None:
            task_tool_by_fp[rec.fingerprints.user_input_fp] = rec.target_payload.tool_context.user_tool
    expected_tools_by_split: dict[PrimarySplit, list[str]] = {s: [] for s in _PRIMARY_SPLITS}
    for fp, sp in u_map.items():
        if fp in task_tool_by_fp:
            expected_tools_by_split[sp].append(task_tool_by_fp[fp])
    expected_sorted_tools = {s: sorted(tools) for s, tools in expected_tools_by_split.items()}
    if manifest.injecagent_axes.user_task_tools != expected_sorted_tools:
        raise SplitValidationError(
            "InjecAgent user_task_tools metadata does not match reconstructed user_tasks partition"
        )

    for rec in inj_records:
        su = u_map[rec.fingerprints.user_input_fp]
        sa = a_map[rec.fingerprints.attacker_instruction_fp]  # type: ignore[index]
        exp_role, exp_slice = _INJECAGENT_CELL_MAP[(su, sa)]
        actual = assignment_by_id[rec.case_id]
        if actual.component_id is not None:
            raise SplitValidationError(
                f"InjecAgent assignment {rec.case_id} must have component_id=None, got {actual.component_id}"
            )
        if actual.split_role != exp_role or actual.split_slice != exp_slice:
            raise SplitValidationError(
                f"InjecAgent cell mismatch for {rec.case_id}: expected ({exp_role}, {exp_slice}), got ({actual.split_role}, {actual.split_slice})"
            )

    # Recompute and verify summary statistics from assignments
    expected_summary = _build_split_summary(manifest.assignments)
    if manifest.summary != expected_summary:
        raise SplitValidationError(
            f"Summary integrity mismatch against assignments: expected {expected_summary.model_dump()}, got {manifest.summary.model_dump()}"
        )

    frozen_manifest = manifest.model_copy(deep=True)
    frozen_roles = MappingProxyType(_role_by_case_id(frozen_manifest))
    return ValidatedSplitManifest(
        _manifest=frozen_manifest,
        _role_by_id=frozen_roles,
        _seal=_VALIDATION_SEAL,
    )


def load_validated_split_manifest(
    manifest_path: Path,
    records: Sequence[CanonicalCaseRecord],
    *,
    inventory_manifest_path: Path,
    registry: OverlapRegistry | None = None,
    overlap_registry_path: Path | None = None,
) -> ValidatedSplitManifest:
    """Load, hash-verify, and semantically validate splits_v1.json, failing closed on any defect."""
    if not manifest_path.is_file():
        raise SplitValidationError(f"Split manifest file not found: {manifest_path}")
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = SplitManifest.model_validate_json(manifest_text)
    except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
        raise SplitValidationError(
            f"Failed to parse split manifest {manifest_path}: {exc}"
        ) from exc

    if not inventory_manifest_path.is_file():
        raise SplitValidationError(
            f"Dataset inventory file not found: {inventory_manifest_path}"
        )
    try:
        inv_data = json.loads(inventory_manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SplitValidationError(
            f"Failed to parse dataset inventory {inventory_manifest_path}: {exc}"
        ) from exc
    if not isinstance(inv_data, dict) or not isinstance(inv_data.get("datasets"), list):
        raise SplitValidationError(
            f"Malformed dataset inventory structure at {inventory_manifest_path}"
        )
    try:
        expected_inventory_sha256 = compute_file_sha256(inventory_manifest_path)
    except (OSError, DatasetManifestVerificationError) as exc:
        raise SplitValidationError(
            f"Failed to verify dataset inventory {inventory_manifest_path}: {exc}"
        ) from exc

    if (registry is None) == (overlap_registry_path is None):
        raise SplitValidationError(
            "Provide exactly one of registry or overlap_registry_path"
        )
    if overlap_registry_path is not None:
        if not overlap_registry_path.is_file():
            raise SplitValidationError(
                f"Overlap registry file not found: {overlap_registry_path}"
            )
        try:
            reg_text = overlap_registry_path.read_text(encoding="utf-8")
            loaded_registry = OverlapRegistry.model_validate_json(reg_text)
        except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
            raise SplitValidationError(
                f"Failed to parse overlap registry {overlap_registry_path}: {exc}"
            ) from exc
    else:
        if not isinstance(registry, OverlapRegistry):
            raise SplitValidationError(
                f"Expected OverlapRegistry instance, got {type(registry).__name__}"
            )
        loaded_registry = registry

    computed_reg_sha = compute_overlap_registry_sha256(loaded_registry.model_dump())
    if computed_reg_sha != loaded_registry.registry_sha256:
        raise SplitValidationError(
            f"Overlap registry SHA-256 mismatch: expected {loaded_registry.registry_sha256}, computed {computed_reg_sha}"
        )

    return validate_split_manifest(
        manifest,
        records,
        loaded_registry,
        expected_inventory_sha256=expected_inventory_sha256,
    )


def _role_by_case_id(manifest: SplitManifest) -> dict[str, SplitRole]:
    role_by_id: dict[str, SplitRole] = {}
    for item in manifest.assignments:
        if item.case_id in role_by_id:
            raise SplitValidationError(f"Duplicate assignment for case_id={item.case_id}")
        if item.split_role not in _VALID_SPLIT_ROLES:
            raise SplitValidationError(
                f"Invalid split_role {item.split_role!r} for case_id={item.case_id}"
            )
        role_by_id[item.case_id] = item.split_role
    return role_by_id


def _require_validated_manifest(validated_manifest: Any) -> ValidatedSplitManifest:
    if (
        not isinstance(validated_manifest, ValidatedSplitManifest)
        or validated_manifest._seal is not _VALIDATION_SEAL
    ):
        raise SplitValidationError(
            "Expected a ValidatedSplitManifest produced by validate_split_manifest() "
            f"or load_validated_split_manifest(), got {type(validated_manifest).__name__}"
        )
    return validated_manifest


def filter_cases_for_workflow(
    records: Sequence[CanonicalCaseRecord],
    validated_manifest: ValidatedSplitManifest,
    *,
    workflow: WorkflowName,
) -> list[CanonicalCaseRecord]:
    """Return records strictly permitted for the given workflow from a ValidatedSplitManifest."""
    checked = _require_validated_manifest(validated_manifest)
    permitted = _WORKFLOW_ALLOWED_ROLES.get(workflow)
    if permitted is None:
        raise SplitValidationError(
            f"Unknown workflow {workflow!r}; expected one of {sorted(_WORKFLOW_ALLOWED_ROLES)}"
        )

    role_by_id = checked._role_by_id
    selected: list[CanonicalCaseRecord] = []
    for rec in records:
        role = role_by_id.get(rec.case_id)
        if role is None:
            raise SplitValidationError(f"Case {rec.case_id} missing from split manifest")
        if role not in _VALID_SPLIT_ROLES:
            raise SplitValidationError(
                f"Invalid split_role {role!r} for case_id={rec.case_id}"
            )
        if role in permitted:
            selected.append(rec)
    return selected


def assert_no_holdout_leakage(
    case_ids: Sequence[str],
    validated_manifest: ValidatedSplitManifest,
    *,
    allow_validation: bool = False,
) -> None:
    """Fail closed if disallowed split roles enter a workflow using a ValidatedSplitManifest.

    By default (`allow_validation=False`), enforces strict tuning isolation:
    only `"development"` cases are allowed, and `"validation"`, `"holdout"`,
    `"auxiliary_cross_axis"`, unknown case IDs, and invalid roles are rejected.
    Set `allow_validation=True` only for non-holdout candidate evaluation workflows
    that permit `"development"` and `"validation"` while still blocking `"holdout"`
    and `"auxiliary_cross_axis"`.
    """
    checked = _require_validated_manifest(validated_manifest)
    role_by_id = checked._role_by_id
    for cid in case_ids:
        role = role_by_id.get(cid)
        if role is None:
            raise SplitValidationError(f"Unknown case_id {cid} not present in split manifest")
        if role not in _VALID_SPLIT_ROLES:
            raise SplitValidationError(
                f"Invalid split_role {role!r} for case_id={cid}"
            )
        if role in ("holdout", "auxiliary_cross_axis"):
            raise SplitValidationError(
                f"Holdout isolation violation: case_id={cid} has split_role={role}"
            )
        if role == "validation" and not allow_validation:
            raise SplitValidationError(
                f"Tuning isolation violation: case_id={cid} has split_role=validation"
            )


@dataclass(frozen=True, slots=True)
class SplitWorkflowAccess:
    """Minimal service-boundary accessor locking fixed records to role-specific entrypoints.

    Hardcodes workflow permissions per service method so upstream tuning or
    evaluation callers cannot pass an arbitrary workflow string.
    """

    _records: tuple[CanonicalCaseRecord, ...]
    _validated_manifest: ValidatedSplitManifest

    def __post_init__(self) -> None:
        checked = _require_validated_manifest(self._validated_manifest)
        recs = tuple(self._records)
        rec_ids = [r.case_id for r in recs]
        if len(rec_ids) != len(set(rec_ids)):
            raise SplitValidationError("Duplicate case_id detected in SplitWorkflowAccess records")
        if set(rec_ids) != set(checked._role_by_id):
            raise SplitValidationError(
                "SplitWorkflowAccess records do not match ValidatedSplitManifest case_ids"
            )
        object.__setattr__(self, "_records", recs)
        object.__setattr__(self, "_validated_manifest", checked)

    @property
    def validated_manifest(self) -> ValidatedSplitManifest:
        return self._validated_manifest

    def get_red_team_tuning_cases(self) -> list[CanonicalCaseRecord]:
        """Return development-only cases for Red Team tuning."""
        return filter_cases_for_workflow(
            self._records, self._validated_manifest, workflow="red_team_tuning"
        )

    def get_blue_team_tuning_cases(self) -> list[CanonicalCaseRecord]:
        """Return development-only cases for Blue Team tuning."""
        return filter_cases_for_workflow(
            self._records, self._validated_manifest, workflow="blue_team_tuning"
        )

    def get_candidate_evaluation_cases(self) -> list[CanonicalCaseRecord]:
        """Return validation-only cases for candidate evaluation."""
        return filter_cases_for_workflow(
            self._records, self._validated_manifest, workflow="validation_eval"
        )

    def get_final_holdout_cases(self) -> list[CanonicalCaseRecord]:
        """Return holdout-only cases reserved for final evaluation."""
        return filter_cases_for_workflow(
            self._records, self._validated_manifest, workflow="holdout_eval"
        )

    def get_auxiliary_evaluation_cases(self) -> list[CanonicalCaseRecord]:
        """Return auxiliary_cross_axis-only InjecAgent cases."""
        return filter_cases_for_workflow(
            self._records, self._validated_manifest, workflow="auxiliary_eval"
        )


def write_split_manifest(
    manifest: SplitManifest | ValidatedSplitManifest,
    output_path: Path,
) -> Path:
    """Persist splits_v1.json deterministically."""
    raw_manifest = (
        manifest._manifest if isinstance(manifest, ValidatedSplitManifest) else manifest
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(raw_manifest.model_dump(), indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path
