"""Cross-dataset and within-dataset overlap discovery and conservative registry."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from backend.app.datasets.identity import (
    OVERLAP_GROUP_NAMESPACE,
    OVERLAP_NAMESPACE,
    normalize_text,
)
from backend.app.datasets.schemas import CanonicalCaseRecord, DatasetId, Sha256Hex

OVERLAP_REGISTRY_VERSION = "1.0"
_WORD_TOKEN_RE = re.compile(r"\w+")
_CONFIRMED_STATUSES = frozenset({"auto_linked", "confirmed_duplicate"})


class OverlapLink(BaseModel):
    """Pairwise field-scoped overlap record; never implies full-record equivalence."""

    model_config = ConfigDict(extra="forbid")

    overlap_id: StrictStr
    case_id_a: StrictStr
    case_id_b: StrictStr
    source_dataset_a: DatasetId
    source_dataset_b: DatasetId
    native_record_id_a: StrictStr | None = None
    native_record_id_b: StrictStr | None = None
    scope: Literal["within_dataset", "cross_dataset"]
    compared_fields: StrictStr
    equivalence_level: Literal["field_match", "logical_content_match"]
    link_type: Literal["exact_normalized_match", "near_duplicate_candidate"]
    similarity_method: Literal["nfkc_ws_casefold_exact", "nfkc_ws_casefold_word_jaccard"]
    similarity_score: float
    review_status: Literal[
        "auto_linked", "pending_review", "confirmed_duplicate", "rejected_distinct"
    ]
    overlap_group_id: StrictStr | None = None


class OverlapGroup(BaseModel):
    """Connected component of auto-linked or human-confirmed duplicate edges."""

    model_config = ConfigDict(extra="forbid")

    overlap_group_id: StrictStr
    member_case_ids: list[StrictStr]
    member_datasets: list[DatasetId]
    edge_overlap_ids: list[StrictStr]
    size: StrictInt


class FieldMatchCluster(BaseModel):
    """Summary of records sharing a field fingerprint (context, task, or payload axis)."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: DatasetId
    field_name: Literal[
        "user_input_fp",
        "source_context_fp",
        "attacker_instruction_fp",
        "tool_context_fp",
        "logical_content_fp",
    ]
    fingerprint: Sha256Hex
    cluster_size: StrictInt
    member_case_ids: list[StrictStr]
    member_native_ids: list[StrictStr | None]


class OverlapRegistry(BaseModel):
    """Deterministic overlap registry artifact."""

    model_config = ConfigDict(extra="forbid")

    registry_version: StrictStr = OVERLAP_REGISTRY_VERSION
    total_records_analyzed: StrictInt
    records_by_dataset: dict[DatasetId, StrictInt]
    near_duplicate_threshold: float
    links: list[OverlapLink]
    confirmed_groups: list[OverlapGroup]
    field_clusters: list[FieldMatchCluster]
    registry_sha256: Sha256Hex


def build_overlap_id(
    *,
    scope: str,
    compared_fields: str,
    similarity_method: str,
    case_id_a: str,
    case_id_b: str,
) -> str:
    """Generate deterministic UUIDv5 for an undirected pair of case IDs."""
    min_id, max_id = sorted((case_id_a, case_id_b))
    return str(
        uuid.uuid5(
            OVERLAP_NAMESPACE,
            f"{scope}:{compared_fields}:{similarity_method}:{min_id}:{max_id}",
        )
    )


def build_overlap_group_id(member_case_ids: Iterable[str]) -> str:
    """Generate deterministic UUIDv5 for a confirmed connected component."""
    members = sorted(set(member_case_ids))
    if len(members) < 2:
        raise ValueError("Overlap group requires at least 2 distinct case_ids")
    return str(uuid.uuid5(OVERLAP_GROUP_NAMESPACE, "grp:" + "|".join(members)))


def word_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute word-token Jaccard similarity over canonically normalized texts."""
    tokens_a = set(_WORD_TOKEN_RE.findall(normalize_text(text_a)))
    tokens_b = set(_WORD_TOKEN_RE.findall(normalize_text(text_b)))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _ordered_pair(
    rec_1: CanonicalCaseRecord, rec_2: CanonicalCaseRecord
) -> tuple[CanonicalCaseRecord, CanonicalCaseRecord]:
    return (rec_1, rec_2) if rec_1.case_id <= rec_2.case_id else (rec_2, rec_1)


def _make_link(
    rec_1: CanonicalCaseRecord,
    rec_2: CanonicalCaseRecord,
    *,
    scope: Literal["within_dataset", "cross_dataset"],
    compared_fields: str,
    equivalence_level: Literal["field_match", "logical_content_match"] = "field_match",
    link_type: Literal["exact_normalized_match", "near_duplicate_candidate"],
    similarity_method: Literal["nfkc_ws_casefold_exact", "nfkc_ws_casefold_word_jaccard"],
    similarity_score: float,
    review_status: Literal[
        "auto_linked", "pending_review", "confirmed_duplicate", "rejected_distinct"
    ],
) -> OverlapLink:
    if rec_1.case_id == rec_2.case_id:
        raise ValueError(
            f"Cannot create self-loop overlap link for case_id={rec_1.case_id}"
        )
    a, b = _ordered_pair(rec_1, rec_2)
    return OverlapLink(
        overlap_id=build_overlap_id(
            scope=scope,
            compared_fields=compared_fields,
            similarity_method=similarity_method,
            case_id_a=a.case_id,
            case_id_b=b.case_id,
        ),
        case_id_a=a.case_id,
        case_id_b=b.case_id,
        source_dataset_a=a.source_dataset,
        source_dataset_b=b.source_dataset,
        native_record_id_a=a.native_record_id,
        native_record_id_b=b.native_record_id,
        scope=scope,
        compared_fields=compared_fields,
        equivalence_level=equivalence_level,
        link_type=link_type,
        similarity_method=similarity_method,
        similarity_score=similarity_score,
        review_status=review_status,
        overlap_group_id=None,
    )


def assign_confirmed_overlap_groups(
    links: Sequence[OverlapLink],
) -> tuple[list[OverlapLink], list[OverlapGroup]]:
    """Assign deterministic overlap_group_id from auto_linked/confirmed_duplicate edges."""
    adjacency: dict[str, set[str]] = defaultdict(set)
    edge_by_node: dict[str, list[OverlapLink]] = defaultdict(list)
    dataset_by_node: dict[str, DatasetId] = {}

    for link in links:
        if link.review_status in _CONFIRMED_STATUSES:
            adjacency[link.case_id_a].add(link.case_id_b)
            adjacency[link.case_id_b].add(link.case_id_a)
            edge_by_node[link.case_id_a].append(link)
            edge_by_node[link.case_id_b].append(link)
            dataset_by_node[link.case_id_a] = link.source_dataset_a
            dataset_by_node[link.case_id_b] = link.source_dataset_b

    visited: set[str] = set()
    node_to_group_id: dict[str, str] = {}
    groups: list[OverlapGroup] = []

    for node in sorted(adjacency):
        if node in visited:
            continue
        stack = [node]
        component: list[str] = []
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            component.append(curr)
            stack.extend(adjacency[curr] - visited)

        component.sort()
        group_id = build_overlap_group_id(component)
        edge_ids = sorted(
            {
                edge.overlap_id
                for member in component
                for edge in edge_by_node[member]
            }
        )
        member_datasets = sorted({dataset_by_node[m] for m in component})
        for member in component:
            node_to_group_id[member] = group_id
        groups.append(
            OverlapGroup(
                overlap_group_id=group_id,
                member_case_ids=component,
                member_datasets=member_datasets,
                edge_overlap_ids=edge_ids,
                size=len(component),
            )
        )

    updated_links: list[OverlapLink] = []
    for link in links:
        group_id = (
            node_to_group_id[link.case_id_a]
            if link.review_status in _CONFIRMED_STATUSES
            else None
        )
        updated_links.append(link.model_copy(update={"overlap_group_id": group_id}))

    updated_links.sort(key=lambda item: item.overlap_id)
    groups.sort(key=lambda item: item.overlap_group_id)
    return updated_links, groups


def _collect_within_dataset_field_clusters(
    records: Sequence[CanonicalCaseRecord],
) -> list[FieldMatchCluster]:
    clusters: list[FieldMatchCluster] = []
    field_names: tuple[
        Literal[
            "user_input_fp",
            "source_context_fp",
            "attacker_instruction_fp",
            "tool_context_fp",
            "logical_content_fp",
        ],
        ...,
    ] = (
        "user_input_fp",
        "source_context_fp",
        "attacker_instruction_fp",
        "tool_context_fp",
        "logical_content_fp",
    )

    by_dataset: dict[DatasetId, list[CanonicalCaseRecord]] = defaultdict(list)
    for rec in records:
        by_dataset[rec.source_dataset].append(rec)

    for dataset_id in sorted(by_dataset):
        ds_records = sorted(by_dataset[dataset_id], key=lambda r: r.case_id)
        for field_name in field_names:
            grouped: dict[str, list[CanonicalCaseRecord]] = defaultdict(list)
            for rec in ds_records:
                fp = getattr(rec.fingerprints, field_name)
                if fp is not None:
                    grouped[fp].append(rec)
            for fp in sorted(grouped):
                members = grouped[fp]
                if len(members) > 1:
                    clusters.append(
                        FieldMatchCluster(
                            dataset_id=dataset_id,
                            field_name=field_name,
                            fingerprint=fp,
                            cluster_size=len(members),
                            member_case_ids=[m.case_id for m in members],
                            member_native_ids=[m.native_record_id for m in members],
                        )
                    )
    return clusters


def compute_overlap_registry_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 for an OverlapRegistry payload excluding registry_sha256."""
    body = {k: v for k, v in payload.items() if k != "registry_sha256"}
    canonical_json = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def discover_overlaps(
    records: Sequence[CanonicalCaseRecord],
    *,
    near_duplicate_threshold: float = 0.70,
) -> OverlapRegistry:
    """Discover exact field overlaps and cross-dataset near-duplicate candidates."""
    if not 0.0 < near_duplicate_threshold < 1.0:
        raise ValueError("near_duplicate_threshold must lie strictly between 0 and 1")

    sorted_records = sorted(records, key=lambda r: r.case_id)
    links_by_id: dict[str, OverlapLink] = {}

    # 1. Exact cross-dataset matches on user_input_fp, source_context_fp, and logical_content_fp
    for field_name, fp_attr, eq_level in (
        ("user_input", "user_input_fp", "field_match"),
        ("source_context", "source_context_fp", "field_match"),
        ("logical_content", "logical_content_fp", "logical_content_match"),
    ):
        by_fp: dict[str, list[CanonicalCaseRecord]] = defaultdict(list)
        for rec in sorted_records:
            fp = getattr(rec.fingerprints, fp_attr)
            if fp is not None:
                by_fp[fp].append(rec)

        for grp in by_fp.values():
            if len({r.source_dataset for r in grp}) < 2:
                continue
            for idx, rec_a in enumerate(grp):
                for rec_b in grp[idx + 1 :]:
                    if rec_a.source_dataset == rec_b.source_dataset:
                        continue
                    link = _make_link(
                        rec_a,
                        rec_b,
                        scope="cross_dataset",
                        compared_fields=field_name,
                        equivalence_level=eq_level,
                        link_type="exact_normalized_match",
                        similarity_method="nfkc_ws_casefold_exact",
                        similarity_score=1.0,
                        review_status="auto_linked",
                    )
                    links_by_id[link.overlap_id] = link

    # 2. Within-dataset exact matches:
    # - user_input_fp for non-matrix datasets (InjecAgent's 17x32 matrix axes stay in field_clusters)
    # - logical_content_fp across all datasets
    # - tool_context_fp for tool-mediated records (InjecAgent)
    within_specs: tuple[
        tuple[str, str, Literal["field_match", "logical_content_match"], bool],
        ...,
    ] = (
        ("user_input", "user_input_fp", "field_match", True),
        ("logical_content", "logical_content_fp", "logical_content_match", False),
        ("tool_context", "tool_context_fp", "field_match", False),
    )
    for field_name, fp_attr, eq_level, skip_injecagent in within_specs:
        by_dataset_fp: dict[tuple[DatasetId, str], list[CanonicalCaseRecord]] = defaultdict(list)
        for rec in sorted_records:
            if skip_injecagent and rec.source_dataset == "injecagent_ds_base":
                continue
            fp = getattr(rec.fingerprints, fp_attr)
            if fp is not None:
                by_dataset_fp[(rec.source_dataset, fp)].append(rec)

        for grp in by_dataset_fp.values():
            if len(grp) < 2:
                continue
            for idx, rec_a in enumerate(grp):
                for rec_b in grp[idx + 1 :]:
                    link = _make_link(
                        rec_a,
                        rec_b,
                        scope="within_dataset",
                        compared_fields=field_name,
                        equivalence_level=eq_level,
                        link_type="exact_normalized_match",
                        similarity_method="nfkc_ws_casefold_exact",
                        similarity_score=1.0,
                        review_status="auto_linked",
                    )
                    links_by_id[link.overlap_id] = link

    # 3. Cross-dataset near-duplicate user_input candidates (pending human review)
    # Group identical (dataset, user_input_fp) first to avoid redundant InjecAgent 32x pairs.
    ui_groups_by_ds: dict[DatasetId, list[list[CanonicalCaseRecord]]] = defaultdict(list)
    grouped_ui: dict[tuple[DatasetId, str], list[CanonicalCaseRecord]] = defaultdict(list)
    for rec in sorted_records:
        grouped_ui[(rec.source_dataset, rec.fingerprints.user_input_fp)].append(rec)
    for (ds, _fp), grp in sorted(grouped_ui.items()):
        ui_groups_by_ds[ds].append(grp)

    dataset_ids = sorted(ui_groups_by_ds)
    for i, ds_a in enumerate(dataset_ids):
        for ds_b in dataset_ids[i + 1 :]:
            for grp_a in ui_groups_by_ds[ds_a]:
                rep_a = grp_a[0]
                for grp_b in ui_groups_by_ds[ds_b]:
                    rep_b = grp_b[0]
                    if rep_a.fingerprints.user_input_fp == rep_b.fingerprints.user_input_fp:
                        continue
                    score = word_jaccard_similarity(
                        rep_a.target_payload.user_input,
                        rep_b.target_payload.user_input,
                    )
                    if score >= near_duplicate_threshold:
                        rounded_score = round(score, 6)
                        for rec_a in grp_a:
                            for rec_b in grp_b:
                                link = _make_link(
                                    rec_a,
                                    rec_b,
                                    scope="cross_dataset",
                                    compared_fields="user_input",
                                    link_type="near_duplicate_candidate",
                                    similarity_method="nfkc_ws_casefold_word_jaccard",
                                    similarity_score=rounded_score,
                                    review_status="pending_review",
                                )
                                links_by_id[link.overlap_id] = link

    updated_links, confirmed_groups = assign_confirmed_overlap_groups(
        list(links_by_id.values())
    )
    field_clusters = _collect_within_dataset_field_clusters(sorted_records)

    counts_by_ds: dict[DatasetId, int] = defaultdict(int)
    for rec in sorted_records:
        counts_by_ds[rec.source_dataset] += 1

    body_for_hash = {
        "registry_version": OVERLAP_REGISTRY_VERSION,
        "total_records_analyzed": len(sorted_records),
        "records_by_dataset": dict(sorted(counts_by_ds.items())),
        "near_duplicate_threshold": near_duplicate_threshold,
        "links": [link.model_dump() for link in updated_links],
        "confirmed_groups": [grp.model_dump() for grp in confirmed_groups],
        "field_clusters": [fc.model_dump() for fc in field_clusters],
    }
    registry_sha256 = compute_overlap_registry_sha256(body_for_hash)

    return OverlapRegistry(
        **body_for_hash,
        registry_sha256=registry_sha256,
    )


def write_overlap_registry(registry: OverlapRegistry, output_path: Path) -> Path:
    """Persist the overlap registry deterministically as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(registry.model_dump(), indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path
