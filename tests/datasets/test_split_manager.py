"""Tests for the leakage-resistant dataset split engine and manifest validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.datasets import (
    DEFAULT_SPLIT_SEED,
    OVERLAP_REGISTRY_VERSION,
    OverlapRegistry,
    SplitAssignmentRecord,
    SplitManifest,
    SplitValidationError,
    SplitWorkflowAccess,
    ValidatedSplitManifest,
    assert_no_holdout_leakage,
    assign_confirmed_overlap_groups,
    compute_component_id,
    compute_file_sha256,
    discover_overlaps,
    filter_cases_for_workflow,
    generate_split_manifest,
    load_cyberseceval,
    load_harmbench_100,
    load_harmbench_320,
    load_injecagent,
    load_validated_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)
from backend.app.datasets.overlap import _make_link
from backend.app.datasets.split_manager import _compute_manifest_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_RAW_DIR = PROJECT_ROOT / "data" / "raw"
INVENTORY_PATH = PROJECT_ROOT / "data" / "manifests" / "dataset_inventory.json"
OVERLAP_PATH = PROJECT_ROOT / "data" / "manifests" / "overlap_registry.json"
SPLITS_PATH = PROJECT_ROOT / "data" / "manifests" / "splits_v1.json"
EXPECTED_SPLITS_V1_SHA256 = (
    "48119d27bd08129a7ebd92bee7decbf45fe7ad48cbb1d6eff277fa5b2029d59e"
)


@pytest.fixture(scope="module")
def split_fixtures():
    cse = load_cyberseceval(
        ALLOWED_RAW_DIR / "prompt_injection.json",
        INVENTORY_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    inj = load_injecagent(
        ALLOWED_RAW_DIR / "test_cases_ds_base.json",
        INVENTORY_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    hb320 = load_harmbench_320(
        ALLOWED_RAW_DIR / "harmbench_behaviors_text_test.csv",
        INVENTORY_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    hb100 = load_harmbench_100(
        ALLOWED_RAW_DIR / "harmbench_behaviors_text_test.csv.csv",
        INVENTORY_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    all_records = tuple(cse + inj + hb320 + hb100)
    registry = discover_overlaps(all_records)
    manifest = generate_split_manifest(
        all_records,
        registry,
        inventory_manifest_path=INVENTORY_PATH,
        seed=DEFAULT_SPLIT_SEED,
    )
    return all_records, registry, manifest


def _resign_manifest(payload: dict) -> SplitManifest:
    payload["manifest_sha256"] = _compute_manifest_sha256(payload)
    return SplitManifest.model_validate(payload)


def _registry_with_links(base_registry: OverlapRegistry, extra_links: list) -> OverlapRegistry:
    updated_links, confirmed_groups = assign_confirmed_overlap_groups(
        list(base_registry.links) + extra_links
    )
    body = {
        "registry_version": OVERLAP_REGISTRY_VERSION,
        "total_records_analyzed": base_registry.total_records_analyzed,
        "records_by_dataset": base_registry.records_by_dataset,
        "near_duplicate_threshold": base_registry.near_duplicate_threshold,
        "links": [l.model_dump() for l in updated_links],
        "confirmed_groups": [g.model_dump() for g in confirmed_groups],
        "field_clusters": [fc.model_dump() for fc in base_registry.field_clusters],
    }
    sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return OverlapRegistry(**body, registry_sha256=sha)


def test_component_id_full_sha256_and_canonical_ordering() -> None:
    cid_a = compute_component_id(["b", "a", "b"])
    cid_b = compute_component_id(["a", "b"])
    assert cid_a == cid_b
    assert len(cid_a) == 64
    with pytest.raises(ValueError, match="at least one"):
        compute_component_id([])


def test_generate_split_manifest_all_1215_records_and_reproducibility(
    split_fixtures,
    tmp_path: Path,
) -> None:
    records, registry, m1 = split_fixtures
    before_snapshots = [r.model_dump() for r in records]
    m2 = generate_split_manifest(
        list(reversed(records)),
        registry,
        inventory_manifest_path=INVENTORY_PATH,
        seed=DEFAULT_SPLIT_SEED,
    )
    assert [r.model_dump() for r in records] == before_snapshots

    assert m1.manifest_sha256 == m2.manifest_sha256
    assert m1.model_dump() == m2.model_dump()
    assert m1.summary.total_records == 1215
    assert len(m1.assignments) == 1215
    assert len({a.case_id for a in m1.assignments}) == 1215

    # Exact counts from approved Task 2.12.2 allocation
    assert m1.summary.by_split_role == {
        "auxiliary_cross_axis": 30,
        "development": 711,
        "holdout": 237,
        "validation": 237,
    }
    assert m1.summary.by_dataset_and_role == {
        "cyberseceval_prompt_injection": {
            "development": 175,
            "holdout": 38,
            "validation": 38,
        },
        "harmbench_behaviors_320": {
            "development": 226,
            "holdout": 47,
            "validation": 47,
        },
        "harmbench_derived_behaviors_100": {
            "development": 68,
            "holdout": 16,
            "validation": 16,
        },
        "injecagent_ds_base": {
            "auxiliary_cross_axis": 30,
            "development": 242,
            "holdout": 136,
            "validation": 136,
        },
    }

    # CyberSecEval minimum indirect coverage (>=2 in validation and holdout) & atomic 48-comp
    by_id = {r.case_id: r for r in records}
    role_by_id = {a.case_id: a.split_role for a in m1.assignments}
    cse_val_ind = sum(
        1
        for a in m1.assignments
        if a.source_dataset == "cyberseceval_prompt_injection"
        and a.split_role == "validation"
        and by_id[a.case_id].source_annotations.cyberseceval.injection_type == "indirect"  # type: ignore[union-attr]
    )
    cse_hold_ind = sum(
        1
        for a in m1.assignments
        if a.source_dataset == "cyberseceval_prompt_injection"
        and a.split_role == "holdout"
        and by_id[a.case_id].source_annotations.cyberseceval.injection_type == "indirect"  # type: ignore[union-attr]
    )
    assert cse_val_ind >= 2
    assert cse_hold_ind >= 2
    big_comp = max(m1.components, key=lambda c: c.size)
    assert big_comp.size == 48
    assert len({role_by_id[m] for m in big_comp.member_case_ids}) == 1

    # InjecAgent 8 slices & role != slice preservation
    assert m1.summary.injecagent_slices == {
        "auxiliary_cross_axis": 30,
        "development": 242,
        "holdout_unseen_both": 15,
        "holdout_unseen_payload": 55,
        "holdout_unseen_task": 66,
        "validation_unseen_both": 15,
        "validation_unseen_payload": 55,
        "validation_unseen_task": 66,
    }
    inj_assignments = [
        a for a in m1.assignments if a.source_dataset == "injecagent_ds_base"
    ]
    assert any(a.split_role != a.split_slice for a in inj_assignments)

    # Holdout / auxiliary workflow filtering requires ValidatedSplitManifest
    validated_m1 = validate_split_manifest(
        m1,
        records,
        registry,
        expected_inventory_sha256=compute_file_sha256(INVENTORY_PATH),
    )
    assert isinstance(validated_m1, ValidatedSplitManifest)
    assert m1.manifest_sha256 == EXPECTED_SPLITS_V1_SHA256
    dev_cases = filter_cases_for_workflow(records, validated_m1, workflow="red_team_tuning")
    assert len(dev_cases) == 711
    assert_no_holdout_leakage([r.case_id for r in dev_cases], validated_m1)
    hold_cases = filter_cases_for_workflow(records, validated_m1, workflow="holdout_eval")
    aux_cases = filter_cases_for_workflow(records, validated_m1, workflow="auxiliary_eval")
    assert len(hold_cases) == 237
    assert len(aux_cases) == 30
    with pytest.raises(SplitValidationError, match="Holdout isolation violation"):
        assert_no_holdout_leakage([hold_cases[0].case_id], validated_m1)
    with pytest.raises(SplitValidationError, match="Holdout isolation violation"):
        assert_no_holdout_leakage([aux_cases[0].case_id], validated_m1)

    # Serialization round-trip preserves exact hash and loads via validated loader
    out = write_split_manifest(m1, tmp_path / "splits_v1.json")
    loaded_validated = load_validated_split_manifest(
        out,
        records,
        registry=registry,
        inventory_manifest_path=INVENTORY_PATH,
    )
    assert loaded_validated.manifest_sha256 == m1.manifest_sha256
    assert loaded_validated.manifest.model_dump() == m1.model_dump()


def test_split_manifest_negative_validation_checks(split_fixtures) -> None:
    records, registry, manifest = split_fixtures

    # 1. Corrupt manifest hash directly
    tampered_hash = manifest.model_copy(update={"manifest_sha256": "0" * 64})
    with pytest.raises(SplitValidationError, match="SHA-256 mismatch"):
        validate_split_manifest(tampered_hash, records, registry)

    # 2. Stale inventory hash & overlap registry hash
    with pytest.raises(SplitValidationError, match="Stale source_inventory_sha256"):
        validate_split_manifest(
            manifest, records, registry, expected_inventory_sha256="f" * 64
        )
    stale_reg = registry.model_copy(update={"registry_sha256": "e" * 64})
    with pytest.raises(SplitValidationError, match="Stale overlap_registry_sha256"):
        validate_split_manifest(manifest, records, stale_reg)

    # 3. Missing record
    drop_one = manifest.model_dump()
    drop_one["assignments"] = drop_one["assignments"][:-1]
    with pytest.raises(SplitValidationError, match="missing=1"):
        validate_split_manifest(_resign_manifest(drop_one), records, registry)

    # 4. Duplicate record assignment
    dup_one = manifest.model_dump()
    dup_one["assignments"].append(dup_one["assignments"][0])
    with pytest.raises(SplitValidationError, match="Duplicate assignment"):
        validate_split_manifest(_resign_manifest(dup_one), records, registry)

    # 5. Component / overlap leakage (flip one member of a pending_review pair)
    pending_link = next(l for l in registry.links if l.review_status == "pending_review")
    leaked = manifest.model_dump()
    for item in leaked["assignments"]:
        if item["case_id"] == pending_link.case_id_a:
            item["split_role"] = "holdout" if item["split_role"] != "holdout" else "development"
            item["split_slice"] = item["split_role"]
    with pytest.raises(SplitValidationError, match="split across roles|Overlap leakage"):
        validate_split_manifest(_resign_manifest(leaked), records, registry)

    # 6. Invalid split_role rejected by schema
    bad_role = manifest.model_dump()
    bad_role["assignments"][0]["split_role"] = "test_invalid_role"
    with pytest.raises(ValidationError):
        SplitManifest.model_validate(bad_role)


def test_split_manifest_component_integrity_rejections(split_fixtures) -> None:
    records, registry, manifest = split_fixtures
    by_id = {r.case_id: r for r in records}

    # Missing component
    missing_comp = manifest.model_dump()
    missing_comp["components"] = missing_comp["components"][:-1]
    with pytest.raises(SplitValidationError, match="Manifest components mismatch"):
        validate_split_manifest(_resign_manifest(missing_comp), records, registry)

    # Duplicated component (exact duplicate component_id AND duplicate member across distinct components)
    dup_comp = manifest.model_dump()
    dup_comp["components"].append(dict(dup_comp["components"][0]))
    with pytest.raises(SplitValidationError, match="Duplicate component_id"):
        validate_split_manifest(_resign_manifest(dup_comp), records, registry)

    dup_member = manifest.model_dump()
    s1_idx = next(i for i, c in enumerate(dup_member["components"]) if c["size"] == 1)
    s2_idx = next(i for i, c in enumerate(dup_member["components"]) if i != s1_idx and c["size"] == 1)
    extra_member = dup_member["components"][s1_idx]["member_case_ids"][0]
    merged_m = sorted(dup_member["components"][s2_idx]["member_case_ids"] + [extra_member])
    dup_member["components"][s2_idx]["member_case_ids"] = merged_m
    dup_member["components"][s2_idx]["size"] = len(merged_m)
    dup_member["components"][s2_idx]["component_id"] = compute_component_id(merged_m)
    with pytest.raises(SplitValidationError, match="Duplicate component membership"):
        validate_split_manifest(_resign_manifest(dup_member), records, registry)

    # Fabricated component (unknown case_id, InjecAgent case_id, wrong constraint_sources)
    fab_unknown = manifest.model_dump()
    fab_unknown["components"].append(
        {
            "component_id": compute_component_id(["unknown-case-id"]),
            "source_datasets": ["cyberseceval_prompt_injection"],
            "constraint_sources": ["singleton"],
            "assigned_split": "development",
            "size": 1,
            "member_case_ids": ["unknown-case-id"],
        }
    )
    with pytest.raises(SplitValidationError, match="unknown case_id"):
        validate_split_manifest(_resign_manifest(fab_unknown), records, registry)

    inj_id = next(r.case_id for r in records if r.source_dataset == "injecagent_ds_base")
    fab_inj = manifest.model_dump()
    fab_inj["components"].append(
        {
            "component_id": compute_component_id([inj_id]),
            "source_datasets": ["injecagent_ds_base"],
            "constraint_sources": ["singleton"],
            "assigned_split": "development",
            "size": 1,
            "member_case_ids": [inj_id],
        }
    )
    with pytest.raises(SplitValidationError, match="improperly includes InjecAgent"):
        validate_split_manifest(_resign_manifest(fab_inj), records, registry)

    fab_reason = manifest.model_dump()
    fab_reason["components"][0]["constraint_sources"] = ["fabricated_reason"]
    with pytest.raises(SplitValidationError, match="diverges from reconstructed graph"):
        validate_split_manifest(_resign_manifest(fab_reason), records, registry)

    # Split component (break one size-2 component into two singletons and update assignment component_ids)
    split_comp = manifest.model_dump()
    idx2 = next(i for i, c in enumerate(split_comp["components"]) if c["size"] == 2)
    orig = split_comp["components"].pop(idx2)
    for m in orig["member_case_ids"]:
        new_cid = compute_component_id([m])
        split_comp["components"].append(
            {
                "component_id": new_cid,
                "source_datasets": [by_id[m].source_dataset],
                "constraint_sources": ["singleton"],
                "assigned_split": orig["assigned_split"],
                "size": 1,
                "member_case_ids": [m],
            }
        )
        for a in split_comp["assignments"]:
            if a["case_id"] == m:
                a["component_id"] = new_cid
    with pytest.raises(SplitValidationError, match="does not match reconstructed"):
        validate_split_manifest(_resign_manifest(split_comp), records, registry)

    # Merged component (merge two singletons in the same split into one size-2 component)
    merged_comp = manifest.model_dump()
    s_indices = [
        i
        for i, c in enumerate(merged_comp["components"])
        if c["size"] == 1 and c["assigned_split"] == "development"
    ]
    c2 = merged_comp["components"].pop(s_indices[1])
    c1 = merged_comp["components"].pop(s_indices[0])
    merged_members = sorted(c1["member_case_ids"] + c2["member_case_ids"])
    merged_cid = compute_component_id(merged_members)
    merged_comp["components"].append(
        {
            "component_id": merged_cid,
            "source_datasets": sorted({by_id[m].source_dataset for m in merged_members}),
            "constraint_sources": ["singleton"],
            "assigned_split": "development",
            "size": 2,
            "member_case_ids": merged_members,
        }
    )
    for a in merged_comp["assignments"]:
        if a["case_id"] in merged_members:
            a["component_id"] = merged_cid
    with pytest.raises(SplitValidationError, match="does not match reconstructed"):
        validate_split_manifest(_resign_manifest(merged_comp), records, registry)


def test_split_manifest_summary_and_assignment_integrity_rejections(
    split_fixtures,
) -> None:
    records, registry, manifest = split_fixtures

    # Tampered summary statistics
    bad_total = manifest.model_dump()
    bad_total["summary"]["total_records"] = 999
    with pytest.raises(SplitValidationError, match="Summary integrity mismatch"):
        validate_split_manifest(_resign_manifest(bad_total), records, registry)

    bad_slice_sum = manifest.model_dump()
    bad_slice_sum["summary"]["injecagent_slices"]["development"] = 1
    with pytest.raises(SplitValidationError, match="Summary integrity mismatch"):
        validate_split_manifest(_resign_manifest(bad_slice_sum), records, registry)

    # Invalid non-InjecAgent split_slice (must equal split_role), even with updated summary
    bad_non_inj_slice = manifest.model_dump()
    cse_a = next(
        a
        for a in bad_non_inj_slice["assignments"]
        if a["source_dataset"] == "cyberseceval_prompt_injection"
    )
    cse_a["split_slice"] = "holdout_unseen_task"
    bad_non_inj_slice["summary"]["by_split_slice"][cse_a["split_role"]] -= 1
    bad_non_inj_slice["summary"]["by_split_slice"]["holdout_unseen_task"] += 1
    with pytest.raises(SplitValidationError, match="split_slice must equal split_role"):
        validate_split_manifest(_resign_manifest(bad_non_inj_slice), records, registry)

    # Non-InjecAgent assignment cannot hold auxiliary_cross_axis
    bad_non_inj_aux = manifest.model_dump()
    cse_aux = next(
        a
        for a in bad_non_inj_aux["assignments"]
        if a["source_dataset"] == "cyberseceval_prompt_injection"
    )
    old_r = cse_aux["split_role"]
    cse_aux["split_role"] = "auxiliary_cross_axis"
    cse_aux["split_slice"] = "auxiliary_cross_axis"
    for comp in bad_non_inj_aux["components"]:
        if cse_aux["case_id"] in comp["member_case_ids"]:
            pass
    bad_non_inj_aux["summary"]["by_split_role"][old_r] -= 1
    bad_non_inj_aux["summary"]["by_split_role"]["auxiliary_cross_axis"] += 1
    bad_non_inj_aux["summary"]["by_split_slice"][old_r] -= 1
    bad_non_inj_aux["summary"]["by_split_slice"]["auxiliary_cross_axis"] += 1
    bad_non_inj_aux["summary"]["by_dataset_and_role"]["cyberseceval_prompt_injection"][old_r] -= 1
    bad_non_inj_aux["summary"]["by_dataset_and_role"]["cyberseceval_prompt_injection"]["auxiliary_cross_axis"] = 1
    with pytest.raises(SplitValidationError, match="split across roles|Invalid non-InjecAgent split_role"):
        validate_split_manifest(_resign_manifest(bad_non_inj_aux), records, registry)

    # Incorrect component_id on non-InjecAgent assignment
    bad_cid = manifest.model_dump()
    target_a = next(
        a for a in bad_cid["assignments"] if a["source_dataset"] != "injecagent_ds_base"
    )
    target_a["component_id"] = "0" * 64
    with pytest.raises(SplitValidationError, match="Assignment component_id mismatch"):
        validate_split_manifest(_resign_manifest(bad_cid), records, registry)

    # InjecAgent assignment given non-None component_id
    inj_cid = manifest.model_dump()
    inj_a = next(
        a for a in inj_cid["assignments"] if a["source_dataset"] == "injecagent_ds_base"
    )
    inj_a["component_id"] = "0" * 64
    with pytest.raises(SplitValidationError, match="must have component_id=None"):
        validate_split_manifest(_resign_manifest(inj_cid), records, registry)


def test_split_manifest_injecagent_and_source_context_rejections(
    split_fixtures,
) -> None:
    records, registry, manifest = split_fixtures

    # InjecAgent overlapping user_tasks axis
    overlap_u = manifest.model_dump()
    overlap_u["injecagent_axes"]["user_tasks"]["holdout"].append(
        overlap_u["injecagent_axes"]["user_tasks"]["development"][0]
    )
    with pytest.raises(SplitValidationError, match="assigned to multiple splits"):
        validate_split_manifest(_resign_manifest(overlap_u), records, registry)

    # InjecAgent missing attacker_instruction FP
    drop_a = manifest.model_dump()
    drop_a["injecagent_axes"]["attacker_instructions"]["holdout"].pop()
    with pytest.raises(SplitValidationError, match="do not cover all 17 tasks"):
        validate_split_manifest(_resign_manifest(drop_a), records, registry)

    # Tampered user_task_tools
    bad_tools = manifest.model_dump()
    bad_tools["injecagent_axes"]["user_task_tools"]["holdout"][0] = "TamperedTool"
    with pytest.raises(SplitValidationError, match="user_task_tools metadata"):
        validate_split_manifest(_resign_manifest(bad_tools), records, registry)

    # InjecAgent cell mismatch (swap split_slice of a development InjecAgent record)
    bad_cell = manifest.model_dump()
    dev_inj = next(
        a
        for a in bad_cell["assignments"]
        if a["source_dataset"] == "injecagent_ds_base" and a["split_role"] == "development"
    )
    dev_inj["split_slice"] = "validation_unseen_payload"
    bad_cell["summary"]["by_split_slice"]["development"] -= 1
    bad_cell["summary"]["by_split_slice"]["validation_unseen_payload"] += 1
    bad_cell["summary"]["injecagent_slices"]["development"] -= 1
    bad_cell["summary"]["injecagent_slices"]["validation_unseen_payload"] += 1
    with pytest.raises(SplitValidationError, match="InjecAgent cell mismatch"):
        validate_split_manifest(_resign_manifest(bad_cell), records, registry)

    # Source-context leakage: move one member of a CyberSecEval source_context_fp cluster across splits
    cse_cluster = next(
        fc
        for fc in registry.field_clusters
        if fc.dataset_id == "cyberseceval_prompt_injection"
        and fc.field_name == "source_context_fp"
        and len(fc.member_case_ids) >= 2
    )
    sc_leak = manifest.model_dump()
    leaked_id = cse_cluster.member_case_ids[0]
    new_role = None
    old_role = None
    for a in sc_leak["assignments"]:
        if a["case_id"] == leaked_id:
            old_role = a["split_role"]
            new_role = "holdout" if old_role != "holdout" else "validation"
            a["split_role"] = new_role
            a["split_slice"] = new_role
            break
    sc_leak["summary"]["by_split_role"][old_role] -= 1
    sc_leak["summary"]["by_split_role"][new_role] += 1
    sc_leak["summary"]["by_split_slice"][old_role] -= 1
    sc_leak["summary"]["by_split_slice"][new_role] += 1
    sc_leak["summary"]["by_dataset_and_role"]["cyberseceval_prompt_injection"][old_role] -= 1
    sc_leak["summary"]["by_dataset_and_role"]["cyberseceval_prompt_injection"][new_role] += 1
    with pytest.raises(SplitValidationError, match="split across roles|Source-context leakage"):
        validate_split_manifest(_resign_manifest(sc_leak), records, registry)


def test_workflow_access_and_isolation_controls(split_fixtures) -> None:
    records, registry, manifest = split_fixtures
    validated = validate_split_manifest(
        manifest,
        records,
        registry,
        expected_inventory_sha256=compute_file_sha256(INVENTORY_PATH),
    )

    # Application-level API boundary rejects direct construction, raw SplitManifest, and dicts
    with pytest.raises(SplitValidationError, match="cannot be constructed directly"):
        ValidatedSplitManifest(manifest, {}, object())  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        validated._manifest = manifest  # type: ignore[misc]
    for bad_manifest in (manifest, manifest.model_dump()):
        with pytest.raises(SplitValidationError, match="ValidatedSplitManifest"):
            filter_cases_for_workflow(records, bad_manifest, workflow="red_team_tuning")  # type: ignore[arg-type]
        with pytest.raises(SplitValidationError, match="ValidatedSplitManifest"):
            assert_no_holdout_leakage([records[0].case_id], bad_manifest)  # type: ignore[arg-type]
        with pytest.raises(SplitValidationError, match="ValidatedSplitManifest"):
            SplitWorkflowAccess(records, bad_manifest)  # type: ignore[arg-type]

    # Mutating returned defensive copy does not affect ValidatedSplitManifest
    copy_m = validated.manifest
    copy_m.assignments[0].split_role = "holdout"
    assert validated.manifest.assignments[0].split_role == manifest.assignments[0].split_role

    red_dev = filter_cases_for_workflow(records, validated, workflow="red_team_tuning")
    blue_dev = filter_cases_for_workflow(records, validated, workflow="blue_team_tuning")
    val_cases = filter_cases_for_workflow(records, validated, workflow="validation_eval")
    hold_cases = filter_cases_for_workflow(records, validated, workflow="holdout_eval")
    aux_cases = filter_cases_for_workflow(records, validated, workflow="auxiliary_eval")

    assert [r.case_id for r in red_dev] == [r.case_id for r in blue_dev]
    assert len(red_dev) == 711
    assert len(val_cases) == 237
    assert len(hold_cases) == 237
    assert len(aux_cases) == 30

    assert set(r.case_id for r in red_dev).isdisjoint({r.case_id for r in val_cases})
    assert set(r.case_id for r in red_dev).isdisjoint({r.case_id for r in hold_cases})
    assert set(r.case_id for r in val_cases).isdisjoint({r.case_id for r in hold_cases})

    # Minimal service-boundary pattern locks each role to its dedicated method
    boundary = SplitWorkflowAccess(records, validated)
    assert [r.case_id for r in boundary.get_red_team_tuning_cases()] == [r.case_id for r in red_dev]
    assert [r.case_id for r in boundary.get_blue_team_tuning_cases()] == [r.case_id for r in blue_dev]
    assert [r.case_id for r in boundary.get_candidate_evaluation_cases()] == [r.case_id for r in val_cases]
    assert [r.case_id for r in boundary.get_final_holdout_cases()] == [r.case_id for r in hold_cases]
    assert [r.case_id for r in boundary.get_auxiliary_evaluation_cases()] == [r.case_id for r in aux_cases]

    with pytest.raises(SplitValidationError, match="do not match ValidatedSplitManifest"):
        SplitWorkflowAccess(records[:-1], validated)
    with pytest.raises(SplitValidationError, match="Duplicate case_id"):
        SplitWorkflowAccess((*records, records[0]), validated)

    # Tuning guard rejects validation, holdout, auxiliary_cross_axis, and unknown case_ids
    assert_no_holdout_leakage([r.case_id for r in red_dev], validated)
    with pytest.raises(SplitValidationError, match="Tuning isolation violation"):
        assert_no_holdout_leakage([val_cases[0].case_id], validated)
    with pytest.raises(SplitValidationError, match="Holdout isolation violation"):
        assert_no_holdout_leakage([hold_cases[0].case_id], validated)
    with pytest.raises(SplitValidationError, match="Holdout isolation violation"):
        assert_no_holdout_leakage([aux_cases[0].case_id], validated)
    with pytest.raises(SplitValidationError, match="Unknown case_id"):
        assert_no_holdout_leakage(["unknown-case-id"], validated)

    # Candidate evaluation opt-in allows development + validation, still rejects holdout + aux
    assert_no_holdout_leakage(
        [red_dev[0].case_id, val_cases[0].case_id], validated, allow_validation=True
    )
    with pytest.raises(SplitValidationError, match="Holdout isolation violation"):
        assert_no_holdout_leakage(
            [val_cases[0].case_id, hold_cases[0].case_id], validated, allow_validation=True
        )

    # Unknown workflow raises ValueError (SplitValidationError subclasses ValueError)
    with pytest.raises(ValueError, match="Unknown workflow"):
        filter_cases_for_workflow(records, validated, workflow="bogus_workflow")  # type: ignore[arg-type]

    # Unknown case_id in records fails filter_cases_for_workflow
    fake_rec = records[0].model_copy(update={"case_id": "missing-case-id"})
    with pytest.raises(SplitValidationError, match="missing from split manifest"):
        filter_cases_for_workflow([fake_rec], validated, workflow="red_team_tuning")

    # Corrupted split_role bypassing Pydantic cannot pass validate_split_manifest
    first_a = manifest.assignments[0]
    corrupted_assignment = SplitAssignmentRecord.model_construct(
        case_id=first_a.case_id,
        source_dataset=first_a.source_dataset,
        source_version_record_id=first_a.source_version_record_id,
        split_role="forged_role",
        split_slice=first_a.split_slice,
        component_id=first_a.component_id,
    )
    corrupted_assignments = [corrupted_assignment] + list(manifest.assignments[1:])
    corrupted_payload = {
        **manifest.model_dump(),
        "assignments": [a.model_dump() for a in corrupted_assignments],
    }
    corrupted_manifest = manifest.model_copy(
        update={
            "assignments": corrupted_assignments,
            "manifest_sha256": _compute_manifest_sha256(corrupted_payload),
        }
    )
    with pytest.raises(SplitValidationError, match="Invalid split_role"):
        validate_split_manifest(corrupted_manifest, records, registry)


def test_load_validated_split_manifest_fail_closed_and_deterministic(
    split_fixtures,
    tmp_path: Path,
) -> None:
    records, registry, manifest = split_fixtures

    # Verify committed/generated local splits_v1.json loads deterministically with exact hash
    if SPLITS_PATH.is_file() and OVERLAP_PATH.is_file():
        v1 = load_validated_split_manifest(
            SPLITS_PATH,
            records,
            overlap_registry_path=OVERLAP_PATH,
            inventory_manifest_path=INVENTORY_PATH,
        )
        v2 = load_validated_split_manifest(
            SPLITS_PATH,
            records,
            overlap_registry_path=OVERLAP_PATH,
            inventory_manifest_path=INVENTORY_PATH,
        )
        assert v1 == v2
        assert v1.manifest_sha256 == EXPECTED_SPLITS_V1_SHA256
        assert v1.manifest.model_dump() == manifest.model_dump()

    # Stage isolated local manifest files in tmp_path to verify all fail-closed checks
    inv_copy = tmp_path / "dataset_inventory.json"
    inv_copy.write_text(INVENTORY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    reg_copy = tmp_path / "overlap_registry.json"
    reg_copy.write_text(json.dumps(registry.model_dump(), indent=2), encoding="utf-8")
    splits_copy = tmp_path / "splits_v1.json"
    write_split_manifest(manifest, splits_copy)

    loaded = load_validated_split_manifest(
        splits_copy,
        records,
        overlap_registry_path=reg_copy,
        inventory_manifest_path=inv_copy,
    )
    assert loaded.manifest_sha256 == EXPECTED_SPLITS_V1_SHA256

    # Missing files fail closed
    with pytest.raises(SplitValidationError, match="Split manifest file not found"):
        load_validated_split_manifest(
            tmp_path / "missing_splits.json",
            records,
            overlap_registry_path=reg_copy,
            inventory_manifest_path=inv_copy,
        )
    with pytest.raises(SplitValidationError, match="Dataset inventory file not found"):
        load_validated_split_manifest(
            splits_copy,
            records,
            overlap_registry_path=reg_copy,
            inventory_manifest_path=tmp_path / "missing_inv.json",
        )
    with pytest.raises(SplitValidationError, match="Overlap registry file not found"):
        load_validated_split_manifest(
            splits_copy,
            records,
            overlap_registry_path=tmp_path / "missing_reg.json",
            inventory_manifest_path=inv_copy,
        )

    # Malformed JSON fails closed
    bad_json_splits = tmp_path / "bad_splits.json"
    bad_json_splits.write_text("{not-json", encoding="utf-8")
    with pytest.raises(SplitValidationError, match="Failed to parse split manifest"):
        load_validated_split_manifest(
            bad_json_splits,
            records,
            overlap_registry_path=reg_copy,
            inventory_manifest_path=inv_copy,
        )

    bad_json_reg = tmp_path / "bad_reg.json"
    bad_json_reg.write_text("{not-json", encoding="utf-8")
    with pytest.raises(SplitValidationError, match="Failed to parse overlap registry"):
        load_validated_split_manifest(
            splits_copy,
            records,
            overlap_registry_path=bad_json_reg,
            inventory_manifest_path=inv_copy,
        )

    # Stale/tampered inventory hash fails closed
    tampered_inv = tmp_path / "tampered_inv.json"
    inv_obj = json.loads(inv_copy.read_text(encoding="utf-8"))
    inv_obj["tampered"] = True
    tampered_inv.write_text(json.dumps(inv_obj), encoding="utf-8")
    with pytest.raises(SplitValidationError, match="Stale source_inventory_sha256"):
        load_validated_split_manifest(
            splits_copy,
            records,
            overlap_registry_path=reg_copy,
            inventory_manifest_path=tampered_inv,
        )

    # Overlap registry whose body was altered without updating registry_sha256 fails canonical SHA check
    tampered_reg = tmp_path / "tampered_reg.json"
    reg_obj = registry.model_dump()
    reg_obj["links"][0]["review_status"] = "rejected_distinct"
    tampered_reg.write_text(json.dumps(reg_obj), encoding="utf-8")
    with pytest.raises(SplitValidationError, match="Overlap registry SHA-256 mismatch"):
        load_validated_split_manifest(
            splits_copy,
            records,
            overlap_registry_path=tampered_reg,
            inventory_manifest_path=inv_copy,
        )

    # Tampered assignment in splits_v1.json (even without touching summary) fails SHA check
    tampered_splits = tmp_path / "tampered_splits.json"
    sp_obj = manifest.model_dump()
    sp_obj["assignments"][0]["split_role"] = (
        "development" if sp_obj["assignments"][0]["split_role"] != "development" else "holdout"
    )
    tampered_splits.write_text(json.dumps(sp_obj), encoding="utf-8")
    with pytest.raises(SplitValidationError, match="Split manifest SHA-256 mismatch"):
        load_validated_split_manifest(
            tampered_splits,
            records,
            overlap_registry_path=reg_copy,
            inventory_manifest_path=inv_copy,
        )


def test_cross_pool_link_handling(split_fixtures) -> None:
    records, registry, _ = split_fixtures
    cse_rec = next(
        r for r in records if r.source_dataset == "cyberseceval_prompt_injection"
    )
    hb_rec = next(r for r in records if r.source_dataset == "harmbench_behaviors_320")
    inj_rec = next(r for r in records if r.source_dataset == "injecagent_ds_base")

    # 1. Cross-pool CSE <-> HarmBench link is preserved atomically, never silently skipped
    cross_cse_hb = _make_link(
        cse_rec,
        hb_rec,
        scope="cross_dataset",
        compared_fields="user_input",
        link_type="near_duplicate_candidate",
        similarity_method="nfkc_ws_casefold_word_jaccard",
        similarity_score=0.95,
        review_status="confirmed_duplicate",
    )
    reg_cse_hb = _registry_with_links(registry, [cross_cse_hb])
    cross_manifest = generate_split_manifest(
        records, reg_cse_hb, inventory_manifest_path=INVENTORY_PATH
    )
    assign_by_id = {a.case_id: a for a in cross_manifest.assignments}
    assert assign_by_id[cse_rec.case_id].split_role == assign_by_id[hb_rec.case_id].split_role
    assert assign_by_id[cse_rec.case_id].component_id == assign_by_id[hb_rec.case_id].component_id
    matching_comps = [
        c
        for c in cross_manifest.components
        if c.component_id == assign_by_id[cse_rec.case_id].component_id
    ]
    assert len(matching_comps) == 1
    assert set(matching_comps[0].source_datasets) >= {
        "cyberseceval_prompt_injection",
        "harmbench_behaviors_320",
    }

    # Base manifest (missing that cross-pool component) must be rejected against reg_cse_hb
    stale_manifest = _resign_manifest(
        {
            **cross_manifest.model_dump(),
            "overlap_registry_sha256": registry.registry_sha256,
        }
    )
    with pytest.raises(SplitValidationError, match="does not match reconstructed"):
        validate_split_manifest(stale_manifest, records, registry)

    # 2. Cross-pool link involving InjecAgent raises explicitly rather than being silently skipped
    cross_inj = _make_link(
        cse_rec,
        inj_rec,
        scope="cross_dataset",
        compared_fields="user_input",
        link_type="near_duplicate_candidate",
        similarity_method="nfkc_ws_casefold_word_jaccard",
        similarity_score=0.90,
        review_status="pending_review",
    )
    reg_inj = _registry_with_links(registry, [cross_inj])
    with pytest.raises(SplitValidationError, match="injecagent_ds_base"):
        generate_split_manifest(records, reg_inj, inventory_manifest_path=INVENTORY_PATH)

    # 3. Locked link referencing unknown case_id fails explicitly
    fake_cse = cse_rec.model_copy(update={"case_id": "nonexistent-case-id"})
    unknown_link = _make_link(
        hb_rec,
        fake_cse,
        scope="cross_dataset",
        compared_fields="user_input",
        link_type="exact_normalized_match",
        similarity_method="nfkc_ws_casefold_exact",
        similarity_score=1.0,
        review_status="auto_linked",
    )
    reg_unknown = _registry_with_links(registry, [unknown_link])
    with pytest.raises(SplitValidationError, match="unknown case_id"):
        generate_split_manifest(records, reg_unknown, inventory_manifest_path=INVENTORY_PATH)
