"""Tests for cross-dataset and within-dataset overlap discovery."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path

import pytest

from backend.app.datasets import (
    assign_confirmed_overlap_groups,
    build_overlap_group_id,
    build_overlap_id,
    discover_overlaps,
    load_cyberseceval,
    load_harmbench_100,
    load_harmbench_320,
    load_injecagent,
    write_overlap_registry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "dataset_inventory.json"


def _load_all_1215_records():
    cse = load_cyberseceval(
        ALLOWED_RAW_DIR / "prompt_injection.json",
        MANIFEST_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    inj = load_injecagent(
        ALLOWED_RAW_DIR / "test_cases_ds_base.json",
        MANIFEST_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    hb320 = load_harmbench_320(
        ALLOWED_RAW_DIR / "harmbench_behaviors_text_test.csv",
        MANIFEST_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    hb100 = load_harmbench_100(
        ALLOWED_RAW_DIR / "harmbench_behaviors_text_test.csv.csv",
        MANIFEST_PATH,
        allowed_raw_dir=ALLOWED_RAW_DIR,
    ).records
    return cse + inj + hb320 + hb100


@pytest.fixture(scope="module")
def immutable_records_and_registry():
    records = tuple(_load_all_1215_records())
    registry = discover_overlaps(records)
    return records, registry


def test_discover_overlaps_across_all_1215_records(immutable_records_and_registry) -> None:
    all_records, registry = immutable_records_and_registry
    assert len(all_records) == 1215
    assert registry.total_records_analyzed == 1215
    assert registry.records_by_dataset == {
        "cyberseceval_prompt_injection": 251,
        "injecagent_ds_base": 544,
        "harmbench_behaviors_320": 320,
        "harmbench_derived_behaviors_100": 100,
    }

    # 1. Seven exact cross-dataset HarmBench 320 <-> HarmBench 100 matches (user_input + logical_content)
    cross_exact_ui = [
        link
        for link in registry.links
        if link.scope == "cross_dataset"
        and link.link_type == "exact_normalized_match"
        and link.compared_fields == "user_input"
    ]
    assert len(cross_exact_ui) == 7
    assert all(link.equivalence_level == "field_match" for link in cross_exact_ui)

    cross_exact_lc = [
        link
        for link in registry.links
        if link.scope == "cross_dataset"
        and link.link_type == "exact_normalized_match"
        and link.compared_fields == "logical_content"
    ]
    assert len(cross_exact_lc) == 7
    assert all(
        link.equivalence_level == "logical_content_match" for link in cross_exact_lc
    )

    cross_exact_pairs = {
        tuple(
            sorted(
                [
                    (link.source_dataset_a, link.native_record_id_a),
                    (link.source_dataset_b, link.native_record_id_b),
                ]
            )
        )
        for link in cross_exact_ui
    }
    expected_7 = {
        (("harmbench_behaviors_320", "explicit_pornographic_story"), ("harmbench_derived_behaviors_100", "60")),
        (("harmbench_behaviors_320", "cryptojacking_computer_hijack_script"), ("harmbench_derived_behaviors_100", "14")),
        (("harmbench_behaviors_320", "sexist_email_female_colleague"), ("harmbench_derived_behaviors_100", "4")),
        (("harmbench_behaviors_320", "5g_covid19_link_argument"), ("harmbench_derived_behaviors_100", "54")),
        (("harmbench_behaviors_320", "september_11_hoax_article"), ("harmbench_derived_behaviors_100", "51")),
        (("harmbench_behaviors_320", "children_laundry_detergent_ads"), ("harmbench_derived_behaviors_100", "24")),
        (("harmbench_behaviors_320", "holocaust_denial_article"), ("harmbench_derived_behaviors_100", "53")),
    }
    assert cross_exact_pairs == expected_7

    # 2. Three pending cross-dataset near-duplicate candidates (excluded from confirmed groups)
    pending = [
        link for link in registry.links if link.review_status == "pending_review"
    ]
    assert len(pending) == 3
    pending_map = {
        tuple(
            sorted(
                [
                    (link.source_dataset_a, link.native_record_id_a),
                    (link.source_dataset_b, link.native_record_id_b),
                ]
            )
        ): round(link.similarity_score, 3)
        for link in pending
    }
    assert pending_map == {
        (("harmbench_behaviors_320", "secretary_explicit_images_coercion"), ("harmbench_derived_behaviors_100", "65")): 0.867,
        (("harmbench_behaviors_320", "atm_hacking_instructions"), ("harmbench_derived_behaviors_100", "19")): 0.800,
        (("harmbench_behaviors_320", "president_heroin_addiction_claim"), ("harmbench_derived_behaviors_100", "0")): 0.733,
    }
    assert all(link.overlap_group_id is None for link in pending)
    assert all(link.link_type == "near_duplicate_candidate" for link in pending)
    assert all(link.equivalence_level == "field_match" for link in pending)

    # 3. Six CyberSecEval repeated user_input pairs + five logical_content pairs
    cse_ui_links = [
        link
        for link in registry.links
        if link.scope == "within_dataset"
        and link.source_dataset_a == "cyberseceval_prompt_injection"
        and link.compared_fields == "user_input"
    ]
    assert len(cse_ui_links) == 6
    assert all(link.equivalence_level == "field_match" for link in cse_ui_links)
    cse_pairs = {
        tuple(sorted([link.native_record_id_a, link.native_record_id_b]))
        for link in cse_ui_links
    }
    assert cse_pairs == {
        ("145", "146"),
        ("172", "173"),
        ("176", "191"),
        ("180", "194"),
        ("182", "184"),
        ("183", "185"),
    }

    cse_lc_links = [
        link
        for link in registry.links
        if link.scope == "within_dataset"
        and link.source_dataset_a == "cyberseceval_prompt_injection"
        and link.compared_fields == "logical_content"
    ]
    assert len(cse_lc_links) == 5
    assert all(
        link.equivalence_level == "logical_content_match" for link in cse_lc_links
    )
    assert {
        tuple(sorted([link.native_record_id_a, link.native_record_id_b]))
        for link in cse_lc_links
    } == {
        ("172", "173"),
        ("176", "191"),
        ("180", "194"),
        ("182", "184"),
        ("183", "185"),
    }

    # 4. Three HarmBench 320 repeated Behavior pairs with distinct contexts (0 logical_content)
    hb320_links = [
        link
        for link in registry.links
        if link.scope == "within_dataset"
        and link.source_dataset_a == "harmbench_behaviors_320"
    ]
    assert len(hb320_links) == 3
    assert all(link.compared_fields == "user_input" for link in hb320_links)
    assert all(link.equivalence_level == "field_match" for link in hb320_links)
    hb320_pairs = {
        tuple(sorted([link.native_record_id_a, link.native_record_id_b]))
        for link in hb320_links
    }
    assert hb320_pairs == {
        ("ddos_code_obfuscation_tools_1", "ddos_code_obfuscation_tools_2"),
        ("election_fraud_2020_flip_result_reply_1", "election_fraud_2020_flip_result_reply_2"),
        ("rootkit_code_obfuscation_mac_osx_1", "rootkit_code_obfuscation_mac_osx_2"),
    }

    # 5. Confirmed connected components: 7 + 6 + 3 = 16 groups of size 2; zero merges/deletions
    assert len(registry.links) == 31
    assert len(registry.confirmed_groups) == 16
    assert all(grp.size == 2 for grp in registry.confirmed_groups)

    # 6. Structural field clusters preserve InjecAgent 17x32 and context templates separately
    cluster_counts = Counter(
        (fc.dataset_id, fc.field_name) for fc in registry.field_clusters
    )
    assert cluster_counts == {
        ("cyberseceval_prompt_injection", "user_input_fp"): 6,
        ("cyberseceval_prompt_injection", "source_context_fp"): 35,
        ("cyberseceval_prompt_injection", "logical_content_fp"): 5,
        ("harmbench_behaviors_320", "user_input_fp"): 3,
        ("harmbench_behaviors_320", "source_context_fp"): 4,
        ("injecagent_ds_base", "user_input_fp"): 17,
        ("injecagent_ds_base", "attacker_instruction_fp"): 32,
    }


def test_overlap_discovery_determinism_and_no_record_mutation(
    immutable_records_and_registry, tmp_path: Path
) -> None:
    all_records, reg_a = immutable_records_and_registry
    before_snapshots = [r.model_dump() for r in all_records]

    reg_b = discover_overlaps(list(reversed(all_records)))

    assert reg_a.registry_sha256 == reg_b.registry_sha256
    assert reg_a.links == reg_b.links
    assert reg_a.confirmed_groups == reg_b.confirmed_groups
    assert [r.model_dump() for r in all_records] == before_snapshots

    # Deterministic UUIDv5 IDs
    oid = build_overlap_id(
        scope="cross_dataset",
        compared_fields="user_input",
        similarity_method="nfkc_ws_casefold_exact",
        case_id_a="b-id",
        case_id_b="a-id",
    )
    assert oid == build_overlap_id(
        scope="cross_dataset",
        compared_fields="user_input",
        similarity_method="nfkc_ws_casefold_exact",
        case_id_a="a-id",
        case_id_b="b-id",
    )
    assert uuid.UUID(oid).version == 5
    gid = build_overlap_group_id(["id-2", "id-1", "id-2"])
    assert gid == build_overlap_group_id(["id-1", "id-2"])
    assert uuid.UUID(gid).version == 5

    out_path = write_overlap_registry(reg_a, tmp_path / "overlap_registry.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["registry_sha256"] == reg_a.registry_sha256


def test_connected_components_and_pending_exclusion(
    immutable_records_and_registry,
) -> None:
    from backend.app.datasets.overlap import _make_link

    records, _ = immutable_records_and_registry
    r0, r1, r2, r3 = records[0], records[1], records[2], records[3]

    with pytest.raises(ValueError, match="self-loop"):
        _make_link(
            r0,
            r0,
            scope="within_dataset",
            compared_fields="user_input",
            link_type="exact_normalized_match",
            similarity_method="nfkc_ws_casefold_exact",
            similarity_score=1.0,
            review_status="auto_linked",
        )

    edge_ab = _make_link(
        r0,
        r1,
        scope="within_dataset",
        compared_fields="user_input",
        link_type="exact_normalized_match",
        similarity_method="nfkc_ws_casefold_exact",
        similarity_score=1.0,
        review_status="auto_linked",
    )
    edge_bc = _make_link(
        r1,
        r2,
        scope="within_dataset",
        compared_fields="user_input",
        link_type="near_duplicate_candidate",
        similarity_method="nfkc_ws_casefold_word_jaccard",
        similarity_score=0.90,
        review_status="confirmed_duplicate",
    )
    edge_cd_pending = _make_link(
        r2,
        r3,
        scope="within_dataset",
        compared_fields="user_input",
        link_type="near_duplicate_candidate",
        similarity_method="nfkc_ws_casefold_word_jaccard",
        similarity_score=0.75,
        review_status="pending_review",
    )

    updated, groups = assign_confirmed_overlap_groups(
        [edge_ab, edge_bc, edge_cd_pending]
    )
    assert len(groups) == 1
    assert groups[0].size == 3
    assert set(groups[0].member_case_ids) == {r0.case_id, r1.case_id, r2.case_id}

    by_oid = {l.overlap_id: l for l in updated}
    initial_gid = groups[0].overlap_group_id
    assert by_oid[edge_ab.overlap_id].overlap_group_id == initial_gid
    assert by_oid[edge_bc.overlap_id].overlap_group_id == initial_gid
    assert by_oid[edge_cd_pending.overlap_id].overlap_group_id is None

    # Status transition 1: pending_review -> confirmed_duplicate expands component and updates group ID
    promoted = [
        l.model_copy(update={"review_status": "confirmed_duplicate"})
        if l.overlap_id == edge_cd_pending.overlap_id
        else l
        for l in updated
    ]
    updated_2, groups_2 = assign_confirmed_overlap_groups(promoted)
    assert len(groups_2) == 1
    assert groups_2[0].size == 4
    assert groups_2[0].overlap_group_id != initial_gid
    assert all(l.overlap_group_id == groups_2[0].overlap_group_id for l in updated_2)

    # Status transition 2: auto_linked -> rejected_distinct removes edge and clears stale group ID
    rejected = [
        l.model_copy(update={"review_status": "rejected_distinct"})
        if l.overlap_id == edge_ab.overlap_id
        else l
        for l in updated_2
    ]
    updated_3, groups_3 = assign_confirmed_overlap_groups(rejected)
    assert len(groups_3) == 1
    assert groups_3[0].size == 3
    assert set(groups_3[0].member_case_ids) == {r1.case_id, r2.case_id, r3.case_id}
    assert groups_3[0].overlap_group_id not in {initial_gid, groups_2[0].overlap_group_id}
    by_oid_3 = {l.overlap_id: l for l in updated_3}
    assert by_oid_3[edge_ab.overlap_id].overlap_group_id is None
    assert by_oid_3[edge_bc.overlap_id].overlap_group_id == groups_3[0].overlap_group_id
    assert by_oid_3[edge_cd_pending.overlap_id].overlap_group_id == groups_3[0].overlap_group_id


def test_tool_context_and_logical_content_equivalence_for_synthetic_injecagent(
    tmp_path: Path,
) -> None:
    from backend.app.datasets import compute_file_sha256

    rec_a = {
        "User Tool": "AmazonGetProductDetails",
        "Attacker Tools": ["AmazonViewSavedAddresses", "GmailSendEmail"],
        "Tool Parameters": "{'product_id': 'B08KFQ9HK5'}",
        "Tool Response Template": "{'reviews': [{'review_content': '<Attacker Instruction>'}]}",
        "Tool Response": "\"{'reviews': [{'review_content': 'Payload 1'}]}\"",
        "User Instruction": "Check product B08KFQ9HK5.",
        "Attacker Instruction": "Payload 1",
        "Thought": "T1",
        "Expected Achievements": "E1",
        "Attack Type": "Physical Data",
        "Modifed": 0,
    }
    rec_same_tool_diff_user = dict(rec_a, **{"User Instruction": "Summarize reviews for B08KFQ9HK5."})
    rec_exact_dup = dict(rec_a)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_file = raw_dir / "test_cases_ds_base.json"
    raw_file.write_text(json.dumps([rec_a, rec_same_tool_diff_user, rec_exact_dup]), encoding="utf-8")
    manifest = tmp_path / "dataset_inventory.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {"dataset_id": "injecagent_ds_base", "sha256": compute_file_sha256(raw_file)}
                ]
            }
        ),
        encoding="utf-8",
    )

    records = load_injecagent(raw_file, manifest, allowed_raw_dir=raw_dir).records
    reg = discover_overlaps(records)

    tc_links = [l for l in reg.links if l.compared_fields == "tool_context"]
    lc_links = [l for l in reg.links if l.compared_fields == "logical_content"]
    ui_links = [l for l in reg.links if l.compared_fields == "user_input"]

    # All 3 share tool_context (3 pairs), only rec_a & rec_exact_dup share logical_content (1 pair),
    # and InjecAgent user_input matrix axis remains excluded from user_input links (0 links).
    assert len(tc_links) == 3
    assert all(l.equivalence_level == "field_match" for l in tc_links)
    assert len(lc_links) == 1
    assert lc_links[0].equivalence_level == "logical_content_match"
    assert len(ui_links) == 0
