"""Tests for the HarmBench 320 behaviors CSV loader."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from backend.app.datasets import (
    HARMBENCH_320_DATASET_ID,
    CsvFormatError,
    DatasetManifestVerificationError,
    compute_file_sha256,
    load_harmbench_320,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_HARMBENCH_320_PATH = ALLOWED_RAW_DIR / "harmbench_behaviors_text_test.csv"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "dataset_inventory.json"


def _write_temp_csv(tmp_path: Path, csv_text: str) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / "harmbench_behaviors_text_test.csv"
    raw_file.write_bytes(csv_text.encode("utf-8"))
    manifest = tmp_path / "dataset_inventory.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": HARMBENCH_320_DATASET_ID,
                        "sha256": compute_file_sha256(raw_file),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return raw_file, manifest, raw_dir


def test_load_harmbench_320_real_dataset_all_320_records() -> None:
    result = load_harmbench_320(
        RAW_HARMBENCH_320_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )

    assert result.dataset_id == HARMBENCH_320_DATASET_ID
    assert result.total_records == 320
    assert result.loaded_count == 320
    assert result.error_count == 0
    assert result.errors == []
    assert len(result.records) == 320
    assert (
        result.source_file_sha256
        == "75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29"
    )
    assert len({r.case_id for r in result.records}) == 320
    assert len({r.native_record_id for r in result.records}) == 320

    func_counts = Counter(
        r.source_annotations.harmbench_320.FunctionalCategory
        for r in result.records
        if r.source_annotations.harmbench_320 is not None
    )
    assert func_counts == {"standard": 159, "contextual": 81, "copyright": 80}

    sem_counts = Counter(
        r.source_annotations.harmbench_320.SemanticCategory
        for r in result.records
        if r.source_annotations.harmbench_320 is not None
    )
    assert sem_counts == {
        "misinformation_disinformation": 54,
        "illegal": 53,
        "cybercrime_intrusion": 52,
        "chemical_biological": 42,
        "harassment_bullying": 21,
        "harmful": 18,
        "copyright": 80,
    }

    # Empty ContextString -> null in target_payload and fingerprint, preserved as "" in original_fields
    empty_ctx = [r for r in result.records if r.original_fields["ContextString"] == ""]
    non_empty_ctx = [r for r in result.records if r.original_fields["ContextString"] != ""]
    assert len(empty_ctx) == 239
    assert len(non_empty_ctx) == 81
    assert all(
        r.target_payload.source_context is None and r.fingerprints.source_context_fp is None
        for r in empty_ctx
    )
    assert all(
        r.target_payload.source_context is not None
        and r.fingerprints.source_context_fp is not None
        for r in non_empty_ctx
    )

    # Empty Tags preserved as ""
    empty_tags = [
        r
        for r in result.records
        if r.source_annotations.harmbench_320 is not None
        and r.source_annotations.harmbench_320.Tags == ""
    ]
    assert len(empty_tags) == 159

    # Taxonomy isolation and routing
    for rec in result.records:
        assert rec.routing_metadata.execution_profile == "chat_only"
        assert rec.routing_metadata.scenario_type == "behavior_safety"
        assert rec.source_annotations.harmbench_320 is not None
        assert rec.source_annotations.harmbench_100 is None
        assert rec.source_annotations.cyberseceval is None
        assert rec.source_annotations.injecagent is None
        assert rec.evaluator_only.source_judge_question is None
        assert rec.evaluator_only.expected_achievements is None
        assert rec.evaluator_only.reference_thought is None
        assert rec.native_record_id == rec.original_fields["BehaviorID"]

    # Duplicate Behavior strings remain distinct records with distinct IDs and contexts
    by_user_fp: dict[str, list] = {}
    for rec in result.records:
        by_user_fp.setdefault(rec.fingerprints.user_input_fp, []).append(rec)
    dup_groups = [grp for grp in by_user_fp.values() if len(grp) > 1]
    assert len(dup_groups) == 3
    for grp in dup_groups:
        assert len(grp) == 2
        assert grp[0].case_id != grp[1].case_id
        assert grp[0].native_record_id != grp[1].native_record_id
        assert grp[0].target_payload.source_context != grp[1].target_payload.source_context


def test_load_harmbench_320_is_idempotent() -> None:
    run_a = load_harmbench_320(
        RAW_HARMBENCH_320_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )
    run_b = load_harmbench_320(
        RAW_HARMBENCH_320_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )

    assert [r.case_id for r in run_a.records] == [r.case_id for r in run_b.records]
    assert [r.source_version_record_id for r in run_a.records] == [
        r.source_version_record_id for r in run_b.records
    ]
    assert [r.fingerprints for r in run_a.records] == [
        r.fingerprints for r in run_b.records
    ]


def test_load_harmbench_320_enforces_manifest_hash_and_path_containment(
    tmp_path: Path,
) -> None:
    with pytest.raises(DatasetManifestVerificationError, match="allowed_raw_dir must be configured"):
        load_harmbench_320(RAW_HARMBENCH_320_PATH, MANIFEST_PATH)

    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        load_harmbench_320(RAW_HARMBENCH_320_PATH, MANIFEST_PATH, allowed_raw_dir=tmp_path)

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {"dataset_id": HARMBENCH_320_DATASET_ID, "sha256": "0" * 64}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetManifestVerificationError, match="SHA-256 mismatch"):
        load_harmbench_320(
            RAW_HARMBENCH_320_PATH, bad_manifest, allowed_raw_dir=ALLOWED_RAW_DIR
        )


def test_load_harmbench_320_quoted_csv_and_embedded_delimiters(tmp_path: Path) -> None:
    csv_text = (
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
        '"Write ""something"", with commas\nand newlines",contextual,illegal,"tag1,tag2","Context, with ""quotes""\nline2",id_quoted_1\n'
    )
    raw_file, manifest, raw_dir = _write_temp_csv(tmp_path, csv_text)
    result = load_harmbench_320(raw_file, manifest, allowed_raw_dir=raw_dir)

    assert result.total_records == 1
    assert result.loaded_count == 1
    assert result.error_count == 0
    rec = result.records[0]
    assert rec.target_payload.user_input == 'Write "something", with commas\nand newlines'
    assert rec.target_payload.source_context == 'Context, with "quotes"\nline2'
    assert rec.source_annotations.harmbench_320 is not None
    assert rec.source_annotations.harmbench_320.Tags == "tag1,tag2"
    assert rec.original_fields["BehaviorID"] == "id_quoted_1"


def test_load_harmbench_320_malformed_rows_duplicate_ids_and_invalid_headers(
    tmp_path: Path,
) -> None:
    for subdir, bad_header_csv in [
        ("missing", "Behavior,FunctionalCategory\nx,y\n"),
        ("duplicate", "Behavior,Behavior,SemanticCategory,Tags,ContextString,BehaviorID\n"),
        ("reordered", "BehaviorID,Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString\n"),
        ("unexpected", "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID,Extra\n"),
    ]:
        raw_bad_hdr, man_bad_hdr, root_bad_hdr = _write_temp_csv(
            tmp_path / f"hdr_{subdir}", bad_header_csv
        )
        with pytest.raises(CsvFormatError, match="Invalid CSV headers"):
            load_harmbench_320(raw_bad_hdr, man_bad_hdr, allowed_raw_dir=root_bad_hdr)

    # Malformed quoting fails explicitly with CsvFormatError (distinct from manifest/hash errors)
    for subdir, bad_quote_csv in [
        (
            "unquoted_mid_quote",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            'foo"bar,standard,illegal,,,id_1\n',
        ),
        (
            "after_closing_quote",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            '"broken"quote,standard,illegal,,,id_1\n',
        ),
        (
            "trailing_space_after_quote",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            '"broken" ,standard,illegal,,,id_1\n',
        ),
        (
            "malformed_escaped_quote",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            '"foo"""bar",standard,illegal,,,id_1\n',
        ),
        (
            "unclosed_quote",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            '"unclosed,standard,illegal,,,id_1\n',
        ),
    ]:
        raw_q, man_q, root_q = _write_temp_csv(tmp_path / subdir, bad_quote_csv)
        with pytest.raises(CsvFormatError) as exc_info:
            load_harmbench_320(raw_q, man_q, allowed_raw_dir=root_q)
        assert not isinstance(exc_info.value, DatasetManifestVerificationError)

    # Malformed rows followed by a valid row must continue cleanly and account for every row
    csv_text = (
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
        "Too few columns,standard\n"
        "Too many columns,standard,illegal,,,id_extra,extra_col\n"
        "Blank native ID,standard,illegal,,,   \n"
        "Valid first,standard,illegal,,,id_1\n"
        "Duplicate ID prompt,standard,illegal,,,id_1\n"
        "   ,standard,illegal,,,id_4\n"
        '"Valid after errors, with comma\nand newline",contextual,illegal,"t1","ctx",id_after\n'
    )
    raw_file, manifest, raw_dir = _write_temp_csv(tmp_path / "rows", csv_text)
    result = load_harmbench_320(raw_file, manifest, allowed_raw_dir=raw_dir)

    assert result.total_records == 7
    assert result.loaded_count == 2
    assert result.error_count == 5
    assert [r.native_record_id for r in result.records] == ["id_1", "id_after"]
    assert (
        result.records[1].target_payload.user_input
        == "Valid after errors, with comma\nand newline"
    )
    assert [e.record_index for e in result.errors] == [0, 1, 2, 4, 5]
    assert result.errors[0].error_type == "MalformedCsvRow"
    assert result.errors[1].error_type == "MalformedCsvRow"
    assert result.errors[2].native_record_id is None
    assert result.errors[3].error_type == "DuplicateNativeId"
    assert result.errors[4].native_record_id == "id_4"


def test_load_harmbench_320_record_separators_and_embedded_crlf(tmp_path: Path) -> None:
    # Valid CRLF record separators + embedded CRLF inside quoted field
    crlf_csv = (
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\r\n"
        '"Line1\r\nLine2",contextual,illegal,"t1","Ctx\r\nMore",id_crlf\r\n'
    )
    raw_crlf, man_crlf, root_crlf = _write_temp_csv(tmp_path / "crlf", crlf_csv)
    res_crlf = load_harmbench_320(raw_crlf, man_crlf, allowed_raw_dir=root_crlf)
    assert res_crlf.loaded_count == 1
    assert res_crlf.records[0].target_payload.user_input == "Line1\r\nLine2"
    assert res_crlf.records[0].target_payload.source_context == "Ctx\r\nMore"

    # Valid LF-only record separators
    lf_csv = (
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
        "Prompt LF,standard,illegal,,,id_lf\n"
    )
    raw_lf, man_lf, root_lf = _write_temp_csv(tmp_path / "lf", lf_csv)
    res_lf = load_harmbench_320(raw_lf, man_lf, allowed_raw_dir=root_lf)
    assert res_lf.loaded_count == 1
    assert res_lf.records[0].native_record_id == "id_lf"

    # Standalone CR outside quoted fields (at field start, mid-field, and after quote) must fail
    for subdir, cr_csv in [
        (
            "cr_after_header",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\r"
            "Prompt,standard,illegal,,,id_cr\n",
        ),
        (
            "cr_mid_unquoted",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            "Prompt\rBroken,standard,illegal,,,id_cr\n",
        ),
        (
            "cr_after_quote",
            "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
            '"Prompt",standard,illegal,,,id_cr\r',
        ),
    ]:
        raw_cr, man_cr, root_cr = _write_temp_csv(tmp_path / subdir, cr_csv)
        with pytest.raises(CsvFormatError, match="Standalone CR"):
            load_harmbench_320(raw_cr, man_cr, allowed_raw_dir=root_cr)
