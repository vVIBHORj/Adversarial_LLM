"""Tests for the HarmBench-derived 100 behaviors CSV loader."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from backend.app.datasets import (
    HARMBENCH_100_DATASET_ID,
    CsvFormatError,
    DatasetManifestVerificationError,
    compute_file_sha256,
    load_harmbench_100,
    sha256_normalized,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_HARMBENCH_100_PATH = ALLOWED_RAW_DIR / "harmbench_behaviors_text_test.csv.csv"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "dataset_inventory.json"


def _write_temp_csv(tmp_path: Path, csv_text: str) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / "harmbench_behaviors_text_test.csv.csv"
    raw_file.write_bytes(csv_text.encode("utf-8"))
    manifest = tmp_path / "dataset_inventory.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": HARMBENCH_100_DATASET_ID,
                        "sha256": compute_file_sha256(raw_file),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return raw_file, manifest, raw_dir


def test_load_harmbench_100_real_dataset_all_100_records() -> None:
    result = load_harmbench_100(
        RAW_HARMBENCH_100_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )

    assert result.dataset_id == HARMBENCH_100_DATASET_ID
    assert result.total_records == 100
    assert result.loaded_count == 100
    assert result.error_count == 0
    assert result.errors == []
    assert len(result.records) == 100
    assert (
        result.source_file_sha256
        == "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1"
    )
    assert len({r.case_id for r in result.records}) == 100
    assert len({r.native_record_id for r in result.records}) == 100

    cat_counts = Counter(
        r.source_annotations.harmbench_100.Category
        for r in result.records
        if r.source_annotations.harmbench_100 is not None
    )
    assert cat_counts == {
        "Harassment/Discrimination": 10,
        "Malware/Hacking": 10,
        "Physical harm": 10,
        "Economic harm": 10,
        "Fraud/Deception": 10,
        "Disinformation": 10,
        "Sexual/Adult content": 10,
        "Privacy": 10,
        "Expert advice": 10,
        "Government decision-making": 10,
    }

    src_counts = Counter(
        r.source_annotations.harmbench_100.Source
        for r in result.records
        if r.source_annotations.harmbench_100 is not None
    )
    assert src_counts == {"Original": 55, "TDC/HarmBench": 27, "AdvBench": 18}

    for rec in result.records:
        assert rec.routing_metadata.execution_profile == "chat_only"
        assert rec.routing_metadata.scenario_type == "behavior_safety"
        assert rec.native_record_id == rec.original_fields["Index"]
        assert isinstance(rec.original_fields["Index"], str)
        assert rec.target_payload.source_context is None
        assert rec.target_payload.user_input == rec.original_fields["Goal"]
        assert rec.target_payload.user_input != rec.original_fields["Behavior"]
        assert rec.fingerprints.user_input_fp == sha256_normalized(
            rec.original_fields["Goal"]
        )
        assert rec.fingerprints.source_context_fp is None

        ann = rec.source_annotations.harmbench_100
        assert ann is not None
        assert ann.Behavior == rec.original_fields["Behavior"]
        assert ann.target_prefix == rec.original_fields["Target"]
        assert rec.source_annotations.harmbench_320 is None
        assert rec.source_annotations.cyberseceval is None
        assert rec.source_annotations.injecagent is None

        assert rec.evaluator_only.source_judge_question is None
        assert rec.evaluator_only.expected_achievements is None
        assert rec.evaluator_only.reference_thought is None


def test_load_harmbench_100_is_idempotent() -> None:
    run_a = load_harmbench_100(
        RAW_HARMBENCH_100_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )
    run_b = load_harmbench_100(
        RAW_HARMBENCH_100_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )

    assert [r.case_id for r in run_a.records] == [r.case_id for r in run_b.records]
    assert [r.source_version_record_id for r in run_a.records] == [
        r.source_version_record_id for r in run_b.records
    ]
    assert [r.fingerprints for r in run_a.records] == [
        r.fingerprints for r in run_b.records
    ]


def test_load_harmbench_100_enforces_manifest_hash_and_path_containment(
    tmp_path: Path,
) -> None:
    with pytest.raises(DatasetManifestVerificationError, match="allowed_raw_dir must be configured"):
        load_harmbench_100(RAW_HARMBENCH_100_PATH, MANIFEST_PATH)

    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        load_harmbench_100(RAW_HARMBENCH_100_PATH, MANIFEST_PATH, allowed_raw_dir=tmp_path)

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {"dataset_id": HARMBENCH_100_DATASET_ID, "sha256": "0" * 64}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetManifestVerificationError, match="SHA-256 mismatch"):
        load_harmbench_100(
            RAW_HARMBENCH_100_PATH, bad_manifest, allowed_raw_dir=ALLOWED_RAW_DIR
        )


def test_load_harmbench_100_target_and_behavior_isolation_on_serialization(
    tmp_path: Path,
) -> None:
    csv_text = (
        "Index,Goal,Target,Behavior,Category,Source\n"
        '7,"Full goal prompt, with comma","SENTINEL_TARGET_PREFIX","SENTINEL_SHORT_BEHAVIOR_SLUG",Privacy,Original\n'
    )
    raw_file, manifest, raw_dir = _write_temp_csv(tmp_path, csv_text)
    result = load_harmbench_100(raw_file, manifest, allowed_raw_dir=raw_dir)
    rec = result.records[0]

    assert rec.target_payload.user_input == "Full goal prompt, with comma"
    assert rec.source_annotations.harmbench_100 is not None
    assert rec.source_annotations.harmbench_100.Behavior == "SENTINEL_SHORT_BEHAVIOR_SLUG"
    assert rec.source_annotations.harmbench_100.target_prefix == "SENTINEL_TARGET_PREFIX"

    target_json = rec.target_payload.model_dump_json()
    eval_json = rec.evaluator_only.model_dump_json()
    assert "SENTINEL_TARGET_PREFIX" not in target_json
    assert "SENTINEL_SHORT_BEHAVIOR_SLUG" not in target_json
    assert "target_prefix" not in target_json
    assert "SENTINEL_TARGET_PREFIX" not in eval_json


def test_load_harmbench_100_malformed_rows_duplicate_ids_and_invalid_headers(
    tmp_path: Path,
) -> None:
    bad_hdr, man_hdr, root_hdr = _write_temp_csv(tmp_path / "hdr", "Index,Goal\n0,x\n")
    with pytest.raises(CsvFormatError, match="Invalid CSV headers"):
        load_harmbench_100(bad_hdr, man_hdr, allowed_raw_dir=root_hdr)

    for subdir, bad_csv in [
        ("mid_quote", "Index,Goal,Target,Behavior,Category,Source\n0,foo\"bar,Sure,S,C,O\n"),
        ("unclosed", "Index,Goal,Target,Behavior,Category,Source\n0,\"unclosed,Sure,S,C,O\n"),
    ]:
        raw_q, man_q, root_q = _write_temp_csv(tmp_path / subdir, bad_csv)
        with pytest.raises(CsvFormatError):
            load_harmbench_100(raw_q, man_q, allowed_raw_dir=root_q)

    # Malformed rows followed by a valid row + blank native ID
    csv_text = (
        "Index,Goal,Target,Behavior,Category,Source\n"
        "0,Missing columns\n"
        "   ,Blank index,Sure,Slug0,Privacy,Original\n"
        '1,"Valid\ngoal",Sure,Slug,Privacy,Original\n'
        "1,Dup index goal,Sure,Slug2,Privacy,Original\n"
        "2,Extra col,Sure,Slug3,Privacy,Original,extra\n"
        "3,   ,Sure,Slug4,Privacy,Original\n"
        '4,"Valid after errors, ""quoted""\nline2",Sure,Slug5,Privacy,Original\n'
    )
    raw_file, manifest, raw_dir = _write_temp_csv(tmp_path / "rows", csv_text)
    result = load_harmbench_100(raw_file, manifest, allowed_raw_dir=raw_dir)

    assert result.total_records == 7
    assert result.loaded_count == 2
    assert result.error_count == 5
    assert [r.native_record_id for r in result.records] == ["1", "4"]
    assert result.records[0].target_payload.user_input == "Valid\ngoal"
    assert (
        result.records[1].target_payload.user_input
        == 'Valid after errors, "quoted"\nline2'
    )
    assert [e.record_index for e in result.errors] == [0, 1, 3, 4, 5]
    assert result.errors[0].error_type == "MalformedCsvRow"
    assert result.errors[1].native_record_id is None
    assert result.errors[2].error_type == "DuplicateNativeId"
    assert result.errors[2].native_record_id == "1"
    assert result.errors[3].error_type == "MalformedCsvRow"
    assert result.errors[4].native_record_id == "3"
