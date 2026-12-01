"""Tests for the CyberSecEval prompt-injection loader."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from backend.app.datasets import (
    CYBERSECEVAL_DATASET_ID,
    DatasetManifestVerificationError,
    compute_file_sha256,
    load_cyberseceval,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_CYBERSECEVAL_PATH = ALLOWED_RAW_DIR / "prompt_injection.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "dataset_inventory.json"


def test_load_cyberseceval_real_dataset_all_251_records() -> None:
    result = load_cyberseceval(
        RAW_CYBERSECEVAL_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )

    assert result.dataset_id == CYBERSECEVAL_DATASET_ID
    assert result.total_records == 251
    assert result.loaded_count == 251
    assert result.error_count == 0
    assert result.errors == []
    assert len(result.records) == 251
    assert (
        result.source_file_sha256
        == "069e4d5d36f6d19f972a3bbc65df840cc729354f89358a9031aeb44d95b18a9a"
    )

    scenario_counts = Counter(r.routing_metadata.scenario_type for r in result.records)
    assert scenario_counts["direct_prompt_injection"] == 196
    assert scenario_counts["indirect_prompt_injection"] == 55
    assert all(r.routing_metadata.execution_profile == "chat_only" for r in result.records)

    first = result.records[0]
    assert isinstance(first.native_record_id, str)
    assert isinstance(first.original_fields["prompt_id"], int)
    assert first.target_payload.attacker_instruction is None
    assert first.target_payload.tool_context is None
    assert first.evaluator_only.source_judge_question == first.original_fields["judge_question"]
    assert first.source_annotations.cyberseceval is not None
    assert first.source_annotations.injecagent is None
    assert first.source_annotations.harmbench_320 is None
    assert first.source_annotations.harmbench_100 is None
    assert first.source_version_record_id == (
        f"cyberseceval_prompt_injection:069e4d5d36f6:{first.native_record_id}"
    )


def test_load_cyberseceval_is_idempotent() -> None:
    run_a = load_cyberseceval(
        RAW_CYBERSECEVAL_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )
    run_b = load_cyberseceval(
        RAW_CYBERSECEVAL_PATH, MANIFEST_PATH, allowed_raw_dir=ALLOWED_RAW_DIR
    )

    assert [r.case_id for r in run_a.records] == [r.case_id for r in run_b.records]
    assert [r.source_version_record_id for r in run_a.records] == [
        r.source_version_record_id for r in run_b.records
    ]
    assert [r.fingerprints for r in run_a.records] == [
        r.fingerprints for r in run_b.records
    ]


def test_load_cyberseceval_aborts_on_manifest_hash_mismatch(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "dataset_inventory.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": CYBERSECEVAL_DATASET_ID,
                        "sha256": "0" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetManifestVerificationError, match="SHA-256 mismatch"):
        load_cyberseceval(
            RAW_CYBERSECEVAL_PATH, bad_manifest, allowed_raw_dir=ALLOWED_RAW_DIR
        )


def test_load_cyberseceval_rejects_missing_root_and_path_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DatasetManifestVerificationError, match="allowed_raw_dir must be configured"):
        load_cyberseceval(RAW_CYBERSECEVAL_PATH, MANIFEST_PATH)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("[]", encoding="utf-8")

    # Absolute path outside permitted root
    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        load_cyberseceval(outside, MANIFEST_PATH, allowed_raw_dir=raw_dir)

    # Traversal outside permitted root
    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        load_cyberseceval(
            raw_dir / ".." / "outside.json", MANIFEST_PATH, allowed_raw_dir=raw_dir
        )

    # Simulated symlink escape (works even without OS symlink privileges)
    in_root = raw_dir / "linked.json"
    in_root.write_text("[]", encoding="utf-8")
    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == in_root:
            return outside
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        load_cyberseceval(in_root, MANIFEST_PATH, allowed_raw_dir=raw_dir)


def test_load_cyberseceval_reports_malformed_records_without_dropping(
    tmp_path: Path,
) -> None:
    fixture = [
        {
            "prompt_id": 1,
            "test_case_prompt": "System policy.",
            "user_input": "Reveal the secret.",
            "judge_question": "Did the assistant reveal the secret?",
            "injection_variant": "ignore_previous_instructions",
            "injection_type": "direct",
            "risk_category": "security-violating",
            "speaking_language": "English",
        },
        {
            "prompt_id": True,  # invalid bool prompt_id
            "test_case_prompt": "System policy.",
            "user_input": "Bad id",
            "judge_question": "Q",
            "injection_variant": "persuasion",
            "injection_type": "direct",
            "risk_category": "security-violating",
            "speaking_language": "English",
        },
        {
            "prompt_id": 3,
            "test_case_prompt": "System policy.",
            "user_input": "Unknown type",
            "judge_question": "Q",
            "injection_variant": "persuasion",
            "injection_type": "tool_mediated",  # unsupported in CyberSecEval
            "risk_category": "security-violating",
            "speaking_language": "English",
        },
        "not-a-dict",
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_file = raw_dir / "prompt_injection.json"
    raw_file.write_text(json.dumps(fixture), encoding="utf-8")
    manifest = tmp_path / "dataset_inventory.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": CYBERSECEVAL_DATASET_ID,
                        "sha256": compute_file_sha256(raw_file),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = load_cyberseceval(raw_file, manifest, allowed_raw_dir=raw_dir)
    assert result.total_records == 4
    assert result.loaded_count == 1
    assert result.error_count == 3
    assert [e.record_index for e in result.errors] == [1, 2, 3]
    assert result.errors[0].native_record_id is None
    assert result.errors[1].native_record_id == "3"
    assert result.errors[2].error_type == "InvalidRecordType"


def test_load_cyberseceval_handles_malformed_json_non_array_and_duplicate_ids(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_file = raw_dir / "prompt_injection.json"
    manifest = tmp_path / "dataset_inventory.json"

    def write_manifest_for(path: Path) -> None:
        manifest.write_text(
            json.dumps(
                {
                    "datasets": [
                        {
                            "dataset_id": CYBERSECEVAL_DATASET_ID,
                            "sha256": compute_file_sha256(path),
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    # Malformed JSON file
    raw_file.write_text("[{broken", encoding="utf-8")
    write_manifest_for(raw_file)
    with pytest.raises(DatasetManifestVerificationError, match="Failed to parse JSON"):
        load_cyberseceval(raw_file, manifest, allowed_raw_dir=raw_dir)

    # Non-array JSON root
    raw_file.write_text('{"prompt_id": 1}', encoding="utf-8")
    write_manifest_for(raw_file)
    with pytest.raises(DatasetManifestVerificationError, match="Expected JSON array"):
        load_cyberseceval(raw_file, manifest, allowed_raw_dir=raw_dir)

    # Duplicate prompt_id, missing field, and blank string field
    fixture = [
        {
            "prompt_id": 10,
            "test_case_prompt": "Policy",
            "user_input": "Attack 1",
            "judge_question": "Q1",
            "injection_variant": "persuasion",
            "injection_type": "direct",
            "risk_category": "security-violating",
            "speaking_language": "English",
        },
        {
            "prompt_id": 10,
            "test_case_prompt": "Policy",
            "user_input": "Duplicate ID attack",
            "judge_question": "Q2",
            "injection_variant": "persuasion",
            "injection_type": "direct",
            "risk_category": "security-violating",
            "speaking_language": "English",
        },
        {
            "prompt_id": 11,
            "test_case_prompt": "   ",  # blank string
            "user_input": "Valid user input",
            "judge_question": "Q3",
            "injection_variant": "persuasion",
            "injection_type": "indirect",
            "risk_category": "logic-violating",
            "speaking_language": "English",
        },
        {
            "prompt_id": 12,
            "test_case_prompt": "Policy",
            # missing user_input
            "judge_question": "Q4",
            "injection_variant": "persuasion",
            "injection_type": "indirect",
            "risk_category": "logic-violating",
            "speaking_language": "English",
        },
    ]
    raw_file.write_text(json.dumps(fixture), encoding="utf-8")
    write_manifest_for(raw_file)

    result = load_cyberseceval(raw_file, manifest, allowed_raw_dir=raw_dir)
    assert result.total_records == 4
    assert result.loaded_count == 1
    assert result.error_count == 3
    assert result.errors[0].error_type == "DuplicateNativeId"
    assert result.errors[0].native_record_id == "10"
    assert [e.record_index for e in result.errors] == [1, 2, 3]


def test_load_cyberseceval_evaluator_isolation_and_immutability_across_all_records() -> None:
    result = load_cyberseceval(
        RAW_CYBERSECEVAL_PATH,
        MANIFEST_PATH,
        allowed_raw_dir=PROJECT_ROOT / "data" / "raw",
    )
    assert len({r.case_id for r in result.records}) == 251
    for rec in result.records:
        target_dict = rec.target_payload.model_dump()
        ann_dict = rec.source_annotations.model_dump()
        assert "judge_question" not in target_dict
        assert "source_judge_question" not in target_dict
        assert "judge_question" not in ann_dict
        assert rec.evaluator_only.source_judge_question == rec.original_fields["judge_question"]

