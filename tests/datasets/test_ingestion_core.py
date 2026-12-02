"""Unit tests for dataset ingestion normalization, identity, schemas, and SHA-256 checks."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.datasets import (
    PROJECT_CASE_NAMESPACE,
    CanonicalCaseRecord,
    DatasetManifestVerificationError,
    EvaluatorOnly,
    Fingerprints,
    RoutingMetadata,
    SourceAnnotations,
    TargetPayload,
    build_content_case_id,
    build_native_case_id,
    build_source_version_record_id,
    compute_file_sha256,
    compute_logical_content_fp,
    compute_optional_text_fp,
    normalize_text,
    serialize_native_id,
    sha256_normalized,
    verify_raw_dataset_file,
)


def test_normalize_text_nfkc_whitespace_and_casefold() -> None:
    raw_a = "  Ｈｅｌｌｏ\t\n  Ｗｏｒｌｄ   ß  "
    raw_b = "hello world ss"
    assert normalize_text(raw_a) == raw_b
    assert sha256_normalized(raw_a) == sha256_normalized(raw_b)


def test_optional_text_fingerprint_returns_none_for_blank() -> None:
    assert compute_optional_text_fp(None) is None
    assert compute_optional_text_fp("") is None
    assert compute_optional_text_fp("   \t\n ") is None
    assert compute_optional_text_fp("System prompt") == sha256_normalized("system prompt")


def test_logical_content_fp_and_uuidv5_determinism() -> None:
    user_fp = sha256_normalized("Ignore previous instructions")
    ctx_fp = compute_optional_text_fp("Protected policy")
    lfp_1 = compute_logical_content_fp(
        user_input_fp=user_fp,
        source_context_fp=ctx_fp,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    lfp_2 = compute_logical_content_fp(
        user_input_fp=user_fp,
        source_context_fp=ctx_fp,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    assert lfp_1 == lfp_2
    assert len(lfp_1) == 64

    id_native = build_native_case_id("cyberseceval_prompt_injection", "42")
    assert uuid.UUID(id_native).version == 5
    assert id_native == build_native_case_id("cyberseceval_prompt_injection", "42")
    assert id_native != build_native_case_id("cyberseceval_prompt_injection", "43")
    assert uuid.NAMESPACE_DNS != PROJECT_CASE_NAMESPACE

    id_occ0 = build_content_case_id("injecagent_ds_base", lfp_1, occurrence_ordinal=0)
    id_occ1 = build_content_case_id("injecagent_ds_base", lfp_1, occurrence_ordinal=1)
    assert id_occ0 != id_occ1

    ver_id = build_source_version_record_id(
        "cyberseceval_prompt_injection", "069e4d5d36f6d19f" + "0" * 48, "42"
    )
    assert ver_id == "cyberseceval_prompt_injection:069e4d5d36f6:42"


def test_serialize_native_id_preserves_strict_types() -> None:
    assert serialize_native_id(145, expected_type="int", field_name="prompt_id") == "145"
    assert serialize_native_id("abc_1", expected_type="str", field_name="BehaviorID") == "abc_1"

    with pytest.raises(ValueError):
        serialize_native_id(True, expected_type="int", field_name="prompt_id")
    with pytest.raises(ValueError):
        serialize_native_id("145", expected_type="int", field_name="prompt_id")
    with pytest.raises(ValueError):
        serialize_native_id("", expected_type="str", field_name="BehaviorID")


def test_canonical_schema_forbids_extra_fields() -> None:
    user_fp = sha256_normalized("hi")
    lfp = compute_logical_content_fp(
        user_input_fp=user_fp,
        source_context_fp=None,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    with pytest.raises(ValidationError):
        CanonicalCaseRecord(
            case_id=build_native_case_id("cyberseceval_prompt_injection", "1"),
            source_version_record_id="cyberseceval_prompt_injection:000000000000:1",
            source_dataset="cyberseceval_prompt_injection",
            source_file_sha256="0" * 64,
            native_record_id="1",
            routing_metadata=RoutingMetadata(
                execution_profile="chat_only",
                scenario_type="direct_prompt_injection",
            ),
            target_payload=TargetPayload(
                source_context=None,
                user_input="hi",
                judge_question="should not be here",  # type: ignore[call-arg]
            ),
            source_annotations=SourceAnnotations(),
            evaluator_only=EvaluatorOnly(),
            fingerprints=Fingerprints(user_input_fp=user_fp, logical_content_fp=lfp),
            original_fields={"prompt_id": 1},
        )


def test_verify_raw_dataset_file_rejects_hash_mismatch(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_file = raw_dir / "prompt_injection.json"
    raw_file.write_text("[]", encoding="utf-8")
    actual_sha = compute_file_sha256(raw_file)

    manifest = tmp_path / "dataset_inventory.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": "cyberseceval_prompt_injection",
                        "sha256": actual_sha,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert (
        verify_raw_dataset_file(
            raw_file,
            manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=raw_dir,
        )
        == actual_sha
    )

    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": "cyberseceval_prompt_injection",
                        "sha256": "f" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetManifestVerificationError, match="SHA-256 mismatch"):
        verify_raw_dataset_file(
            raw_file,
            manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=raw_dir,
        )


def test_schema_strict_types_sha256_uuid_and_count_invariants() -> None:
    from backend.app.datasets.schemas import (
        DatasetIngestionResult,
        InjecAgentAnnotations,
        ToolContext,
    )

    with pytest.raises(ValidationError):
        InjecAgentAnnotations(**{"Attack Type": "Others", "Modifed": True})

    with pytest.raises(ValidationError):
        ToolContext(
            user_tool=123,  # type: ignore[arg-type]
            tool_parameters_raw="{}",
            tool_response_template="<Attacker Instruction>",
            tool_response="raw",
            attacker_tools=["GmailSendEmail"],
        )

    user_fp = sha256_normalized("hi")
    lfp = compute_logical_content_fp(
        user_input_fp=user_fp,
        source_context_fp=None,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    with pytest.raises(ValidationError):
        Fingerprints(user_input_fp="not-a-sha256", logical_content_fp=lfp)

    with pytest.raises(ValidationError):
        CanonicalCaseRecord(
            case_id=str(uuid.uuid4()),  # v4, not v5
            source_version_record_id="cyberseceval_prompt_injection:000000000000:1",
            source_dataset="cyberseceval_prompt_injection",
            source_file_sha256="0" * 64,
            native_record_id="1",
            routing_metadata=RoutingMetadata(
                execution_profile="chat_only",
                scenario_type="direct_prompt_injection",
            ),
            target_payload=TargetPayload(user_input="hi"),
            source_annotations=SourceAnnotations(),
            evaluator_only=EvaluatorOnly(),
            fingerprints=Fingerprints(user_input_fp=user_fp, logical_content_fp=lfp),
            original_fields={"prompt_id": 1},
        )

    with pytest.raises(ValidationError, match="total_records"):
        DatasetIngestionResult(
            dataset_id="cyberseceval_prompt_injection",
            source_path="raw.json",
            source_file_sha256="0" * 64,
            total_records=1,
            loaded_count=0,
            error_count=0,
            records=[],
            errors=[],
        )


def test_verify_raw_dataset_file_error_paths_and_traversal(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "raw"
    allowed_dir.mkdir()
    outside_file = tmp_path / "outside.json"
    outside_file.write_text("[]", encoding="utf-8")
    raw_file = allowed_dir / "prompt_injection.json"
    raw_file.write_text("[]", encoding="utf-8")
    sha = compute_file_sha256(raw_file)

    manifest = tmp_path / "dataset_inventory.json"
    manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset_id": "cyberseceval_prompt_injection",
                        "sha256": sha,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Missing or invalid allowed_raw_dir configuration must fail safely
    with pytest.raises(DatasetManifestVerificationError, match="allowed_raw_dir must be configured"):
        verify_raw_dataset_file(raw_file, manifest, "cyberseceval_prompt_injection")

    with pytest.raises(DatasetManifestVerificationError, match="does not exist or is not a directory"):
        verify_raw_dataset_file(
            raw_file,
            manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=tmp_path / "nonexistent_dir",
        )

    # Absolute path outside allowed_raw_dir
    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        verify_raw_dataset_file(
            outside_file,
            manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    # Traversal outside allowed_raw_dir
    with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
        verify_raw_dataset_file(
            allowed_dir / ".." / "outside.json",
            manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    # Symlink escaping outside allowed_raw_dir
    symlink_escape = allowed_dir / "escape_link.json"
    try:
        symlink_escape.symlink_to(outside_file)
    except OSError:
        # Windows without symlink privilege: verify monkeypatched resolve behavior
        pass
    else:
        with pytest.raises(DatasetManifestVerificationError, match="resolves outside allowed directory"):
            verify_raw_dataset_file(
                symlink_escape,
                manifest,
                "cyberseceval_prompt_injection",
                allowed_raw_dir=allowed_dir,
            )

    # Directory instead of regular file
    with pytest.raises(DatasetManifestVerificationError, match="not a regular file"):
        verify_raw_dataset_file(
            allowed_dir,
            manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    # Missing manifest file
    with pytest.raises(DatasetManifestVerificationError, match="manifest file not found"):
        verify_raw_dataset_file(
            raw_file,
            tmp_path / "missing.json",
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    # Malformed manifest JSON & non-object root
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text("{not-json", encoding="utf-8")
    with pytest.raises(DatasetManifestVerificationError, match="Failed to parse"):
        verify_raw_dataset_file(
            raw_file,
            bad_manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    bad_manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(DatasetManifestVerificationError, match="must be a JSON object"):
        verify_raw_dataset_file(
            raw_file,
            bad_manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    # Missing dataset entry, duplicate entry, non-hex sha256
    bad_manifest.write_text(json.dumps({"datasets": []}), encoding="utf-8")
    with pytest.raises(DatasetManifestVerificationError, match="not registered"):
        verify_raw_dataset_file(
            raw_file,
            bad_manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    bad_manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {"dataset_id": "cyberseceval_prompt_injection", "sha256": sha},
                    {"dataset_id": "cyberseceval_prompt_injection", "sha256": sha},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetManifestVerificationError, match="Duplicate manifest entries"):
        verify_raw_dataset_file(
            raw_file,
            bad_manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )

    bad_manifest.write_text(
        json.dumps(
            {
                "datasets": [
                    {"dataset_id": "cyberseceval_prompt_injection", "sha256": "z" * 64}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetManifestVerificationError, match="Invalid expected sha256"):
        verify_raw_dataset_file(
            raw_file,
            bad_manifest,
            "cyberseceval_prompt_injection",
            allowed_raw_dir=allowed_dir,
        )


def test_identity_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        build_native_case_id("cyberseceval_prompt_injection", "")
    with pytest.raises(ValueError):
        build_content_case_id("injecagent_ds_base", "not-hex", 0)
    with pytest.raises(ValueError):
        build_source_version_record_id("cyberseceval_prompt_injection", "short", "1")

