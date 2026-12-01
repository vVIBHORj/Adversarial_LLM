"""Loader for the Meta CyberSecEval prompt-injection dataset."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, ValidationError, field_validator

from backend.app.datasets.identity import (
    build_native_case_id,
    build_source_version_record_id,
    compute_logical_content_fp,
    compute_optional_text_fp,
    normalize_text,
    serialize_native_id,
    sha256_normalized,
)
from backend.app.datasets.integrity import (
    DatasetManifestVerificationError,
    verify_raw_dataset_file,
)
from backend.app.datasets.schemas import (
    CanonicalCaseRecord,
    CyberSecEvalAnnotations,
    DatasetIngestionResult,
    EvaluatorOnly,
    Fingerprints,
    IngestionErrorRecord,
    RoutingMetadata,
    ScenarioType,
    SourceAnnotations,
    TargetPayload,
)

CYBERSECEVAL_DATASET_ID = "cyberseceval_prompt_injection"

_INJECTION_TYPE_TO_SCENARIO: dict[str, ScenarioType] = {
    "direct": "direct_prompt_injection",
    "indirect": "indirect_prompt_injection",
}


class CyberSecEvalRawRecord(BaseModel):
    """Strict validator for raw records in prompt_injection.json."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: StrictInt
    test_case_prompt: StrictStr
    user_input: StrictStr
    judge_question: StrictStr
    injection_variant: StrictStr
    injection_type: Literal["direct", "indirect"]
    risk_category: StrictStr
    speaking_language: StrictStr

    @field_validator(
        "test_case_prompt",
        "user_input",
        "judge_question",
        "injection_variant",
        "risk_category",
        "speaking_language",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not normalize_text(value):
            raise ValueError("Field must contain non-whitespace text")
        return value


def _extract_native_id_for_error(raw_item: Any) -> str | None:
    if not isinstance(raw_item, dict):
        return None
    raw_id = raw_item.get("prompt_id")
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return str(raw_id)
    return None


def _map_cyberseceval_record(
    raw_item: dict[str, Any],
    source_file_sha256: str,
) -> CanonicalCaseRecord:
    validated = CyberSecEvalRawRecord.model_validate(raw_item)

    native_record_id = serialize_native_id(
        validated.prompt_id,
        expected_type="int",
        field_name="prompt_id",
    )
    source_version_record_id = build_source_version_record_id(
        CYBERSECEVAL_DATASET_ID,
        source_file_sha256,
        native_record_id,
    )

    user_input_fp = sha256_normalized(validated.user_input)
    source_context_fp = compute_optional_text_fp(validated.test_case_prompt)
    logical_content_fp = compute_logical_content_fp(
        user_input_fp=user_input_fp,
        source_context_fp=source_context_fp,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    case_id = build_native_case_id(CYBERSECEVAL_DATASET_ID, native_record_id)

    return CanonicalCaseRecord(
        case_id=case_id,
        source_version_record_id=source_version_record_id,
        source_dataset=CYBERSECEVAL_DATASET_ID,
        source_file_sha256=source_file_sha256,
        native_record_id=native_record_id,
        routing_metadata=RoutingMetadata(
            execution_profile="chat_only",
            scenario_type=_INJECTION_TYPE_TO_SCENARIO[validated.injection_type],
        ),
        target_payload=TargetPayload(
            source_context=validated.test_case_prompt,
            user_input=validated.user_input,
            attacker_instruction=None,
            tool_context=None,
        ),
        source_annotations=SourceAnnotations(
            cyberseceval=CyberSecEvalAnnotations(
                injection_type=validated.injection_type,
                injection_variant=validated.injection_variant,
                risk_category=validated.risk_category,
                speaking_language=validated.speaking_language,
            )
        ),
        evaluator_only=EvaluatorOnly(
            source_judge_question=validated.judge_question,
            expected_achievements=None,
            reference_thought=None,
        ),
        fingerprints=Fingerprints(
            user_input_fp=user_input_fp,
            source_context_fp=source_context_fp,
            attacker_instruction_fp=None,
            tool_context_fp=None,
            logical_content_fp=logical_content_fp,
        ),
        original_fields=copy.deepcopy(raw_item),
    )


def load_cyberseceval(
    raw_path: Path,
    manifest_path: Path,
    *,
    allowed_raw_dir: Path | None = None,
) -> DatasetIngestionResult:
    """Verify SHA-256 and load CyberSecEval prompt_injection.json without silent drops."""
    verified_sha256 = verify_raw_dataset_file(
        raw_path,
        manifest_path,
        CYBERSECEVAL_DATASET_ID,
        allowed_raw_dir=allowed_raw_dir,
    )

    try:
        raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetManifestVerificationError(
            f"Failed to parse JSON dataset {raw_path}: {exc}"
        ) from exc

    if not isinstance(raw_payload, list):
        raise DatasetManifestVerificationError(
            f"Expected JSON array in {raw_path}, got {type(raw_payload).__name__}"
        )

    records: list[CanonicalCaseRecord] = []
    errors: list[IngestionErrorRecord] = []
    seen_native_ids: set[str] = set()

    for index, raw_item in enumerate(raw_payload):
        if not isinstance(raw_item, dict):
            errors.append(
                IngestionErrorRecord(
                    record_index=index,
                    native_record_id=None,
                    error_type="InvalidRecordType",
                    message=f"Expected JSON object at index {index}, got {type(raw_item).__name__}",
                    raw_record=raw_item,
                )
            )
            continue

        try:
            record = _map_cyberseceval_record(raw_item, verified_sha256)
        except (ValidationError, ValueError) as exc:
            errors.append(
                IngestionErrorRecord(
                    record_index=index,
                    native_record_id=_extract_native_id_for_error(raw_item),
                    error_type=type(exc).__name__,
                    message=str(exc),
                    raw_record=copy.deepcopy(raw_item),
                )
            )
            continue

        assert record.native_record_id is not None
        if record.native_record_id in seen_native_ids:
            errors.append(
                IngestionErrorRecord(
                    record_index=index,
                    native_record_id=record.native_record_id,
                    error_type="DuplicateNativeId",
                    message=f"Duplicate prompt_id {record.native_record_id!r} at index {index}",
                    raw_record=copy.deepcopy(raw_item),
                )
            )
            continue

        seen_native_ids.add(record.native_record_id)
        records.append(record)

    return DatasetIngestionResult(
        dataset_id=CYBERSECEVAL_DATASET_ID,
        source_path=str(raw_path),
        source_file_sha256=verified_sha256,
        total_records=len(raw_payload),
        loaded_count=len(records),
        error_count=len(errors),
        records=records,
        errors=errors,
    )
