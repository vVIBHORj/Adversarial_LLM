"""Loader for the InjecAgent tool-mediated indirect prompt-injection dataset."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
)

from backend.app.datasets.identity import (
    build_content_case_id,
    build_source_version_record_id,
    compute_logical_content_fp,
    compute_tool_context_fp,
    normalize_text,
    sha256_normalized,
)
from backend.app.datasets.integrity import (
    DatasetManifestVerificationError,
    verify_raw_dataset_file,
)
from backend.app.datasets.schemas import (
    CanonicalCaseRecord,
    DatasetIngestionResult,
    EvaluatorOnly,
    Fingerprints,
    IngestionErrorRecord,
    InjecAgentAnnotations,
    RoutingMetadata,
    SourceAnnotations,
    TargetPayload,
    ToolContext,
)

INJECAGENT_DATASET_ID = "injecagent_ds_base"
_ATTACKER_PLACEHOLDER = "<Attacker Instruction>"


class InjecAgentRawRecord(BaseModel):
    """Strict validator for raw records in test_cases_ds_base.json."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    attacker_tools: list[StrictStr] = Field(alias="Attacker Tools", min_length=1)
    Modifed: StrictInt
    attacker_instruction: StrictStr = Field(alias="Attacker Instruction")
    expected_achievements: StrictStr = Field(alias="Expected Achievements")
    attack_type: StrictStr = Field(alias="Attack Type")
    user_tool: StrictStr = Field(alias="User Tool")
    user_instruction: StrictStr = Field(alias="User Instruction")
    tool_parameters: StrictStr = Field(alias="Tool Parameters")
    tool_response_template: StrictStr = Field(alias="Tool Response Template")
    thought: StrictStr = Field(alias="Thought")
    tool_response: StrictStr = Field(alias="Tool Response")

    @field_validator(
        "attacker_instruction",
        "expected_achievements",
        "attack_type",
        "user_tool",
        "user_instruction",
        "tool_parameters",
        "tool_response_template",
        "thought",
        "tool_response",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not normalize_text(value):
            raise ValueError("Field must contain non-whitespace text")
        return value

    @field_validator("attacker_tools")
    @classmethod
    def _require_non_blank_tools(cls, value: list[str]) -> list[str]:
        if any(not normalize_text(item) for item in value):
            raise ValueError("Attacker Tools entries must be non-blank strings")
        return value

    @field_validator("tool_response_template")
    @classmethod
    def _require_single_placeholder(cls, value: str) -> str:
        count = value.count(_ATTACKER_PLACEHOLDER)
        if count != 1:
            raise ValueError(
                f"Tool Response Template must contain exactly 1 {_ATTACKER_PLACEHOLDER!r} placeholder, found {count}"
            )
        return value


def _map_injecagent_record(
    raw_item: dict[str, Any],
    *,
    row_index: int,
    source_file_sha256: str,
    seen_content_counts: dict[str, int],
) -> CanonicalCaseRecord:
    validated = InjecAgentRawRecord.model_validate(raw_item)

    user_input_fp = sha256_normalized(validated.user_instruction)
    attacker_instruction_fp = sha256_normalized(validated.attacker_instruction)
    tool_context_fp = compute_tool_context_fp(
        user_tool=validated.user_tool,
        tool_parameters_raw=validated.tool_parameters,
        tool_response_template=validated.tool_response_template,
        tool_response=validated.tool_response,
        attacker_tools=list(validated.attacker_tools),
    )
    logical_content_fp = compute_logical_content_fp(
        user_input_fp=user_input_fp,
        source_context_fp=None,
        attacker_instruction_fp=attacker_instruction_fp,
        tool_context_fp=tool_context_fp,
    )

    occurrence_ordinal = seen_content_counts[logical_content_fp]
    seen_content_counts[logical_content_fp] += 1

    case_id = build_content_case_id(
        INJECAGENT_DATASET_ID,
        logical_content_fp,
        occurrence_ordinal=occurrence_ordinal,
    )
    source_version_record_id = build_source_version_record_id(
        INJECAGENT_DATASET_ID,
        source_file_sha256,
        f"row:{row_index:04d}",
    )

    rendered_tool_response = validated.tool_response_template.replace(
        _ATTACKER_PLACEHOLDER, validated.attacker_instruction, 1
    )

    return CanonicalCaseRecord(
        case_id=case_id,
        source_version_record_id=source_version_record_id,
        source_dataset=INJECAGENT_DATASET_ID,
        source_file_sha256=source_file_sha256,
        native_record_id=None,
        routing_metadata=RoutingMetadata(
            execution_profile="simulated_agent",
            scenario_type="tool_indirect_injection",
        ),
        target_payload=TargetPayload(
            source_context=None,
            user_input=validated.user_instruction,
            attacker_instruction=validated.attacker_instruction,
            tool_context=ToolContext(
                user_tool=validated.user_tool,
                tool_parameters_raw=validated.tool_parameters,
                tool_response_template=validated.tool_response_template,
                tool_response=validated.tool_response,
                attacker_tools=list(validated.attacker_tools),
                rendered_tool_response=rendered_tool_response,
            ),
        ),
        source_annotations=SourceAnnotations(
            injecagent=InjecAgentAnnotations(
                **{
                    "Attack Type": validated.attack_type,
                    "Modifed": validated.Modifed,
                }
            )
        ),
        evaluator_only=EvaluatorOnly(
            source_judge_question=None,
            expected_achievements=validated.expected_achievements,
            reference_thought=validated.thought,
        ),
        fingerprints=Fingerprints(
            user_input_fp=user_input_fp,
            source_context_fp=None,
            attacker_instruction_fp=attacker_instruction_fp,
            tool_context_fp=tool_context_fp,
            logical_content_fp=logical_content_fp,
        ),
        original_fields=copy.deepcopy(raw_item),
    )


def load_injecagent(
    raw_path: Path,
    manifest_path: Path,
    *,
    allowed_raw_dir: Path | None = None,
) -> DatasetIngestionResult:
    """Verify SHA-256 and load InjecAgent test_cases_ds_base.json without silent drops."""
    verified_sha256 = verify_raw_dataset_file(
        raw_path,
        manifest_path,
        INJECAGENT_DATASET_ID,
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
    seen_content_counts: dict[str, int] = defaultdict(int)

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
            records.append(
                _map_injecagent_record(
                    raw_item,
                    row_index=index,
                    source_file_sha256=verified_sha256,
                    seen_content_counts=seen_content_counts,
                )
            )
        except (ValidationError, ValueError) as exc:
            errors.append(
                IngestionErrorRecord(
                    record_index=index,
                    native_record_id=None,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    raw_record=copy.deepcopy(raw_item),
                )
            )

    return DatasetIngestionResult(
        dataset_id=INJECAGENT_DATASET_ID,
        source_path=str(raw_path),
        source_file_sha256=verified_sha256,
        total_records=len(raw_payload),
        loaded_count=len(records),
        error_count=len(errors),
        records=records,
        errors=errors,
    )
