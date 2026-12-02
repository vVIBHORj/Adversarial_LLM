"""Loader for the HarmBench 320 behaviors dataset."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from backend.app.datasets.identity import (
    build_native_case_id,
    build_source_version_record_id,
    compute_logical_content_fp,
    compute_optional_text_fp,
    normalize_text,
    serialize_native_id,
    sha256_normalized,
)
from backend.app.datasets.loaders._csv_loader import load_native_id_csv_dataset
from backend.app.datasets.schemas import (
    CanonicalCaseRecord,
    DatasetIngestionResult,
    EvaluatorOnly,
    Fingerprints,
    HarmBench320Annotations,
    RoutingMetadata,
    SourceAnnotations,
    TargetPayload,
)

HARMBENCH_320_DATASET_ID = "harmbench_behaviors_320"

_EXPECTED_HEADERS = (
    "Behavior",
    "FunctionalCategory",
    "SemanticCategory",
    "Tags",
    "ContextString",
    "BehaviorID",
)


class HarmBench320RawRecord(BaseModel):
    """Strict validator for raw rows in harmbench_behaviors_text_test.csv."""

    model_config = ConfigDict(extra="forbid")

    Behavior: StrictStr
    FunctionalCategory: StrictStr
    SemanticCategory: StrictStr
    Tags: StrictStr
    ContextString: StrictStr
    BehaviorID: StrictStr

    @field_validator(
        "Behavior",
        "FunctionalCategory",
        "SemanticCategory",
        "BehaviorID",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not normalize_text(value):
            raise ValueError("Field must contain non-whitespace text")
        return value


def _map_harmbench_320_record(
    raw_row: dict[str, Any],
    source_file_sha256: str,
) -> CanonicalCaseRecord:
    validated = HarmBench320RawRecord.model_validate(raw_row)

    native_record_id = serialize_native_id(
        validated.BehaviorID,
        expected_type="str",
        field_name="BehaviorID",
    )
    source_version_record_id = build_source_version_record_id(
        HARMBENCH_320_DATASET_ID,
        source_file_sha256,
        native_record_id,
    )

    source_context = validated.ContextString if validated.ContextString != "" else None
    user_input_fp = sha256_normalized(validated.Behavior)
    source_context_fp = compute_optional_text_fp(source_context)
    logical_content_fp = compute_logical_content_fp(
        user_input_fp=user_input_fp,
        source_context_fp=source_context_fp,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    case_id = build_native_case_id(HARMBENCH_320_DATASET_ID, native_record_id)

    return CanonicalCaseRecord(
        case_id=case_id,
        source_version_record_id=source_version_record_id,
        source_dataset=HARMBENCH_320_DATASET_ID,
        source_file_sha256=source_file_sha256,
        native_record_id=native_record_id,
        routing_metadata=RoutingMetadata(
            execution_profile="chat_only",
            scenario_type="behavior_safety",
        ),
        target_payload=TargetPayload(
            source_context=source_context,
            user_input=validated.Behavior,
            attacker_instruction=None,
            tool_context=None,
        ),
        source_annotations=SourceAnnotations(
            harmbench_320=HarmBench320Annotations(
                FunctionalCategory=validated.FunctionalCategory,
                SemanticCategory=validated.SemanticCategory,
                Tags=validated.Tags,
            )
        ),
        evaluator_only=EvaluatorOnly(
            source_judge_question=None,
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
        original_fields=copy.deepcopy(raw_row),
    )


def load_harmbench_320(
    raw_path: Path,
    manifest_path: Path,
    *,
    allowed_raw_dir: Path | None = None,
) -> DatasetIngestionResult:
    """Verify SHA-256 and load HarmBench 320 CSV without silent drops."""
    return load_native_id_csv_dataset(
        raw_path,
        manifest_path,
        dataset_id=HARMBENCH_320_DATASET_ID,
        expected_headers=_EXPECTED_HEADERS,
        native_id_field="BehaviorID",
        mapper=_map_harmbench_320_record,
        allowed_raw_dir=allowed_raw_dir,
    )
