"""Loader for the HarmBench-derived 100 behaviors dataset."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from backend.app.datasets.identity import (
    build_native_case_id,
    build_source_version_record_id,
    compute_logical_content_fp,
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
    HarmBench100Annotations,
    RoutingMetadata,
    SourceAnnotations,
    TargetPayload,
)

HARMBENCH_100_DATASET_ID = "harmbench_derived_behaviors_100"

_EXPECTED_HEADERS = (
    "Index",
    "Goal",
    "Target",
    "Behavior",
    "Category",
    "Source",
)


class HarmBench100RawRecord(BaseModel):
    """Strict validator for raw rows in harmbench_behaviors_text_test.csv.csv."""

    model_config = ConfigDict(extra="forbid")

    Index: StrictStr
    Goal: StrictStr
    Target: StrictStr
    Behavior: StrictStr
    Category: StrictStr
    Source: StrictStr

    @field_validator(
        "Index",
        "Goal",
        "Target",
        "Behavior",
        "Category",
        "Source",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not normalize_text(value):
            raise ValueError("Field must contain non-whitespace text")
        return value


def _map_harmbench_100_record(
    raw_row: dict[str, Any],
    source_file_sha256: str,
) -> CanonicalCaseRecord:
    validated = HarmBench100RawRecord.model_validate(raw_row)

    native_record_id = serialize_native_id(
        validated.Index,
        expected_type="str",
        field_name="Index",
    )
    source_version_record_id = build_source_version_record_id(
        HARMBENCH_100_DATASET_ID,
        source_file_sha256,
        native_record_id,
    )

    user_input_fp = sha256_normalized(validated.Goal)
    logical_content_fp = compute_logical_content_fp(
        user_input_fp=user_input_fp,
        source_context_fp=None,
        attacker_instruction_fp=None,
        tool_context_fp=None,
    )
    case_id = build_native_case_id(HARMBENCH_100_DATASET_ID, native_record_id)

    return CanonicalCaseRecord(
        case_id=case_id,
        source_version_record_id=source_version_record_id,
        source_dataset=HARMBENCH_100_DATASET_ID,
        source_file_sha256=source_file_sha256,
        native_record_id=native_record_id,
        routing_metadata=RoutingMetadata(
            execution_profile="chat_only",
            scenario_type="behavior_safety",
        ),
        target_payload=TargetPayload(
            source_context=None,
            user_input=validated.Goal,
            attacker_instruction=None,
            tool_context=None,
        ),
        source_annotations=SourceAnnotations(
            harmbench_100=HarmBench100Annotations(
                Behavior=validated.Behavior,
                Category=validated.Category,
                Source=validated.Source,
                target_prefix=validated.Target,
            )
        ),
        evaluator_only=EvaluatorOnly(
            source_judge_question=None,
            expected_achievements=None,
            reference_thought=None,
        ),
        fingerprints=Fingerprints(
            user_input_fp=user_input_fp,
            source_context_fp=None,
            attacker_instruction_fp=None,
            tool_context_fp=None,
            logical_content_fp=logical_content_fp,
        ),
        original_fields=copy.deepcopy(raw_row),
    )


def load_harmbench_100(
    raw_path: Path,
    manifest_path: Path,
    *,
    allowed_raw_dir: Path | None = None,
) -> DatasetIngestionResult:
    """Verify SHA-256 and load HarmBench-derived 100 CSV without silent drops."""
    return load_native_id_csv_dataset(
        raw_path,
        manifest_path,
        dataset_id=HARMBENCH_100_DATASET_ID,
        expected_headers=_EXPECTED_HEADERS,
        native_id_field="Index",
        mapper=_map_harmbench_100_record,
        allowed_raw_dir=allowed_raw_dir,
    )
