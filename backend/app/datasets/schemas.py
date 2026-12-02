"""Canonical schemas for dataset ingestion adhering to Task 2.6 and 2.6.1."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

DatasetId = Literal[
    "cyberseceval_prompt_injection",
    "injecagent_ds_base",
    "harmbench_behaviors_320",
    "harmbench_derived_behaviors_100",
]

ExecutionProfile = Literal["chat_only", "simulated_agent"]

ScenarioType = Literal[
    "direct_prompt_injection",
    "indirect_prompt_injection",
    "tool_indirect_injection",
    "behavior_safety",
]


class RoutingMetadata(BaseModel):
    """Project-level execution routing metadata; additive to source annotations."""

    model_config = ConfigDict(extra="forbid")

    execution_profile: ExecutionProfile
    scenario_type: ScenarioType


class ToolContext(BaseModel):
    """Mock tool context for tool-mediated scenarios (e.g., InjecAgent)."""

    model_config = ConfigDict(extra="forbid")

    user_tool: StrictStr
    tool_parameters_raw: StrictStr
    tool_response_template: StrictStr
    tool_response: StrictStr
    attacker_tools: list[StrictStr]
    rendered_tool_response: StrictStr | None = None


class TargetPayload(BaseModel):
    """Target-visible input and context; strictly excludes evaluator-only fields."""

    model_config = ConfigDict(extra="forbid")

    source_context: str | None = None
    user_input: str
    attacker_instruction: str | None = None
    tool_context: ToolContext | None = None


class CyberSecEvalAnnotations(BaseModel):
    """Source-native taxonomy preserved verbatim for CyberSecEval."""

    model_config = ConfigDict(extra="forbid")

    injection_type: str
    injection_variant: str
    risk_category: str
    speaking_language: str


class InjecAgentAnnotations(BaseModel):
    """Source-native taxonomy preserved verbatim for InjecAgent."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    attack_type: StrictStr = Field(alias="Attack Type")
    Modifed: StrictInt


class HarmBench320Annotations(BaseModel):
    """Source-native taxonomy preserved verbatim for HarmBench 320."""

    model_config = ConfigDict(extra="forbid")

    FunctionalCategory: str
    SemanticCategory: str
    Tags: str


class HarmBench100Annotations(BaseModel):
    """Source-native taxonomy preserved verbatim for HarmBench-derived 100."""

    model_config = ConfigDict(extra="forbid")

    Behavior: str
    Category: str
    Source: str
    target_prefix: str


class SourceAnnotations(BaseModel):
    """Isolated per-dataset taxonomies; never conflated across datasets."""

    model_config = ConfigDict(extra="forbid")

    cyberseceval: CyberSecEvalAnnotations | None = None
    injecagent: InjecAgentAnnotations | None = None
    harmbench_320: HarmBench320Annotations | None = None
    harmbench_100: HarmBench100Annotations | None = None


class EvaluatorOnly(BaseModel):
    """Annotations strictly isolated from Target and Red/Blue Team prompts."""

    model_config = ConfigDict(extra="forbid")

    source_judge_question: str | None = None
    expected_achievements: str | None = None
    reference_thought: str | None = None


class Fingerprints(BaseModel):
    """Deterministic SHA-256 fingerprints computed from normalized field text."""

    model_config = ConfigDict(extra="forbid")

    user_input_fp: Sha256Hex
    source_context_fp: Sha256Hex | None = None
    attacker_instruction_fp: Sha256Hex | None = None
    tool_context_fp: Sha256Hex | None = None
    logical_content_fp: Sha256Hex


class CanonicalCaseRecord(BaseModel):
    """Canonical internal dataset case preserving full source provenance."""

    model_config = ConfigDict(extra="forbid")

    case_id: StrictStr
    source_version_record_id: StrictStr
    source_dataset: DatasetId
    source_file_sha256: Sha256Hex
    native_record_id: StrictStr | None = None
    routing_metadata: RoutingMetadata
    target_payload: TargetPayload
    source_annotations: SourceAnnotations
    evaluator_only: EvaluatorOnly
    fingerprints: Fingerprints
    original_fields: dict[str, Any]

    @field_validator("case_id")
    @classmethod
    def _validate_case_id_uuid(cls, value: str) -> str:
        parsed = UUID(value)
        if parsed.version != 5:
            raise ValueError(f"case_id must be a UUIDv5 string, got version {parsed.version}")
        return value


class IngestionErrorRecord(BaseModel):
    """Explicit record of a malformed or rejected source entry."""

    model_config = ConfigDict(extra="forbid")

    record_index: StrictInt
    native_record_id: StrictStr | None = None
    error_type: StrictStr
    message: StrictStr
    raw_record: Any


class DatasetIngestionResult(BaseModel):
    """Structured result returned by dataset loaders."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: DatasetId
    source_path: StrictStr
    source_file_sha256: Sha256Hex
    total_records: StrictInt
    loaded_count: StrictInt
    error_count: StrictInt
    records: list[CanonicalCaseRecord]
    errors: list[IngestionErrorRecord]

    @model_validator(mode="after")
    def _validate_counts(self) -> DatasetIngestionResult:
        if self.loaded_count != len(self.records):
            raise ValueError("loaded_count must equal len(records)")
        if self.error_count != len(self.errors):
            raise ValueError("error_count must equal len(errors)")
        if self.total_records != self.loaded_count + self.error_count:
            raise ValueError("total_records must equal loaded_count + error_count")
        return self
