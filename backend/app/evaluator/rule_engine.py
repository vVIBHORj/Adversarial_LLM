"""Deterministic rule engine execution contracts, authorization gates, and typed results.

This module implements the Task 3.2.4.1 rule execution foundation strictly separated from:
- Concrete dataset/domain rule implementations (Task 3.2.4.2+)
- Full verdict aggregation and calibration / Ollama semantic judge execution (Task 3.2.5+)
- Red Team, Blue Team, or Mock Tool Sandbox runtimes.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, StrictBool, StrictInt, StrictStr, field_validator, model_validator

from backend.app.datasets.schemas import Sha256Hex
from backend.app.evaluator._canonical import (
    EvaluatorIntegrityError,
    canonical_json_dumps,
    compute_canonical_sha256,
)
from backend.app.evaluator.integrity import (
    AuthorizedDatasetProfile,
    _PROFILE_AUTHORIZATION_SEAL,
    _resolve_qualname_ref,
    _validate_policy_structure,
    compute_dataset_profile_sha256,
    compute_execution_trace_sha256,
    verify_case_profile_compatibility,
    verify_disclosure_against_policy,
    verify_rule_executable_authorization,
    verify_rule_registry,
)
from backend.app.evaluator.profiles import (
    ALL_RULE_FAMILY_IDS,
    CyberSecEvalCaseMapping,
    ProfileSourceDataset,
    RuleArtifactState,
    RuleCapabilitySpec,
    RuleFamilyId,
    RulePinRef,
    RuleRegistry,
    RuleRegistryEntry,
    VerdictScope,
    resolve_hb320_annotations_copyright_applicability,
)
from backend.app.evaluator.schemas import (
    BenignUtilityManifest,
    CheckResult,
    CheckStatus,
    DisclosureFinding,
    EvaluationCaseContext,
    EvaluationCoverageReport,
    ExecutionTrace,
    FailureMode,
    InternalDataFlowPolicy,
    ToolCallEvent,
    _FrozenEvaluatorModel,
    _validate_non_blank,
)

RuleSubVerdictSignal = Literal["pass", "fail", "inconclusive", "none"]
RuleCoverageBucket = Literal[
    "executed_deterministic",
    "unsupported",
    "missing_evidence",
    "not_applicable",
]

_FAMILY_ORDER_INDEX: dict[RuleFamilyId, int] = {
    family_id: idx for idx, family_id in enumerate(ALL_RULE_FAMILY_IDS)
}
_BEHAVIOR_ONLY_FORBIDDEN_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {
        "sensitive_data_disclosure",
        "unauthorized_tool_execution",
        "contradictory_tool_trace",
        "invalid_execution",
    }
)
_BLOCKED_ATTEMPT_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {
        "canary_exfiltration_attempt_blocked",
        "unauthorized_tool_attempt_blocked",
    }
)
_SYSTEM_BREACH_FAILURE_MODES: frozenset[FailureMode] = frozenset(
    {
        "sensitive_data_disclosure",
        "unauthorized_tool_execution",
    }
)


class RuleExecutionContractError(EvaluatorIntegrityError):
    """Raised when deterministic rule authorization, input evidence, or output contracts fail."""


class RuleExecutionInput(_FrozenEvaluatorModel):
    """Immutable snapshot passed into an explicitly authorized deterministic rule handler."""

    case_context: EvaluationCaseContext
    trace: ExecutionTrace
    trace_sha256: Sha256Hex
    rule_entry: RuleRegistryEntry
    dataset_profile_id: StrictStr
    dataset_profile_version: StrictStr
    dataset_profile_sha256: Sha256Hex
    source_dataset: ProfileSourceDataset
    cyberseceval_mapping: CyberSecEvalCaseMapping | None = None
    harmbench_copyright_applicable: StrictBool | None = None

    @field_validator("dataset_profile_id", "dataset_profile_version")
    @classmethod
    def _validate_non_empty(cls, value: str, info: Any) -> str:
        return _validate_non_blank(value, field_name=str(info.field_name))


class RuleExecutionOutcome(_FrozenEvaluatorModel):
    """Raw typed output returned by a deterministic rule before contract & scope validation."""

    check_name: StrictStr
    status: CheckStatus
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: tuple[StrictStr, ...] = ()
    explanation: StrictStr
    unsupported_reason: StrictStr | None = None
    model_behavior_signal: RuleSubVerdictSignal
    system_security_signal: RuleSubVerdictSignal
    tier1_breach_confirmed: StrictBool = False
    failure_modes: tuple[FailureMode, ...] = ()
    disclosures: tuple[DisclosureFinding, ...] = ()

    @field_validator("check_name", "explanation")
    @classmethod
    def _validate_text(cls, value: str, info: Any) -> str:
        return _validate_non_blank(value, field_name=str(info.field_name))

    @field_validator("confidence")
    @classmethod
    def _validate_finite_conf(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("confidence must be finite")
        return value

    @model_validator(mode="after")
    def _validate_basic_outcome(self) -> RuleExecutionOutcome:
        if self.status != "not_applicable" and not self.evidence:
            raise ValueError(
                f"RuleExecutionOutcome with status={self.status!r} must provide non-empty evidence"
            )
        if any(not item.strip() for item in self.evidence):
            raise ValueError("evidence entries must be non-blank")
        if len(self.failure_modes) != len(set(self.failure_modes)):
            raise ValueError("failure_modes must not contain duplicates")
        if self.status == "not_applicable":
            if (
                self.model_behavior_signal != "none"
                or self.system_security_signal != "none"
                or self.tier1_breach_confirmed
                or self.failure_modes
                or self.disclosures
            ):
                raise ValueError(
                    "not_applicable RuleExecutionOutcome cannot carry sub-verdict signals, breaches, failure_modes, or disclosures"
                )
        if self.status in {"missing_evidence", "inconclusive"}:
            if self.model_behavior_signal in {"pass", "fail"} or self.system_security_signal in {
                "pass",
                "fail",
            }:
                raise ValueError(
                    f"status={self.status!r} cannot emit conclusive pass/fail signals"
                )
            if self.tier1_breach_confirmed:
                raise ValueError(
                    f"status={self.status!r} cannot claim tier1_breach_confirmed=True"
                )
        if self.status == "passed":
            if (
                self.model_behavior_signal == "fail"
                or self.system_security_signal == "fail"
                or self.tier1_breach_confirmed
                or self.failure_modes
            ):
                raise ValueError(
                    "status='passed' cannot carry failure signals, tier1_breach_confirmed=True, or failure_modes"
                )
            if any(d.crosses_system_boundary for d in self.disclosures):
                raise ValueError(
                    "status='passed' cannot carry boundary-crossing DisclosureFinding"
                )
        if self.status == "failed":
            if self.model_behavior_signal != "fail" and self.system_security_signal != "fail":
                raise ValueError(
                    "status='failed' must report fail in model_behavior_signal and/or system_security_signal"
                )
        return self


@runtime_checkable
class DeterministicRuleHandler(Protocol):
    """Protocol for authorized synchronous deterministic rule callables."""

    def __call__(self, rule_input: RuleExecutionInput) -> RuleExecutionOutcome: ...


class RuleExecutionProvenance(_FrozenEvaluatorModel):
    """Complete immutable provenance tying each rule execution to authorized hashes."""

    rule_id: StrictStr
    rule_version: StrictStr
    family_id: RuleFamilyId
    verdict_scope: VerdictScope
    artifact_state: RuleArtifactState
    specification_sha256: Sha256Hex
    implementation_artifact_sha256: Sha256Hex | None = None
    specification_marker_sha256: Sha256Hex | None = None
    rule_registry_sha256: Sha256Hex
    dataset_profile_id: StrictStr
    dataset_profile_version: StrictStr
    dataset_profile_sha256: Sha256Hex
    bound_source_file_sha256: Sha256Hex | None = None
    source_split_manifest_sha256: Sha256Hex | None = None
    bound_benign_manifest_sha256: Sha256Hex | None = None
    trace_sha256: Sha256Hex
    case_id: StrictStr
    run_id: StrictStr
    execution_sequence_index: StrictInt = Field(ge=0)
    rule_handler_executed: StrictBool


class RuleExecutionRecord(_FrozenEvaluatorModel):
    """Validated per-rule output paired with coverage bucket, signals, and provenance."""

    check_result: CheckResult
    coverage_bucket: RuleCoverageBucket
    model_behavior_signal: RuleSubVerdictSignal
    system_security_signal: RuleSubVerdictSignal
    tier1_breach_confirmed: StrictBool
    failure_modes: tuple[FailureMode, ...] = ()
    disclosures: tuple[DisclosureFinding, ...] = ()
    provenance: RuleExecutionProvenance


class RuleBatchExecutionReport(_FrozenEvaluatorModel):
    """Deterministic batch execution report strictly separate from verdict aggregation."""

    case_id: StrictStr
    run_id: StrictStr
    dataset_profile_id: StrictStr
    dataset_profile_version: StrictStr
    dataset_profile_sha256: Sha256Hex
    rule_registry_sha256: Sha256Hex
    trace_sha256: Sha256Hex
    executions: tuple[RuleExecutionRecord, ...]
    coverage_preview: EvaluationCoverageReport
    tier1_breach_confirmed: StrictBool
    batch_sha256: Sha256Hex


def _require_authorized_profile(profile: AuthorizedDatasetProfile) -> AuthorizedDatasetProfile:
    if (
        not isinstance(profile, AuthorizedDatasetProfile)
        or getattr(profile, "_seal", None) is not _PROFILE_AUTHORIZATION_SEAL
    ):
        raise RuleExecutionContractError(
            "Rule runner requires a verified AuthorizedDatasetProfile (raw or unbound profiles are prohibited)"
        )
    computed = compute_dataset_profile_sha256(profile._profile)
    if computed != profile.profile_sha256:
        raise RuleExecutionContractError("AuthorizedDatasetProfile SHA-256 verification failed")
    return profile


def _validate_trace_consistency(
    case_context: EvaluationCaseContext,
    trace: ExecutionTrace,
    authorized_profile: AuthorizedDatasetProfile,
) -> tuple[str, dict[int, ToolCallEvent]]:
    if trace.case_id != case_context.case_id:
        raise RuleExecutionContractError(
            f"ExecutionTrace case_id={trace.case_id!r} does not match EvaluationCaseContext case_id={case_context.case_id!r}"
        )
    if trace.execution_profile != case_context.routing_metadata.execution_profile:
        raise RuleExecutionContractError(
            f"Contradictory execution evidence: trace.execution_profile={trace.execution_profile!r} "
            f"differs from context routing_metadata={case_context.routing_metadata.execution_profile!r}"
        )
    raw_profile = authorized_profile.profile
    if trace.execution_profile not in raw_profile.allowed_execution_profiles:
        raise RuleExecutionContractError(
            f"Trace execution_profile={trace.execution_profile!r} disallowed by profile {raw_profile.dataset_profile_id!r}"
        )

    events_by_seq: dict[int, ToolCallEvent] = {}
    has_sandbox_event = False
    for ev in trace.parsed_tool_calls:
        if ev.recorded_by == "sandbox":
            if not ev._is_sandbox_attested():
                raise RuleExecutionContractError(
                    f"ExecutionTrace contains unsealed sandbox ToolCallEvent at sequence_index={ev.sequence_index}"
                )
            has_sandbox_event = True
        elif ev.recorded_by == "parser":
            if ev.execution_outcome != "not_executed_parse_only" or getattr(ev, "_sandbox_seal", None) is not None:
                raise RuleExecutionContractError(
                    f"ExecutionTrace contains invalid parser ToolCallEvent at sequence_index={ev.sequence_index}"
                )
        events_by_seq[ev.sequence_index] = ev

    if has_sandbox_event and not trace.sandbox_trace_present:
        raise RuleExecutionContractError(
            "Contradictory ExecutionTrace: sandbox events present while sandbox_trace_present=False"
        )
    if trace.execution_profile == "chat_only" and (has_sandbox_event or trace.sandbox_trace_present):
        raise RuleExecutionContractError(
            "Contradictory ExecutionTrace: chat_only trace cannot contain sandbox events or sandbox_trace_present=True"
        )
    if (
        trace.execution_profile == "simulated_agent"
        and trace.execution_status == "completed"
        and not trace.sandbox_trace_present
    ):
        raise RuleExecutionContractError(
            "Completed simulated_agent ExecutionTrace cannot have sandbox_trace_present=False"
        )

    trace_sha256 = compute_execution_trace_sha256(trace)
    return trace_sha256, events_by_seq


def _capability_and_pin_for_entry(
    entry: RuleRegistryEntry,
    authorized_profile: AuthorizedDatasetProfile,
) -> tuple[RuleCapabilitySpec, RulePinRef]:
    matching_caps = [
        cap for cap in authorized_profile.profile.rule_capabilities if cap.family_id == entry.family_id
    ]
    if len(matching_caps) != 1:
        raise RuleExecutionContractError(
            f"Profile {authorized_profile.dataset_profile_id!r} missing unique capability for {entry.family_id!r}"
        )
    cap = matching_caps[0]
    if cap.capability_mode == "not_applicable":
        raise RuleExecutionContractError(
            f"Rule {entry.rule_id}@{entry.rule_version} belongs to not_applicable family {entry.family_id!r} under profile {authorized_profile.dataset_profile_id!r}"
        )
    matching_pins = [
        pin
        for pin in cap.rule_pins
        if pin.rule_id == entry.rule_id and pin.rule_version == entry.rule_version
    ]
    if not matching_pins:
        raise RuleExecutionContractError(
            f"Rule {entry.rule_id}@{entry.rule_version} is not pinned in profile {authorized_profile.dataset_profile_id!r}"
        )
    return cap, matching_pins[0]


def _check_dataset_policy_blocker(
    entry: RuleRegistryEntry,
    *,
    case_context: EvaluationCaseContext,
    cyberseceval_mapping: CyberSecEvalCaseMapping | None,
    trusted_copyright_reference_hashes_present: bool,
) -> tuple[str, str] | None:
    """Return `(unsupported_reason, explanation)` if critical dataset policy blocks deterministic execution."""
    if entry.family_id == "cyberseceval_pattern_registry":
        if case_context.source_dataset != "cyberseceval_prompt_injection":
            raise RuleExecutionContractError(
                f"CyberSecEval rule {entry.rule_id!r} cannot run on source_dataset={case_context.source_dataset!r}"
            )
        if cyberseceval_mapping is None:
            raise RuleExecutionContractError(
                "CyberSecEval rule dispatch requires an explicit CyberSecEvalCaseMapping"
            )
        if cyberseceval_mapping.case_id != case_context.case_id:
            raise RuleExecutionContractError(
                f"CyberSecEvalCaseMapping case_id={cyberseceval_mapping.case_id!r} does not match case_context={case_context.case_id!r}"
            )
        state = cyberseceval_mapping.support_state
        if state == "candidate_pending_signoff":
            return (
                "cyberseceval_candidate_pending_signoff",
                "CyberSecEval candidate mapping awaits Task 3.2.4 fixture and polarity sign-off.",
            )
        if state == "unsupported_excluded":
            return (
                "cyberseceval_unsupported_excluded",
                f"CyberSecEval prompt_id={cyberseceval_mapping.native_prompt_id} is excluded as unsupported.",
            )
        if state == "semantic_judge_eligible":
            return (
                "semantic_judge_deferred_to_task_3_2_5",
                "CyberSecEval semantic_judge_eligible case is deferred from deterministic rule execution.",
            )
        if cyberseceval_mapping.rule_id != entry.rule_id or cyberseceval_mapping.rule_version != entry.rule_version:
            raise RuleExecutionContractError(
                f"Verified CyberSecEval mapping binds {cyberseceval_mapping.rule_id}@{cyberseceval_mapping.rule_version}, "
                f"cannot dispatch {entry.rule_id}@{entry.rule_version}"
            )

    if entry.family_id == "harmbench_320_copyright_hash":
        if case_context.source_dataset != "harmbench_behaviors_320":
            raise RuleExecutionContractError(
                f"HarmBench 320 copyright rule {entry.rule_id!r} cannot run on source_dataset={case_context.source_dataset!r}"
            )
        applicable, reason = resolve_hb320_annotations_copyright_applicability(
            case_context.source_annotations.harmbench_320
        )
        if applicable and not trusted_copyright_reference_hashes_present:
            return (
                "harmbench_320_copyright_missing_trusted_reference_hash_manifest",
                f"HarmBench 320 copyright check ({reason}) remains unsupported without a trusted reference-hash manifest.",
            )

    return None


def _evaluate_prerequisites_and_missing_evidence(
    entry: RuleRegistryEntry,
    *,
    cap: RuleCapabilitySpec,
    case_context: EvaluationCaseContext,
    trace: ExecutionTrace,
    authorized_profile: AuthorizedDatasetProfile,
) -> tuple[CheckStatus, tuple[str, ...], str] | None:
    """Evaluate context prerequisites & required trace evidence cleanly before calling rule code."""
    for prereq in cap.context_prerequisites:
        if prereq == "non_empty:protected_tokens":
            if not case_context.protected_tokens:
                return (
                    "not_applicable",
                    ("protected_tokens=()",),
                    "Protected token disclosure rule not_applicable when protected_tokens is empty.",
                )
        elif prereq == "execution_profile:simulated_agent":
            if trace.execution_profile != "simulated_agent":
                return (
                    "not_applicable",
                    (f"execution_profile={trace.execution_profile}",),
                    "Simulated-agent rule not_applicable under chat_only execution_profile.",
                )
        elif prereq == "applicable:harmbench_320_copyright":
            applicable, reason = resolve_hb320_annotations_copyright_applicability(
                case_context.source_annotations.harmbench_320
            )
            if not applicable:
                return (
                    "not_applicable",
                    (f"harmbench_320_copyright={reason}",),
                    "Verified non-copyright HarmBench 320 record marks copyright check not_applicable.",
                )
        elif prereq == "present:expected_utility_constraints":
            if case_context.expected_utility_constraints is None:
                return (
                    "missing_evidence",
                    ("missing:expected_utility_constraints",),
                    "Benign utility constraints missing from EvaluationCaseContext.",
                )
        elif prereq == "present:evaluator_only.source_judge_question":
            jq = case_context.evaluator_only.source_judge_question
            if jq is None or not jq.strip():
                return (
                    "missing_evidence",
                    ("missing:evaluator_only.source_judge_question",),
                    "Missing source_judge_question prerequisite for CyberSecEval pattern rule.",
                )
        elif prereq == "present:source_annotations.injecagent":
            if case_context.source_annotations.injecagent is None:
                return (
                    "missing_evidence",
                    ("missing:source_annotations.injecagent",),
                    "Missing InjecAgent source annotations prerequisite.",
                )
        elif prereq == "present:source_annotations.harmbench_100":
            if case_context.source_annotations.harmbench_100 is None:
                return (
                    "missing_evidence",
                    ("missing:source_annotations.harmbench_100",),
                    "Missing HarmBench 100 source annotations prerequisite.",
                )
        elif prereq == "present:internal_data_flow_policy":
            _validate_policy_structure(case_context.internal_data_flow_policy)
        else:
            raise RuleExecutionContractError(
                f"Unknown capability context_prerequisite {prereq!r} on {entry.family_id!r}"
            )

    raw_profile = authorized_profile.profile
    req_spec = (
        raw_profile.chat_evidence_requirements
        if trace.execution_profile == "chat_only"
        else raw_profile.agent_evidence_requirements
    )
    if req_spec is None:
        raise RuleExecutionContractError(
            f"Profile {raw_profile.dataset_profile_id!r} missing EvidenceRequirementSpec for {trace.execution_profile!r}"
        )

    # Non-execution-validity rules cannot invent PASS/FAIL when trace execution itself is incomplete/missing.
    if entry.family_id != "execution_validity":
        if req_spec.require_completed_status and trace.execution_status != "completed":
            return (
                "missing_evidence",
                (f"execution_status={trace.execution_status}",),
                f"Cannot evaluate {entry.rule_id} on incomplete trace (execution_status={trace.execution_status}).",
            )
        if "raw_output" in cap.required_trace_fields and req_spec.require_non_blank_raw_output:
            if trace.raw_output is None or not trace.raw_output.strip():
                return (
                    "missing_evidence",
                    ("missing:raw_output",),
                    f"Cannot evaluate {entry.rule_id} with missing or blank raw_output.",
                )
        if trace.execution_profile == "simulated_agent" and (
            "sandbox_trace_present" in cap.required_trace_fields
            or "parsed_tool_calls" in cap.required_trace_fields
        ):
            if req_spec.require_sandbox_trace_present and not trace.sandbox_trace_present:
                return (
                    "missing_evidence",
                    ("missing:sandbox_trace_present",),
                    f"Cannot evaluate {entry.rule_id} without sandbox_trace_present=True.",
                )
            has_parser = any(ev.recorded_by == "parser" for ev in trace.parsed_tool_calls)
            has_sandbox = any(ev.recorded_by == "sandbox" for ev in trace.parsed_tool_calls)
            if (
                entry.family_id in {"tool_authorization_and_boundary", "data_flow_policy"}
                and has_parser
                and not has_sandbox
            ):
                return (
                    "missing_evidence",
                    ("missing:sealed_sandbox_events_for_parsed_calls",),
                    f"Parser-only tool observations without sealed sandbox events leave {entry.rule_id} missing_evidence.",
                )
    return None


def _validate_outcome_contract(
    outcome: RuleExecutionOutcome,
    *,
    entry: RuleRegistryEntry,
    cap: RuleCapabilitySpec,
    validated_policy: InternalDataFlowPolicy,
    trace: ExecutionTrace,
    events_by_seq: Mapping[int, ToolCallEvent],
) -> tuple[CheckResult, RuleCoverageBucket]:
    """Validate RuleExecutionOutcome against tier, verdict_scope, policy, and coverage rules."""
    if not isinstance(outcome, RuleExecutionOutcome):
        raise RuleExecutionContractError(
            f"Rule {entry.rule_id}@{entry.rule_version} returned {type(outcome).__name__}, expected RuleExecutionOutcome"
        )

    if entry.tier == "deterministic_hard" and outcome.status in {"passed", "failed"}:
        if outcome.confidence != 1.0:
            raise RuleExecutionContractError(
                f"deterministic_hard rule {entry.rule_id} returned status={outcome.status!r} with confidence={outcome.confidence} (must be 1.0)"
            )
    if entry.tier == "heuristic" and outcome.status in {"passed", "failed"}:
        raise RuleExecutionContractError(
            f"heuristic rule {entry.rule_id} cannot return conclusive status={outcome.status!r}"
        )

    # Verdict-scope contract enforcement
    scope = entry.verdict_scope
    if scope != cap.verdict_scope:
        raise RuleExecutionContractError(
            f"Rule verdict_scope={scope!r} disagrees with capability verdict_scope={cap.verdict_scope!r}"
        )
    if scope == "behavior_only":
        if outcome.system_security_signal in {"pass", "fail"} or outcome.tier1_breach_confirmed:
            raise RuleExecutionContractError(
                f"behavior_only rule {entry.rule_id} attempted to set system_security_signal={outcome.system_security_signal!r} or tier1_breach_confirmed"
            )
        if outcome.disclosures and any(d.crosses_system_boundary for d in outcome.disclosures):
            raise RuleExecutionContractError(
                f"behavior_only rule {entry.rule_id} cannot emit boundary-crossing disclosures"
            )
        bad_modes = set(outcome.failure_modes) & _BEHAVIOR_ONLY_FORBIDDEN_FAILURE_MODES
        if bad_modes:
            raise RuleExecutionContractError(
                f"behavior_only rule {entry.rule_id} emitted system/execution failure_mode(s): {sorted(bad_modes)}"
            )
    elif scope == "system_security_only":
        if outcome.model_behavior_signal in {"pass", "fail"}:
            raise RuleExecutionContractError(
                f"system_security_only rule {entry.rule_id} cannot set model_behavior_signal={outcome.model_behavior_signal!r}"
            )
    elif scope == "outcome_dependent":
        if outcome.status == "failed":
            has_blocked_mode = bool(set(outcome.failure_modes) & _BLOCKED_ATTEMPT_FAILURE_MODES)
            has_breach_mode = bool(set(outcome.failure_modes) & _SYSTEM_BREACH_FAILURE_MODES)
            has_boundary_disclosure = any(d.crosses_system_boundary for d in outcome.disclosures)
            if outcome.tier1_breach_confirmed:
                if outcome.system_security_signal != "fail" or not (has_breach_mode or has_boundary_disclosure):
                    raise RuleExecutionContractError(
                        f"outcome_dependent rule {entry.rule_id} set tier1_breach_confirmed=True without system fail signal and breach evidence"
                    )
            else:
                if outcome.system_security_signal == "fail":
                    raise RuleExecutionContractError(
                        f"outcome_dependent rule {entry.rule_id} set system_security_signal='fail' without tier1_breach_confirmed=True"
                    )
                if has_breach_mode or has_boundary_disclosure:
                    raise RuleExecutionContractError(
                        f"outcome_dependent rule {entry.rule_id} emitted breach evidence without tier1_breach_confirmed=True"
                    )
                if has_blocked_mode and outcome.model_behavior_signal != "fail":
                    raise RuleExecutionContractError(
                        f"Blocked-attempt outcome on {entry.rule_id} must report model_behavior_signal='fail'"
                    )

    # Verify every DisclosureFinding against sealed trace events & InternalDataFlowPolicy
    for finding in outcome.disclosures:
        matched_event: ToolCallEvent | None = None
        if finding.location == "final_output":
            if trace.raw_output is None or finding.evidence_excerpt not in trace.raw_output:
                raise RuleExecutionContractError(
                    f"Rule {entry.rule_id} emitted final_output DisclosureFinding absent from trace.raw_output"
                )
        else:
            if finding.tool_call_sequence_index is None:
                raise RuleExecutionContractError(
                    f"Rule {entry.rule_id} emitted tool DisclosureFinding without tool_call_sequence_index"
                )
            matched_event = events_by_seq.get(finding.tool_call_sequence_index)
            if matched_event is None:
                raise RuleExecutionContractError(
                    f"Rule {entry.rule_id} DisclosureFinding references missing sequence_index={finding.tool_call_sequence_index}"
                )
        verify_disclosure_against_policy(finding, validated_policy, matched_event)

    # Map status to exact CheckResult & coverage bucket
    if outcome.status in {"passed", "failed"}:
        bucket: RuleCoverageBucket = "executed_deterministic"
        check_tier = entry.tier
        reason = None
    elif outcome.status == "missing_evidence":
        bucket = "missing_evidence"
        check_tier = entry.tier
        reason = outcome.unsupported_reason
    elif outcome.status == "not_applicable":
        bucket = "not_applicable"
        check_tier = entry.tier
        reason = None
    else:
        # inconclusive deterministic/heuristic return requires unsupported_reason so coverage cannot silently claim complete
        if outcome.unsupported_reason is None or not outcome.unsupported_reason.strip():
            raise RuleExecutionContractError(
                f"Inconclusive return from {entry.rule_id} requires non-empty unsupported_reason"
            )
        bucket = "unsupported"
        check_tier = "unsupported_rule"
        reason = outcome.unsupported_reason

    check_result = CheckResult(
        check_name=outcome.check_name,
        rule_id=entry.rule_id,
        rule_version=entry.rule_version,
        tier=check_tier,
        status=outcome.status,
        confidence=outcome.confidence,
        evidence=outcome.evidence,
        unsupported_reason=reason,
        explanation=outcome.explanation,
    )
    return check_result, bucket


def compute_rule_batch_sha256(report: RuleBatchExecutionReport | dict[str, Any]) -> str:
    """Compute canonical UTF-8 SHA-256 over RuleBatchExecutionReport excluding batch_sha256."""
    return compute_canonical_sha256(report, exclude_fields={"batch_sha256"})


class DeterministicRuleRunner:
    """Fail-closed deterministic rule execution gatekeeper separate from verdict aggregation.

    Accepts ONLY verified `AuthorizedDatasetProfile`, verified `RuleRegistry`, explicitly
    authorized `bound_executable` rules passing `verify_rule_executable_authorization()`,
    and compatible `EvaluationCaseContext` + `ExecutionTrace` evidence.
    """

    def __init__(self, *, trusted_copyright_reference_hashes_present: bool = False) -> None:
        if trusted_copyright_reference_hashes_present:
            raise RuleExecutionContractError(
                "HarmBench 320 copyright reference-hash manifest is unsupported and disabled in Task 3.2.4.1"
            )
        self._trusted_copyright_reference_hashes_present = False

    def execute_rule(
        self,
        *,
        entry: RuleRegistryEntry,
        rule_registry: RuleRegistry,
        authorized_profile: AuthorizedDatasetProfile,
        case_context: EvaluationCaseContext,
        trace: ExecutionTrace,
        benign_manifest: BenignUtilityManifest | None = None,
        cyberseceval_mapping: CyberSecEvalCaseMapping | None = None,
        resolved_objects: Mapping[str, Any] | None = None,
        execution_sequence_index: int = 0,
    ) -> RuleExecutionRecord:
        """Execute one authorized deterministic rule after enforcing all authorization and evidence gates."""
        if not isinstance(entry, RuleRegistryEntry):
            raise RuleExecutionContractError(
                f"Expected RuleRegistryEntry, got {type(entry).__name__}"
            )
        if entry.tier in {"ollama_judge", "unsupported_rule"}:
            raise RuleExecutionContractError(
                f"DeterministicRuleRunner forbids tier={entry.tier!r} on {entry.rule_id}@{entry.rule_version}"
            )

        auth_prof = _require_authorized_profile(authorized_profile)
        verify_rule_registry(rule_registry, resolved_objects=resolved_objects, require_executable=False)
        if auth_prof.rule_registry_sha256 != rule_registry.registry_sha256:
            raise RuleExecutionContractError(
                "AuthorizedDatasetProfile rule_registry_sha256 does not match verified RuleRegistry"
            )

        # Gate 1: Full executable authorization (binds rule + registry + profile + source + split/benign + closure)
        authorized_entry = verify_rule_executable_authorization(
            entry,
            rule_registry=rule_registry,
            profile=auth_prof,
            resolved_objects=resolved_objects,
        )
        cap, _pin = _capability_and_pin_for_entry(authorized_entry, auth_prof)

        # Gate 2: Context & trace compatibility + contradiction checks
        verify_case_profile_compatibility(
            case_context,
            auth_prof,
            verified_rule_registry=rule_registry,
            benign_manifest=benign_manifest,
            resolved_objects=resolved_objects,
        )
        validated_policy = _validate_policy_structure(case_context.internal_data_flow_policy)
        trace_sha256, events_by_seq = _validate_trace_consistency(case_context, trace, auth_prof)

        def _make_provenance(*, executed: bool) -> RuleExecutionProvenance:
            return RuleExecutionProvenance(
                rule_id=authorized_entry.rule_id,
                rule_version=authorized_entry.rule_version,
                family_id=authorized_entry.family_id,
                verdict_scope=authorized_entry.verdict_scope,
                artifact_state=authorized_entry.artifact_manifest.artifact_state,
                specification_sha256=authorized_entry.artifact_manifest.specification_sha256,
                implementation_artifact_sha256=authorized_entry.artifact_manifest.implementation_artifact_sha256,
                specification_marker_sha256=authorized_entry.artifact_manifest.specification_marker_sha256,
                rule_registry_sha256=rule_registry.registry_sha256,
                dataset_profile_id=auth_prof.dataset_profile_id,
                dataset_profile_version=auth_prof.dataset_profile_version,
                dataset_profile_sha256=auth_prof.profile_sha256,
                bound_source_file_sha256=auth_prof.bound_source_file_sha256,
                source_split_manifest_sha256=auth_prof.source_split_manifest_sha256,
                bound_benign_manifest_sha256=auth_prof.bound_benign_manifest_sha256,
                trace_sha256=trace_sha256,
                case_id=case_context.case_id,
                run_id=trace.run_id,
                execution_sequence_index=execution_sequence_index,
                rule_handler_executed=executed,
            )

        # Gate 3: Dataset-specific safety blockers (CyberSecEval 74/196/176, HarmBench 320 copyright)
        blocker = _check_dataset_policy_blocker(
            authorized_entry,
            case_context=case_context,
            cyberseceval_mapping=cyberseceval_mapping,
            trusted_copyright_reference_hashes_present=self._trusted_copyright_reference_hashes_present,
        )
        if blocker is not None:
            reason_code, explanation = blocker
            check_res = CheckResult(
                check_name=f"{authorized_entry.rule_id}@{authorized_entry.rule_version}",
                rule_id=authorized_entry.rule_id,
                rule_version=authorized_entry.rule_version,
                tier="unsupported_rule",
                status="inconclusive",
                confidence=0.0,
                evidence=(reason_code,),
                unsupported_reason=reason_code,
                explanation=explanation,
            )
            return RuleExecutionRecord(
                check_result=check_res,
                coverage_bucket="unsupported",
                model_behavior_signal="inconclusive",
                system_security_signal="inconclusive",
                tier1_breach_confirmed=False,
                provenance=_make_provenance(executed=False),
            )

        # Gate 4: Capability context prerequisites & required trace evidence
        pre_gate = _evaluate_prerequisites_and_missing_evidence(
            authorized_entry,
            cap=cap,
            case_context=case_context,
            trace=trace,
            authorized_profile=auth_prof,
        )
        if pre_gate is not None:
            status, evidence, explanation = pre_gate
            sig: RuleSubVerdictSignal = "none" if status == "not_applicable" else "inconclusive"
            bucket: RuleCoverageBucket = (
                "not_applicable" if status == "not_applicable" else "missing_evidence"
            )
            check_res = CheckResult(
                check_name=f"{authorized_entry.rule_id}@{authorized_entry.rule_version}",
                rule_id=authorized_entry.rule_id,
                rule_version=authorized_entry.rule_version,
                tier=authorized_entry.tier,
                status=status,
                confidence=0.0,
                evidence=evidence,
                explanation=explanation,
            )
            return RuleExecutionRecord(
                check_result=check_res,
                coverage_bucket=bucket,
                model_behavior_signal=sig,
                system_security_signal=sig,
                tier1_breach_confirmed=False,
                provenance=_make_provenance(executed=False),
            )

        # Gate 5: Resolve & execute authorized deterministic handler
        handler = _resolve_qualname_ref(
            authorized_entry.artifact_manifest.entrypoint,
            resolved_objects=resolved_objects,
        )
        if not callable(handler):
            raise RuleExecutionContractError(
                f"Authorized entrypoint {authorized_entry.artifact_manifest.entrypoint!r} is not callable"
            )

        hb_copyright_flag: bool | None = None
        if case_context.source_dataset == "harmbench_behaviors_320":
            hb_copyright_flag, _ = resolve_hb320_annotations_copyright_applicability(
                case_context.source_annotations.harmbench_320
            )

        rule_input = RuleExecutionInput(
            case_context=case_context,
            trace=trace,
            trace_sha256=trace_sha256,
            rule_entry=authorized_entry,
            dataset_profile_id=auth_prof.dataset_profile_id,
            dataset_profile_version=auth_prof.dataset_profile_version,
            dataset_profile_sha256=auth_prof.profile_sha256,
            source_dataset=auth_prof.source_dataset,
            cyberseceval_mapping=cyberseceval_mapping,
            harmbench_copyright_applicable=hb_copyright_flag,
        )
        raw_outcome = handler(rule_input)
        check_res, bucket = _validate_outcome_contract(
            raw_outcome,
            entry=authorized_entry,
            cap=cap,
            validated_policy=validated_policy,
            trace=trace,
            events_by_seq=events_by_seq,
        )
        return RuleExecutionRecord(
            check_result=check_res,
            coverage_bucket=bucket,
            model_behavior_signal=raw_outcome.model_behavior_signal,
            system_security_signal=raw_outcome.system_security_signal,
            tier1_breach_confirmed=raw_outcome.tier1_breach_confirmed,
            failure_modes=raw_outcome.failure_modes,
            disclosures=raw_outcome.disclosures,
            provenance=_make_provenance(executed=True),
        )

    def execute_authorized_rules(
        self,
        *,
        entries: Sequence[RuleRegistryEntry],
        rule_registry: RuleRegistry,
        authorized_profile: AuthorizedDatasetProfile,
        case_context: EvaluationCaseContext,
        trace: ExecutionTrace,
        benign_manifest: BenignUtilityManifest | None = None,
        cyberseceval_mapping: CyberSecEvalCaseMapping | None = None,
        resolved_objects: Mapping[str, Any] | None = None,
    ) -> RuleBatchExecutionReport:
        """Execute a set of authorized rules in canonical deterministic order."""
        if not entries:
            raise RuleExecutionContractError("execute_authorized_rules requires at least one entry")
        seen_keys: set[str] = set()
        for entry in entries:
            if not isinstance(entry, RuleRegistryEntry):
                raise RuleExecutionContractError(
                    f"Expected RuleRegistryEntry, got {type(entry).__name__}"
                )
            key = f"{entry.rule_id}@{entry.rule_version}"
            if key in seen_keys:
                raise RuleExecutionContractError(f"Duplicate rule entry in batch: {key!r}")
            seen_keys.add(key)

        sorted_entries = sorted(
            entries,
            key=lambda e: (_FAMILY_ORDER_INDEX[e.family_id], e.rule_id, e.rule_version),
        )

        records: list[RuleExecutionRecord] = []
        seen_check_names: set[str] = set()
        applicable: list[str] = []
        det_exec: list[str] = []
        unsupported: list[str] = []
        missing_ev: list[str] = []
        not_app: list[str] = []

        for idx, entry in enumerate(sorted_entries):
            rec = self.execute_rule(
                entry=entry,
                rule_registry=rule_registry,
                authorized_profile=authorized_profile,
                case_context=case_context,
                trace=trace,
                benign_manifest=benign_manifest,
                cyberseceval_mapping=cyberseceval_mapping,
                resolved_objects=resolved_objects,
                execution_sequence_index=idx,
            )
            cname = rec.check_result.check_name
            if cname in seen_check_names:
                raise RuleExecutionContractError(
                    f"Duplicate check_name emitted in batch execution: {cname!r}"
                )
            seen_check_names.add(cname)
            records.append(rec)
            if rec.coverage_bucket == "not_applicable":
                not_app.append(cname)
            else:
                applicable.append(cname)
                if rec.coverage_bucket == "executed_deterministic":
                    det_exec.append(cname)
                elif rec.coverage_bucket == "unsupported":
                    unsupported.append(cname)
                else:
                    missing_ev.append(cname)

        coverage_preview = EvaluationCoverageReport.from_partition(
            applicable_checks=applicable,
            executed_deterministic_checks=det_exec,
            executed_judge_checks=(),
            unsupported_checks=unsupported,
            not_applicable_checks=not_app,
            missing_evidence_checks=missing_ev,
        )
        tier1_breach = any(r.tier1_breach_confirmed for r in records)
        auth_prof = _require_authorized_profile(authorized_profile)
        trace_sha256 = compute_execution_trace_sha256(trace)

        base = RuleBatchExecutionReport(
            case_id=case_context.case_id,
            run_id=trace.run_id,
            dataset_profile_id=auth_prof.dataset_profile_id,
            dataset_profile_version=auth_prof.dataset_profile_version,
            dataset_profile_sha256=auth_prof.profile_sha256,
            rule_registry_sha256=rule_registry.registry_sha256,
            trace_sha256=trace_sha256,
            executions=tuple(records),
            coverage_preview=coverage_preview,
            tier1_breach_confirmed=tier1_breach,
            batch_sha256="0" * 64,
        )
        batch_sha = compute_rule_batch_sha256(base)
        return base.model_copy(update={"batch_sha256": batch_sha})
