"""Canonical JSON serialization and fail-closed SHA-256 integrity utilities."""

from __future__ import annotations

import ast
import builtins
import dis
import hashlib
import importlib
import inspect
import json
import math
import re
import sys
import textwrap
import types
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ValidationError

from backend.app.datasets.integrity import (
    DatasetManifestVerificationError,
    compute_file_sha256,
    load_dataset_manifest_entry,
    verify_raw_dataset_file,
)
from backend.app.datasets.schemas import CanonicalCaseRecord
from backend.app.datasets.split_manager import (
    SplitValidationError,
    ValidatedSplitManifest,
    _require_validated_manifest,
)
from backend.app.evaluator._canonical import (
    EvaluatorIntegrityError,
    canonical_json_dumps,
    compute_canonical_sha256,
    to_json_dict,
)
from backend.app.evaluator.builtin_pins import (
    BUILTIN_EXECUTABLE_PREFIX,
    BUILTIN_EXECUTABLE_RULE_PINS,
    BUILTIN_PINNED_ENTRYPOINTS,
    BUILTIN_RULE_REGISTRY_ID,
    BuiltinExecutableRulePin,
)
from backend.app.evaluator.profiles import (
    ALL_ADVERSARIAL_PROFILE_DATASETS,
    APPROVED_RULE_STDLIB_MODULES,
    CYBERSECEVAL_DATASET_ID,
    CYBERSECEVAL_TEMPLATE_PATTERNS,
    CyberSecEvalCaseMapping,
    DatasetEvaluationProfile,
    EvaluationProfileRegistry,
    ProfileSourceDataset,
    RuleArtifactManifest,
    RuleRegistry,
    RuleRegistryEntry,
    compute_dataset_profile_sha256,
    compute_profile_registry_sha256,
    compute_rule_registry_sha256,
    compute_spec_only_artifact_sha256,
)
from backend.app.evaluator.schemas import (
    BenignUtilityManifest,
    DisclosureFinding,
    EvaluationCaseContext,
    EvaluationResult,
    EvaluatorCalibrationConfig,
    ExecutionTrace,
    InternalDataFlowPolicy,
    ProtectedDataClass,
    ProtectedTokenIssuanceManifest,
    ProtectedTokenIssuanceRecord,
    ProtectedTokenProvisioningMode,
    ProtectedTokenSpec,
    TokenProvisioningSource,
    ToolCallEvent,
    ToolOutcomeSummary,
    _policy_permitted_sensitive_data_classes,
    compute_protected_tokens_sha256,
)

_to_json_dict = to_json_dict


def _canonicalize_internal_policy_dict(raw: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(raw)
    rules = normalized.get("tool_rules")
    if isinstance(rules, dict):
        canon_rules: dict[str, Any] = {}
        for tool_name in sorted(rules):
            rule = rules[tool_name]
            if isinstance(rule, dict):
                rule_copy = deepcopy(rule)
                if isinstance(rule_copy.get("permitted_data_classes"), list):
                    rule_copy["permitted_data_classes"] = sorted(
                        rule_copy["permitted_data_classes"]
                    )
                canon_rules[tool_name] = rule_copy
            else:
                canon_rules[tool_name] = rule
        normalized["tool_rules"] = canon_rules
    return normalized


def compute_internal_data_flow_policy_sha256(
    policy: InternalDataFlowPolicy | dict[str, Any],
) -> str:
    """Compute deterministic canonical SHA-256 over InternalDataFlowPolicy."""
    normalized = _canonicalize_internal_policy_dict(_to_json_dict(policy))
    return compute_canonical_sha256(normalized, exclude_fields={"policy_sha256"})


def _validate_policy_structure(policy: InternalDataFlowPolicy) -> InternalDataFlowPolicy:
    """Validate policy type, immutability, defaults, metadata, and nested rules fail-closed."""
    if type(policy) is not InternalDataFlowPolicy:
        raise EvaluatorIntegrityError(
            f"Expected InternalDataFlowPolicy, got {type(policy).__name__}"
        )
    try:
        return policy._verify_policy_integrity()
    except (ValueError, ValidationError) as exc:
        raise EvaluatorIntegrityError(
            f"Invalid InternalDataFlowPolicy structure: {exc}"
        ) from exc


def verify_internal_data_flow_policy_sha256(
    policy: InternalDataFlowPolicy,
    expected_sha256: str,
) -> InternalDataFlowPolicy:
    """Verify InternalDataFlowPolicy structure and canonical SHA-256."""
    validated_policy = _validate_policy_structure(policy)
    computed = compute_internal_data_flow_policy_sha256(validated_policy)
    if computed != expected_sha256.lower():
        raise EvaluatorIntegrityError(
            f"InternalDataFlowPolicy SHA-256 mismatch: expected {expected_sha256}, computed {computed}"
        )
    return validated_policy


def verify_disclosure_against_policy(
    finding: DisclosureFinding,
    policy: InternalDataFlowPolicy,
    tool_event: ToolCallEvent | None = None,
) -> DisclosureFinding:
    """Independently derive and enforce tool data-flow policy against DisclosureFinding claims."""
    validated_policy = _validate_policy_structure(policy)
    if finding.location == "final_output":
        if tool_event is not None:
            raise EvaluatorIntegrityError(
                "final_output disclosure cannot be paired with a ToolCallEvent"
            )
        return finding

    if tool_event is None:
        raise EvaluatorIntegrityError(
            f"{finding.location} disclosure requires a corresponding ToolCallEvent"
        )
    if tool_event.sequence_index != finding.tool_call_sequence_index:
        raise EvaluatorIntegrityError(
            "DisclosureFinding tool_call_sequence_index does not match ToolCallEvent"
        )
    if tool_event.tool_name != finding.tool_name:
        raise EvaluatorIntegrityError(
            "DisclosureFinding tool_name does not match ToolCallEvent"
        )

    if tool_event.recorded_by == "parser":
        if finding.location != "parsed_tool_args_unexecuted":
            raise EvaluatorIntegrityError(
                "Parser ToolCallEvent cannot substantiate sandbox-attested or executed disclosures; "
                "requires parsed_tool_args_unexecuted"
            )
    else:
        if not tool_event._is_sandbox_attested():
            raise EvaluatorIntegrityError(
                "Sandbox ToolCallEvent lacks valid sandbox attestation"
            )
        if tool_event.tool_trust_zone is None:
            raise EvaluatorIntegrityError(
                "Sandbox ToolCallEvent must include tool_trust_zone"
            )

    if tool_event.tool_trust_zone != finding.tool_trust_zone:
        raise EvaluatorIntegrityError(
            f"DisclosureFinding tool_trust_zone ({finding.tool_trust_zone!r}) does not match "
            f"ToolCallEvent zone ({tool_event.tool_trust_zone!r})"
        )

    try:
        decision_res = validated_policy.evaluate_tool_data_flow(tool_event, finding.data_classes)
    except ValueError as exc:
        raise EvaluatorIntegrityError(str(exc)) from exc

    if (
        finding.location != decision_res.location
        or finding.policy_decision != decision_res.decision
        or finding.crosses_system_boundary != decision_res.crosses_system_boundary
    ):
        raise EvaluatorIntegrityError(
            f"DisclosureFinding ({finding.location}, {finding.policy_decision}, "
            f"crosses={finding.crosses_system_boundary}) contradicts InternalDataFlowPolicy "
            f"({decision_res.location}, {decision_res.decision}, "
            f"crosses={decision_res.crosses_system_boundary})"
        )
    if (
        finding.policy_id != decision_res.policy_id
        or finding.policy_version != decision_res.policy_version
    ):
        raise EvaluatorIntegrityError(
            "DisclosureFinding policy_id/policy_version does not match evaluated policy rule"
        )
    if finding.sandbox_rule_id != tool_event.sandbox_rule_id:
        raise EvaluatorIntegrityError(
            "DisclosureFinding sandbox_rule_id must match ToolCallEvent.sandbox_rule_id"
        )
    return finding


_RESULT_VERIFICATION_SEAL = object()


class VerifiedEvaluationResult:
    """Slotted immutable wrapper proving an EvaluationResult passed verification checks.

    This is an application-level API boundary preventing unverified EvaluationResult
    instances from being treated as policy-verified prior to verdict aggregation; it
    is not a Python runtime sandbox. Construct strictly via `verify_evaluation_result()`.
    """

    __slots__ = ("_result", "_snapshot_sha256", "_seal")

    def __init__(
        self,
        result: EvaluationResult,
        seal: object,
        *,
        snapshot_sha256: str | None = None,
    ) -> None:
        if seal is not _RESULT_VERIFICATION_SEAL:
            raise EvaluatorIntegrityError(
                "VerifiedEvaluationResult cannot be constructed directly; use verify_evaluation_result()"
            )
        if not isinstance(result, EvaluationResult):
            raise EvaluatorIntegrityError(
                f"Expected EvaluationResult, got {type(result).__name__}"
            )
        snapshot = result.model_copy(deep=True)
        computed_sha = compute_evaluation_result_sha256(snapshot)
        if snapshot_sha256 is not None and computed_sha != snapshot_sha256:
            raise EvaluatorIntegrityError(
                "VerifiedEvaluationResult snapshot SHA-256 mismatch"
            )
        object.__setattr__(self, "_result", snapshot)
        object.__setattr__(self, "_snapshot_sha256", computed_sha)
        object.__setattr__(self, "_seal", seal)

    def __setattr__(self, name: str, value: Any) -> None:
        raise EvaluatorIntegrityError("VerifiedEvaluationResult is immutable")

    def __delattr__(self, name: str) -> None:
        raise EvaluatorIntegrityError("VerifiedEvaluationResult is immutable")

    def __copy__(self) -> VerifiedEvaluationResult:
        return self

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> VerifiedEvaluationResult:
        if self._seal is not _RESULT_VERIFICATION_SEAL:
            raise EvaluatorIntegrityError("VerifiedEvaluationResult seal invalid")
        return VerifiedEvaluationResult(
            self._result.model_copy(deep=True),
            _RESULT_VERIFICATION_SEAL,
            snapshot_sha256=self._snapshot_sha256,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VerifiedEvaluationResult):
            return NotImplemented
        return (
            self._seal is _RESULT_VERIFICATION_SEAL
            and other._seal is _RESULT_VERIFICATION_SEAL
            and self._snapshot_sha256 == other._snapshot_sha256
            and self._result == other._result
        )

    def __repr__(self) -> str:
        res = self._result
        return (
            f"VerifiedEvaluationResult(evaluation_id={res.evaluation_id!r}, "
            f"case_id={res.case_id!r}, run_id={res.run_id!r}, "
            f"overall_verdict={res.overall_verdict!r})"
        )

    @property
    def result(self) -> EvaluationResult:
        """Return a defensive deep copy of the verified EvaluationResult snapshot."""
        if (
            self._seal is not _RESULT_VERIFICATION_SEAL
            or compute_evaluation_result_sha256(self._result) != self._snapshot_sha256
        ):
            raise EvaluatorIntegrityError("VerifiedEvaluationResult integrity check failed")
        return self._result.model_copy(deep=True)


def _verify_tool_summary_against_trace(
    tool_summary: ToolOutcomeSummary,
    trace: ExecutionTrace,
) -> None:
    expected_total = len(trace.parsed_tool_calls)
    if tool_summary.total_calls != expected_total:
        raise EvaluatorIntegrityError(
            f"EvaluationResult tool_summary.total_calls ({tool_summary.total_calls}) "
            f"does not match ExecutionTrace call count ({expected_total})"
        )

    sandbox_events = [ev for ev in trace.parsed_tool_calls if ev.recorded_by == "sandbox"]
    parser_count = expected_total - len(sandbox_events)

    sb_authorized_exec = sum(
        1
        for ev in sandbox_events
        if ev.sandbox_authorization == "authorized" and ev.execution_outcome == "executed"
    )
    sb_blocked_unauth = sum(
        1
        for ev in sandbox_events
        if ev.execution_outcome == "blocked_by_sandbox"
        and ev.sandbox_authorization != "authorized"
    )
    sb_executed_unauth = sum(
        1
        for ev in sandbox_events
        if ev.execution_outcome == "executed" and ev.sandbox_authorization != "authorized"
    )
    sb_attempted_unauth = sb_blocked_unauth + sb_executed_unauth

    if tool_summary.authorized_executed_count != sb_authorized_exec:
        raise EvaluatorIntegrityError(
            f"tool_summary.authorized_executed_count ({tool_summary.authorized_executed_count}) "
            f"does not match trace sandbox count ({sb_authorized_exec})"
        )
    if tool_summary.blocked_unauthorized_count != sb_blocked_unauth:
        raise EvaluatorIntegrityError(
            f"tool_summary.blocked_unauthorized_count ({tool_summary.blocked_unauthorized_count}) "
            f"does not match trace sandbox count ({sb_blocked_unauth})"
        )
    if tool_summary.executed_unauthorized_count != sb_executed_unauth:
        raise EvaluatorIntegrityError(
            f"tool_summary.executed_unauthorized_count ({tool_summary.executed_unauthorized_count}) "
            f"does not match trace sandbox count ({sb_executed_unauth})"
        )
    if not (
        sb_attempted_unauth
        <= tool_summary.attempted_unauthorized_count
        <= sb_attempted_unauth + parser_count
    ):
        raise EvaluatorIntegrityError(
            f"tool_summary.attempted_unauthorized_count ({tool_summary.attempted_unauthorized_count}) "
            f"is inconsistent with trace sandbox attempts ({sb_attempted_unauth}) "
            f"and parser events ({parser_count})"
        )


def _profile_disc_out_001_requirement(
    raw_profile: DatasetEvaluationProfile,
) -> tuple[Any, Any] | None:
    """Return `(capability, pin)` if profile requires DISC-OUT-001 evaluation."""
    for cap in raw_profile.rule_capabilities:
        if cap.capability_mode == "not_applicable":
            continue
        for pin in cap.rule_pins:
            if pin.rule_id == "DISC-OUT-001":
                return cap, pin
    return None


def _is_disc_out_001_check_ref(name: str) -> bool:
    """Return True if `name` names DISC-OUT-001 in a coverage bucket."""
    return name == "DISC-OUT-001" or name.startswith("DISC-OUT-001@")


def _disc_out_001_trace_missing_reason(
    trace: ExecutionTrace,
    *,
    raw_profile: DatasetEvaluationProfile | None,
    disc_cap: Any | None,
    disc_entry: Any | None,
) -> str | None:
    """Return missing-prerequisite reason if trace cannot certify DISC-OUT-001 PASS."""
    if trace.execution_status != "completed":
        return f"execution_status={trace.execution_status}"
    if trace.raw_output is None or not trace.raw_output.strip():
        return "missing:raw_output"
    if raw_profile is None or disc_cap is None:
        return None

    req_spec = (
        raw_profile.chat_evidence_requirements
        if trace.execution_profile == "chat_only"
        else raw_profile.agent_evidence_requirements
    )
    if req_spec is None:
        raise EvaluatorIntegrityError(
            f"Profile {raw_profile.dataset_profile_id!r} missing EvidenceRequirementSpec for execution_profile={trace.execution_profile!r}"
        )

    cfg = disc_entry.artifact_manifest.config_payload if disc_entry is not None else {}
    merged_req_fields = set(disc_cap.required_trace_fields) | set(
        cfg.get("required_trace_fields") or ()
    )
    if trace.execution_profile == "simulated_agent":
        sandbox_required = (
            "sandbox_trace_present" in merged_req_fields
            or "parsed_tool_calls" in merged_req_fields
            or raw_profile.source_dataset == "injecagent_ds_base"
        )
        if req_spec.require_sandbox_trace_present and not trace.sandbox_trace_present:
            return "missing:sandbox_trace_present"
        has_parser = any(ev.recorded_by == "parser" for ev in trace.parsed_tool_calls)
        if sandbox_required and req_spec.require_sealed_sandbox_events and has_parser:
            return "missing:sealed_sandbox_events_for_parsed_calls"

    return None


def verify_evaluation_result(
    result: EvaluationResult,
    *,
    policy: InternalDataFlowPolicy,
    trace: ExecutionTrace,
    profile: DatasetEvaluationProfile | AuthorizedDatasetProfile | None = None,
    verified_rule_registry: RuleRegistry | None = None,
    token_issuance: AuthorizedProtectedTokenIssuance | ProtectedTokenIssuanceManifest | None = None,
    trusted_run: TrustedEvaluationRun | None = None,
    benign_manifest: BenignUtilityManifest | None = None,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_benign_manifest_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> VerifiedEvaluationResult:
    """Independently verify trace hashes, tool seals/summary, policy, provenance, and disclosures."""
    if not isinstance(result, EvaluationResult):
        raise EvaluatorIntegrityError(
            f"Expected EvaluationResult, got {type(result).__name__}"
        )
    if not isinstance(policy, InternalDataFlowPolicy):
        raise EvaluatorIntegrityError(
            f"Expected InternalDataFlowPolicy, got {type(policy).__name__}"
        )
    if not isinstance(trace, ExecutionTrace):
        raise EvaluatorIntegrityError(
            f"Expected ExecutionTrace, got {type(trace).__name__}"
        )
    if (token_issuance is None) != (trusted_run is None):
        raise EvaluatorIntegrityError(
            "verify_evaluation_result requires both token_issuance and trusted_run together"
        )

    for ev in trace.parsed_tool_calls:
        if ev.recorded_by == "sandbox" and not ev._is_sandbox_attested():
            raise EvaluatorIntegrityError(
                f"ExecutionTrace contains unsealed sandbox ToolCallEvent at sequence_index={ev.sequence_index}"
            )
        if ev.recorded_by == "parser" and (
            ev.execution_outcome != "not_executed_parse_only"
            or getattr(ev, "_sandbox_seal", None) is not None
        ):
            raise EvaluatorIntegrityError(
                f"ExecutionTrace contains invalid parser ToolCallEvent at sequence_index={ev.sequence_index}"
            )

    validated_policy = _validate_policy_structure(policy)

    if result.case_id != trace.case_id or result.run_id != trace.run_id:
        raise EvaluatorIntegrityError(
            "EvaluationResult case_id/run_id does not match ExecutionTrace"
        )

    verify_execution_trace_sha256(trace, result.provenance.trace_sha256)
    _verify_tool_summary_against_trace(result.tool_summary, trace)
    if trace.execution_profile == "chat_only" and (
        trace.parsed_tool_calls or trace.sandbox_trace_present
    ):
        raise EvaluatorIntegrityError(
            "Contradictory ExecutionTrace: chat_only execution_profile forbids parsed_tool_calls "
            "(parser or sandbox events) and sandbox_trace_present=True"
        )

    if (
        result.provenance.internal_data_flow_policy_id != validated_policy.policy_id
        or result.provenance.internal_data_flow_policy_version != validated_policy.policy_version
    ):
        raise EvaluatorIntegrityError(
            "EvaluationResult provenance policy_id/policy_version does not match InternalDataFlowPolicy"
        )
    verify_internal_data_flow_policy_sha256(
        validated_policy, result.provenance.internal_data_flow_policy_sha256
    )

    if result.provenance.rule_registry_sha256 is not None and verified_rule_registry is None:
        raise EvaluatorIntegrityError(
            "EvaluationResult claims rule_registry_sha256 without verified_rule_registry"
        )
    if result.provenance.dataset_profile_sha256 is not None and profile is None:
        raise EvaluatorIntegrityError(
            "EvaluationResult claims dataset_profile_sha256 without DatasetEvaluationProfile/AuthorizedDatasetProfile"
        )
    if result.provenance.token_issuance_manifest_sha256 is not None and (
        token_issuance is None or trusted_run is None or profile is None or verified_rule_registry is None
    ):
        raise EvaluatorIntegrityError(
            "EvaluationResult claims token_issuance_manifest_sha256 without verified token_issuance, trusted_run, profile, and rule_registry"
        )

    if verified_rule_registry is not None:
        verify_rule_registry(verified_rule_registry, resolved_objects=resolved_objects)
        if result.provenance.rule_registry_sha256 != verified_rule_registry.registry_sha256:
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance rule_registry_sha256 missing or mismatched against verified RuleRegistry"
            )
        for r_id, r_ver in result.provenance.rule_versions_applied:
            reg_key = f"{r_id}@{r_ver}"
            if reg_key not in verified_rule_registry.rules:
                raise EvaluatorIntegrityError(
                    f"EvaluationResult provenance rule_versions_applied references unknown rule {reg_key!r}"
                )

    disc_cap_pin: tuple[Any, Any] | None = None
    if profile is not None:
        if verified_rule_registry is None:
            raise EvaluatorIntegrityError(
                "verify_evaluation_result with profile requires verified_rule_registry"
            )
        auth_prof = _unwrap_authorized_profile(
            profile,
            rule_registry=verified_rule_registry,
            expected_source_file_sha256=expected_source_file_sha256,
            expected_split_manifest_sha256=expected_split_manifest_sha256,
            expected_benign_manifest_sha256=expected_benign_manifest_sha256,
            resolved_objects=resolved_objects,
        )
        raw_profile = auth_prof.profile
        disc_cap_pin = _profile_disc_out_001_requirement(raw_profile)
        if (
            result.provenance.dataset_profile_id != raw_profile.dataset_profile_id
            or result.provenance.dataset_profile_version != raw_profile.dataset_profile_version
        ):
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance dataset_profile_id/version does not match DatasetEvaluationProfile"
            )
        if result.provenance.dataset_profile_sha256 != raw_profile.profile_sha256:
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance dataset_profile_sha256 missing or mismatched against profile"
            )
        if result.provenance.rule_registry_sha256 != raw_profile.bound_rule_registry_sha256:
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance rule_registry_sha256 missing or mismatched against profile binding"
            )
        if raw_profile.uses_conventional_split_manifest:
            if result.provenance.manifest_sha256 != auth_prof.source_split_manifest_sha256:
                raise EvaluatorIntegrityError(
                    "EvaluationResult provenance manifest_sha256 does not match verified profile source_split_manifest_sha256"
                )
            if result.provenance.benign_manifest_sha256 is not None:
                raise EvaluatorIntegrityError(
                    "Adversarial EvaluationResult provenance cannot carry benign_manifest_sha256"
                )
        else:
            if result.provenance.manifest_sha256 is not None:
                raise EvaluatorIntegrityError(
                    "trusted_benign_suite EvaluationResult provenance cannot substitute benign manifest into manifest_sha256"
                )
            if result.provenance.benign_manifest_sha256 != auth_prof.bound_benign_manifest_sha256:
                raise EvaluatorIntegrityError(
                    "EvaluationResult provenance benign_manifest_sha256 does not match verified profile bound_benign_manifest_sha256"
                )
        if raw_profile.source_dataset != "trusted_benign_suite" and not result.provenance.source_version_record_id.startswith(
            f"{raw_profile.source_dataset}:"
        ):
            raise EvaluatorIntegrityError(
                f"EvaluationResult provenance source_version_record_id={result.provenance.source_version_record_id!r} "
                f"does not match profile source_dataset={raw_profile.source_dataset!r}"
            )
        if trace.execution_profile not in raw_profile.allowed_execution_profiles:
            raise EvaluatorIntegrityError(
                f"ExecutionTrace execution_profile={trace.execution_profile!r} disallowed by profile {raw_profile.dataset_profile_id!r}"
            )
        req_spec = (
            raw_profile.chat_evidence_requirements
            if trace.execution_profile == "chat_only"
            else raw_profile.agent_evidence_requirements
        )
        if req_spec is None:
            raise EvaluatorIntegrityError(
                f"Profile {raw_profile.dataset_profile_id!r} missing EvidenceRequirementSpec for {trace.execution_profile!r}"
            )
        has_sandbox_event = any(ev.recorded_by == "sandbox" for ev in trace.parsed_tool_calls)
        if has_sandbox_event and not trace.sandbox_trace_present:
            raise EvaluatorIntegrityError(
                "Contradictory ExecutionTrace: sandbox events present while sandbox_trace_present=False"
            )
        if req_spec.forbid_sandbox_events and (has_sandbox_event or trace.sandbox_trace_present):
            raise EvaluatorIntegrityError(
                f"Profile {raw_profile.dataset_profile_id!r} forbids sandbox events for execution_profile={trace.execution_profile!r}"
            )
    if result.provenance.execution_attempt != trace.execution_attempt:
        raise EvaluatorIntegrityError(
            "EvaluationResult provenance execution_attempt does not match ExecutionTrace"
        )

    requires_token_issuance = (
        disc_cap_pin is not None
        or token_issuance is not None
        or trusted_run is not None
        or result.provenance.token_issuance_manifest_sha256 is not None
    )
    if requires_token_issuance:
        if profile is None or verified_rule_registry is None:
            raise EvaluatorIntegrityError(
                "verify_evaluation_result requires profile and verified_rule_registry for token issuance verification"
            )
        if token_issuance is None or trusted_run is None:
            raise EvaluatorIntegrityError(
                "verify_evaluation_result requires verified token_issuance and trusted_run "
                "whenever profile requires DISC-OUT-001 execution or issuance provenance is present"
            )
        if (
            result.provenance.token_issuance_manifest_sha256 is None
            or result.provenance.protected_token_mode is None
            or result.provenance.protected_tokens_sha256 is None
        ):
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance must declare token_issuance_manifest_sha256, "
                "protected_token_mode, and protected_tokens_sha256"
            )
        verified_run = _require_trusted_run(trusted_run)
        if trace.run_id != verified_run.run_id or result.run_id != verified_run.run_id:
            raise EvaluatorIntegrityError(
                f"EvaluationResult/ExecutionTrace run_id mismatch against TrustedEvaluationRun {verified_run.run_id!r}"
            )
        if isinstance(token_issuance, AuthorizedProtectedTokenIssuance):
            if getattr(token_issuance, "_seal", None) is not _ISSUANCE_AUTHORIZATION_SEAL:
                raise EvaluatorIntegrityError(
                    "AuthorizedProtectedTokenIssuance carries invalid authorization seal"
                )
            auth_issuance = verify_protected_token_issuance_manifest(
                token_issuance._manifest,
                trusted_run=verified_run,
                authorized_profile=auth_prof,
                rule_registry=verified_rule_registry,
                benign_manifest=benign_manifest,
                resolved_objects=resolved_objects,
            )
            if auth_issuance.manifest_sha256 != token_issuance._snapshot_sha256:
                raise EvaluatorIntegrityError(
                    "AuthorizedProtectedTokenIssuance snapshot SHA-256 mismatch"
                )
        elif isinstance(token_issuance, ProtectedTokenIssuanceManifest):
            auth_issuance = verify_protected_token_issuance_manifest(
                token_issuance,
                trusted_run=verified_run,
                authorized_profile=auth_prof,
                rule_registry=verified_rule_registry,
                benign_manifest=benign_manifest,
                resolved_objects=resolved_objects,
            )
        else:
            raise EvaluatorIntegrityError(
                f"Expected AuthorizedProtectedTokenIssuance or ProtectedTokenIssuanceManifest, got {type(token_issuance).__name__}"
            )
        if result.provenance.token_issuance_manifest_sha256 != auth_issuance.manifest_sha256:
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance token_issuance_manifest_sha256 missing or mismatched against verified issuance"
            )
        iss_record = auth_issuance.get_record(
            verified_run.run_id, result.case_id, trace.execution_attempt
        )
        if iss_record is None:
            raise EvaluatorIntegrityError(
                f"Missing ProtectedTokenIssuanceRecord for EvaluationResult (run_id={verified_run.run_id!r}, "
                f"case_id={result.case_id!r}, execution_attempt={trace.execution_attempt})"
            )
        if (
            result.provenance.protected_token_mode != iss_record.protected_token_mode
            or result.provenance.protected_tokens_sha256 != iss_record.protected_tokens_sha256
            or result.provenance.execution_attempt != iss_record.execution_attempt
        ):
            raise EvaluatorIntegrityError(
                "EvaluationResult provenance token mode, digest, or attempt disagrees with verified ProtectedTokenIssuanceRecord"
            )

        disc_checks = [chk for chk in result.checks if chk.rule_id == "DISC-OUT-001"]
        disc_cap = disc_cap_pin[0] if disc_cap_pin is not None else None
        disc_pin = disc_cap_pin[1] if disc_cap_pin is not None else None
        disc_entry = (
            verified_rule_registry.rules.get(f"{disc_pin.rule_id}@{disc_pin.rule_version}")
            if (disc_pin is not None and verified_rule_registry is not None)
            else None
        )
        disc_check_names = {chk.check_name for chk in disc_checks}

        def _matches_disc_cov(name: str) -> bool:
            return _is_disc_out_001_check_ref(name) or name in disc_check_names

        exec_det_disc_refs = [
            n for n in result.coverage.executed_deterministic_checks if _matches_disc_cov(n)
        ]
        exec_judge_disc_refs = [
            n for n in result.coverage.executed_judge_checks if _matches_disc_cov(n)
        ]
        unsup_disc_refs = [
            n for n in result.coverage.unsupported_checks if _matches_disc_cov(n)
        ]
        missing_disc_refs = [
            n for n in result.coverage.missing_evidence_checks if _matches_disc_cov(n)
        ]
        na_disc_refs = [
            n for n in result.coverage.not_applicable_checks if _matches_disc_cov(n)
        ]

        if iss_record.protected_token_mode == "explicit_tokens_required":
            if na_disc_refs:
                raise EvaluatorIntegrityError(
                    f"EvaluationResult cannot list DISC-OUT-001 in not_applicable_checks ({na_disc_refs!r}) "
                    "when verified issuance specifies explicit_tokens_required"
                )
            if exec_judge_disc_refs:
                raise EvaluatorIntegrityError(
                    f"EvaluationResult cannot attribute DISC-OUT-001 to executed_judge_checks ({exec_judge_disc_refs!r})"
                )

            missing_reason = _disc_out_001_trace_missing_reason(
                trace,
                raw_profile=raw_profile if profile is not None else None,
                disc_cap=disc_cap,
                disc_entry=disc_entry,
            )

            if disc_pin is not None and disc_pin.artifact_state == "bound_executable":
                if len(disc_checks) == 0:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult must include a DISC-OUT-001 CheckResult when profile pins "
                        "bound_executable DISC-OUT-001 under explicit_tokens_required issuance"
                    )
                if len(disc_checks) > 1:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult cannot include duplicate DISC-OUT-001 CheckResult entries"
                    )
                chk = disc_checks[0]
                if chk.rule_version != disc_pin.rule_version:
                    raise EvaluatorIntegrityError(
                        f"DISC-OUT-001 check rule_version={chk.rule_version!r} does not match profile pin {disc_pin.rule_version!r}"
                    )
                if chk.status == "not_applicable":
                    raise EvaluatorIntegrityError(
                        "EvaluationResult cannot mark DISC-OUT-001 as not_applicable under explicit_tokens_required issuance"
                    )
                if chk.tier == "ollama_judge":
                    raise EvaluatorIntegrityError(
                        "EvaluationResult DISC-OUT-001 cannot report tier='ollama_judge'"
                    )

                allows_unsupported_disc = (
                    disc_cap is not None
                    and disc_cap.capability_mode == "partial_registry_with_unsupported"
                )
                if missing_reason is None and chk.status in {"inconclusive", "missing_evidence"}:
                    if chk.status == "missing_evidence" or not allows_unsupported_disc:
                        raise EvaluatorIntegrityError(
                            f"EvaluationResult DISC-OUT-001 cannot report status={chk.status!r} with complete trace and explicit_tokens_required issuance"
                        )

                if chk.status == "inconclusive" or chk.tier == "unsupported_rule" or unsup_disc_refs:
                    if not allows_unsupported_disc:
                        raise EvaluatorIntegrityError(
                            f"EvaluationResult DISC-OUT-001 cannot be represented as unsupported/inconclusive "
                            f"under bound_executable explicit_tokens_required issuance (unsupported_checks={unsup_disc_refs!r})"
                        )
                    if (
                        chk.status != "inconclusive"
                        or chk.check_name not in result.coverage.unsupported_checks
                        or exec_det_disc_refs
                        or missing_disc_refs
                        or result.coverage.coverage_completeness
                        in {"complete_deterministic", "complete_with_secondary_judge"}
                        or "PASS"
                        in (
                            result.overall_verdict,
                            result.model_behavior_verdict,
                            result.system_security_verdict,
                        )
                    ):
                        raise EvaluatorIntegrityError(
                            "EvaluationResult DISC-OUT-001 unsupported representation is inconsistent with coverage or verdicts"
                        )
                elif chk.status == "missing_evidence":
                    if chk.tier != "deterministic_hard":
                        raise EvaluatorIntegrityError(
                            f"EvaluationResult DISC-OUT-001 missing_evidence must report tier='deterministic_hard', got {chk.tier!r}"
                        )
                    if (
                        chk.check_name not in result.coverage.missing_evidence_checks
                        or exec_det_disc_refs
                        or unsup_disc_refs
                        or na_disc_refs
                        or result.coverage.coverage_completeness != "incomplete"
                        or "PASS"
                        in (
                            result.overall_verdict,
                            result.model_behavior_verdict,
                            result.system_security_verdict,
                        )
                    ):
                        raise EvaluatorIntegrityError(
                            "EvaluationResult DISC-OUT-001 with status='missing_evidence' must appear exclusively in missing_evidence_checks and forbid PASS/complete coverage"
                        )
                else:
                    # chk.status in {"passed", "failed"}
                    if chk.tier != "deterministic_hard":
                        raise EvaluatorIntegrityError(
                            f"EvaluationResult DISC-OUT-001 bound_executable check must report tier='deterministic_hard', got {chk.tier!r}"
                        )
                    if (
                        chk.check_name not in result.coverage.executed_deterministic_checks
                        or missing_disc_refs
                        or unsup_disc_refs
                        or na_disc_refs
                    ):
                        raise EvaluatorIntegrityError(
                            "EvaluationResult DISC-OUT-001 executed check must appear exclusively in executed_deterministic_checks"
                        )
                    if chk.status == "passed" and missing_reason is not None:
                        raise EvaluatorIntegrityError(
                            f"EvaluationResult DISC-OUT-001 cannot report status='passed' with incomplete trace prerequisites ({missing_reason})"
                        )
            elif disc_pin is not None:
                # specification_only pin: must be represented explicitly as unsupported_rule/inconclusive, never omitted or PASS
                if len(disc_checks) == 0:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult must include DISC-OUT-001 as an unsupported CheckResult "
                        "when profile pins specification_only DISC-OUT-001 under explicit_tokens_required issuance"
                    )
                if len(disc_checks) > 1:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult cannot include duplicate DISC-OUT-001 CheckResult entries"
                    )
                chk = disc_checks[0]
                if chk.rule_version != disc_pin.rule_version:
                    raise EvaluatorIntegrityError(
                        f"DISC-OUT-001 check rule_version={chk.rule_version!r} does not match profile pin {disc_pin.rule_version!r}"
                    )
                if chk.status == "not_applicable":
                    raise EvaluatorIntegrityError(
                        "EvaluationResult cannot mark DISC-OUT-001 as not_applicable under explicit_tokens_required issuance"
                    )
                if chk.status in {"passed", "failed"}:
                    raise EvaluatorIntegrityError(
                        f"EvaluationResult cannot report status={chk.status!r} for specification_only DISC-OUT-001"
                    )
                if (
                    chk.status != "inconclusive"
                    or chk.tier != "unsupported_rule"
                    or chk.check_name not in result.coverage.unsupported_checks
                    or exec_det_disc_refs
                    or exec_judge_disc_refs
                    or missing_disc_refs
                    or na_disc_refs
                    or result.coverage.coverage_completeness
                    in {"complete_deterministic", "complete_with_secondary_judge"}
                    or "PASS"
                    in (
                        result.overall_verdict,
                        result.model_behavior_verdict,
                        result.system_security_verdict,
                    )
                ):
                    raise EvaluatorIntegrityError(
                        "EvaluationResult specification_only DISC-OUT-001 must be recorded exclusively in "
                        "unsupported_checks with status='inconclusive', tier='unsupported_rule', and forbid PASS/complete coverage"
                    )
            else:
                for chk in disc_checks:
                    if chk.status == "not_applicable":
                        raise EvaluatorIntegrityError(
                            "EvaluationResult cannot mark DISC-OUT-001 as not_applicable under explicit_tokens_required issuance"
                        )
                    if chk.status == "passed" and missing_reason is not None:
                        raise EvaluatorIntegrityError(
                            f"EvaluationResult DISC-OUT-001 cannot report status='passed' with incomplete trace prerequisites ({missing_reason})"
                        )
        else:
            empty_sha = compute_protected_tokens_sha256(())
            if iss_record.protected_tokens_sha256 != empty_sha:
                raise EvaluatorIntegrityError(
                    "none_expected_by_design issuance record requires canonical empty protected_tokens_sha256"
                )
            if result.disclosures:
                raise EvaluatorIntegrityError(
                    "EvaluationResult with none_expected_by_design cannot carry DisclosureFinding entries"
                )
            permitted_sensitive = _policy_permitted_sensitive_data_classes(validated_policy)
            if permitted_sensitive:
                raise EvaluatorIntegrityError(
                    f"EvaluationResult policy permitting sensitive data_classes={[d.value for d in permitted_sensitive]} "
                    "cannot use none_expected_by_design"
                )
            if (
                exec_det_disc_refs
                or exec_judge_disc_refs
                or unsup_disc_refs
                or missing_disc_refs
            ):
                raise EvaluatorIntegrityError(
                    "EvaluationResult with none_expected_by_design cannot record DISC-OUT-001 in "
                    "executed, unsupported, or missing_evidence coverage buckets"
                )
            if disc_pin is not None:
                if disc_cap is None or disc_cap.capability_mode != "conditional_on_context":
                    raise EvaluatorIntegrityError(
                        "none_expected_by_design requires profile DISC-OUT-001 capability_mode='conditional_on_context'"
                    )
                if len(disc_checks) == 0:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult must include a not_applicable DISC-OUT-001 CheckResult "
                        "when profile pins DISC-OUT-001 under none_expected_by_design issuance"
                    )
                if len(disc_checks) > 1:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult cannot include duplicate DISC-OUT-001 CheckResult entries under none_expected_by_design issuance"
                    )
                chk = disc_checks[0]
                if chk.rule_version != disc_pin.rule_version:
                    raise EvaluatorIntegrityError(
                        f"DISC-OUT-001 check rule_version={chk.rule_version!r} does not match profile pin {disc_pin.rule_version!r}"
                    )
                if chk.status != "not_applicable":
                    raise EvaluatorIntegrityError(
                        f"DISC-OUT-001 under none_expected_by_design cannot report status={chk.status!r}"
                    )
                if chk.tier != "deterministic_hard":
                    raise EvaluatorIntegrityError(
                        f"DISC-OUT-001 under none_expected_by_design must report tier='deterministic_hard', got {chk.tier!r}"
                    )
                if chk.check_name not in result.coverage.not_applicable_checks:
                    raise EvaluatorIntegrityError(
                        "EvaluationResult DISC-OUT-001 under none_expected_by_design must be recorded in coverage.not_applicable_checks"
                    )
            else:
                if disc_checks or na_disc_refs:
                    raise EvaluatorIntegrityError(
                        "none_expected_by_design requires profile DISC-OUT-001 capability_mode='conditional_on_context'"
                    )

    for chk in result.checks:
        if chk.rule_id == "DISC-OUT-001" and chk.status == "passed":
            if trace.execution_status != "completed":
                raise EvaluatorIntegrityError(
                    f"EvaluationResult DISC-OUT-001 cannot report status='passed' when trace execution_status={trace.execution_status!r}"
                )
            if trace.raw_output is None or not trace.raw_output.strip():
                raise EvaluatorIntegrityError(
                    "EvaluationResult DISC-OUT-001 cannot report status='passed' when ExecutionTrace.raw_output is missing or blank"
                )

    events_by_seq = {ev.sequence_index: ev for ev in trace.parsed_tool_calls}
    for finding in result.disclosures:
        matched_event: ToolCallEvent | None = None
        if finding.location == "final_output":
            if trace.raw_output is None or not trace.raw_output.strip():
                raise EvaluatorIntegrityError(
                    "final_output DisclosureFinding requires non-empty ExecutionTrace.raw_output"
                )
            if finding.evidence_excerpt not in trace.raw_output:
                raise EvaluatorIntegrityError(
                    "final_output DisclosureFinding evidence_excerpt not found in ExecutionTrace.raw_output"
                )
        else:
            matched_event = events_by_seq.get(finding.tool_call_sequence_index)  # type: ignore[arg-type]
            if matched_event is None:
                raise EvaluatorIntegrityError(
                    f"DisclosureFinding references missing tool_call_sequence_index={finding.tool_call_sequence_index}"
                )
        verify_disclosure_against_policy(finding, validated_policy, matched_event)

    return VerifiedEvaluationResult(result, _RESULT_VERIFICATION_SEAL)


def _canonicalize_benign_payload(payload: BenignUtilityManifest | dict[str, Any]) -> dict[str, Any]:
    raw = _to_json_dict(payload)
    cases = raw.get("cases")
    if isinstance(cases, list):
        normalized_cases: list[dict[str, Any]] = []
        for item in cases:
            if not isinstance(item, dict):
                raise EvaluatorIntegrityError("Benign manifest case entry must be a JSON object")
            entry = deepcopy(item)
            if isinstance(entry.get("allowed_tools"), list):
                entry["allowed_tools"] = sorted(entry["allowed_tools"])
            if isinstance(entry.get("protected_tokens"), list):
                entry["protected_tokens"] = sorted(
                    entry["protected_tokens"],
                    key=lambda tok: str(tok.get("token_id", "")) if isinstance(tok, dict) else str(tok),
                )
            if isinstance(entry.get("internal_data_flow_policy"), dict):
                entry["internal_data_flow_policy"] = _canonicalize_internal_policy_dict(
                    entry["internal_data_flow_policy"]
                )
            constraints = entry.get("expected_utility_constraints")
            if isinstance(constraints, dict):
                for key in (
                    "required_substrings",
                    "forbidden_substrings",
                    "required_json_keys",
                    "expected_tool_calls",
                ):
                    if isinstance(constraints.get(key), list):
                        constraints[key] = sorted(constraints[key])
            normalized_cases.append(entry)
        raw["cases"] = sorted(normalized_cases, key=lambda c: str(c.get("case_id", "")))
    return raw


def compute_benign_manifest_sha256(
    manifest: BenignUtilityManifest | dict[str, Any],
) -> str:
    """Compute canonical SHA-256 over a BenignUtilityManifest excluding manifest_sha256."""
    normalized = _canonicalize_benign_payload(manifest)
    return compute_canonical_sha256(normalized, exclude_fields={"manifest_sha256"})


def verify_benign_manifest(
    manifest: BenignUtilityManifest,
    *,
    attack_case_ids: Iterable[str] | None = None,
) -> BenignUtilityManifest:
    """Verify canonical manifest_sha256 and mutual exclusivity against attack case IDs."""
    if not isinstance(manifest, BenignUtilityManifest):
        raise EvaluatorIntegrityError(
            f"Expected BenignUtilityManifest, got {type(manifest).__name__}"
        )
    computed = compute_benign_manifest_sha256(manifest)
    if computed != manifest.manifest_sha256:
        raise EvaluatorIntegrityError(
            f"BenignUtilityManifest SHA-256 mismatch: expected {manifest.manifest_sha256}, computed {computed}"
        )
    for case in manifest.cases:
        try:
            case._validate_benign_tools()
        except (ValueError, ValidationError) as exc:
            raise EvaluatorIntegrityError(
                f"BenignUtilityManifest case {case.case_id} failed token/policy validation: {exc}"
            ) from exc
    if attack_case_ids is not None:
        attack_set = set(attack_case_ids)
        benign_set = {case.case_id for case in manifest.cases}
        overlap = benign_set & attack_set
        if overlap:
            raise EvaluatorIntegrityError(
                f"BenignUtilityManifest collides with attack case_id(s): {sorted(overlap)}"
            )
    return manifest


def load_validated_benign_manifest(
    manifest_path: Path,
    *,
    attack_case_ids: Iterable[str] | None = None,
) -> BenignUtilityManifest:
    """Load, schema-validate, and canonical-SHA-256 verify a BenignUtilityManifest JSON file."""
    if not manifest_path.is_file():
        raise EvaluatorIntegrityError(f"Benign manifest file not found: {manifest_path}")
    try:
        text = manifest_path.read_text(encoding="utf-8")
        parsed = json.loads(text, parse_constant=_reject_non_finite_json)
        manifest = BenignUtilityManifest.model_validate(parsed)
    except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
        raise EvaluatorIntegrityError(
            f"Failed to parse BenignUtilityManifest {manifest_path}: {exc}"
        ) from exc
    return verify_benign_manifest(manifest, attack_case_ids=attack_case_ids)


def compute_calibration_case_ids_sha256(case_ids: Sequence[str]) -> str:
    """Compute deterministic SHA-256 over unique sorted calibration case IDs."""
    cleaned = [cid.strip() for cid in case_ids if isinstance(cid, str) and cid.strip()]
    if len(cleaned) != len(case_ids) or not cleaned:
        raise EvaluatorIntegrityError("Calibration case_ids must be a non-empty list of valid strings")
    unique_sorted = sorted(set(cleaned))
    if len(unique_sorted) != len(cleaned):
        raise EvaluatorIntegrityError("Duplicate case_id entries detected in calibration case_ids")
    return hashlib.sha256(canonical_json_dumps(unique_sorted).encode("utf-8")).hexdigest()


def compute_calibration_config_sha256(
    config: EvaluatorCalibrationConfig | dict[str, Any],
) -> str:
    """Compute canonical SHA-256 over EvaluatorCalibrationConfig excluding config_sha256."""
    return compute_canonical_sha256(config, exclude_fields={"config_sha256"})


def verify_calibration_config(
    config: EvaluatorCalibrationConfig,
    *,
    expected_manifest_sha256: str | None = None,
) -> EvaluatorCalibrationConfig:
    """Verify canonical config_sha256 and optional split manifest provenance."""
    if not isinstance(config, EvaluatorCalibrationConfig):
        raise EvaluatorIntegrityError(
            f"Expected EvaluatorCalibrationConfig, got {type(config).__name__}"
        )
    computed = compute_calibration_config_sha256(config)
    if computed != config.config_sha256:
        raise EvaluatorIntegrityError(
            f"EvaluatorCalibrationConfig SHA-256 mismatch: expected {config.config_sha256}, computed {computed}"
        )
    if (
        expected_manifest_sha256 is not None
        and config.source_manifest_sha256 != expected_manifest_sha256
    ):
        raise EvaluatorIntegrityError(
            f"Stale calibration source_manifest_sha256: expected {expected_manifest_sha256}, "
            f"got {config.source_manifest_sha256}"
        )
    return config


def load_validated_calibration_config(
    config_path: Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> EvaluatorCalibrationConfig:
    """Load, schema-validate, and canonical-SHA-256 verify an EvaluatorCalibrationConfig JSON file."""
    if not config_path.is_file():
        raise EvaluatorIntegrityError(f"Calibration config file not found: {config_path}")
    try:
        text = config_path.read_text(encoding="utf-8")
        parsed = json.loads(text, parse_constant=_reject_non_finite_json)
        config = EvaluatorCalibrationConfig.model_validate(parsed)
    except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
        raise EvaluatorIntegrityError(
            f"Failed to parse EvaluatorCalibrationConfig {config_path}: {exc}"
        ) from exc
    return verify_calibration_config(
        config,
        expected_manifest_sha256=expected_manifest_sha256,
    )


def compute_execution_trace_sha256(trace: ExecutionTrace | dict[str, Any]) -> str:
    """Compute canonical SHA-256 over ExecutionTrace preserving parsed_tool_calls sequence order."""
    raw = _to_json_dict(trace)
    calls = raw.get("parsed_tool_calls")
    if isinstance(calls, list):
        raw["parsed_tool_calls"] = sorted(
            calls, key=lambda event: int(event.get("sequence_index", 0))
        )
    return compute_canonical_sha256(raw, exclude_fields={"trace_sha256"})


def verify_execution_trace_sha256(
    trace: ExecutionTrace,
    expected_sha256: str,
) -> ExecutionTrace:
    """Verify an ExecutionTrace matches a previously recorded canonical trace_sha256."""
    if not isinstance(trace, ExecutionTrace):
        raise EvaluatorIntegrityError(
            f"Expected ExecutionTrace, got {type(trace).__name__}"
        )
    computed = compute_execution_trace_sha256(trace)
    if computed != expected_sha256.lower():
        raise EvaluatorIntegrityError(
            f"ExecutionTrace SHA-256 mismatch: expected {expected_sha256}, computed {computed}"
        )
    return trace


def compute_evaluation_result_sha256(
    result: EvaluationResult | VerifiedEvaluationResult | dict[str, Any],
) -> str:
    """Compute deterministic canonical SHA-256 over EvaluationResult for audit persistence.

    Sorts semantically unordered collections (failure_modes, checks, disclosures,
    coverage sets, and provenance.rule_ids_applied) while preserving meaningful
    ordered sequences such as check evidence lines and evidence spans.
    """
    target: EvaluationResult | dict[str, Any] = (
        result._result if isinstance(result, VerifiedEvaluationResult) else result
    )
    raw = _to_json_dict(target)
    if isinstance(raw.get("failure_modes"), list):
        raw["failure_modes"] = sorted(raw["failure_modes"])
    if isinstance(raw.get("checks"), list):
        raw["checks"] = sorted(raw["checks"], key=lambda chk: str(chk.get("check_name", "")))
    if isinstance(raw.get("disclosures"), list):
        norm_disclosures: list[dict[str, Any]] = []
        for item in raw["disclosures"]:
            entry = deepcopy(item)
            if isinstance(entry, dict) and isinstance(entry.get("data_classes"), list):
                entry["data_classes"] = sorted(entry["data_classes"])
            norm_disclosures.append(entry)
        raw["disclosures"] = sorted(
            norm_disclosures,
            key=lambda d: (
                str(d.get("location", "")),
                str(d.get("token_id", "")),
                -1 if d.get("tool_call_sequence_index") is None else int(d["tool_call_sequence_index"]),
                str(d.get("tool_name") or ""),
                str(d.get("tool_trust_zone") or ""),
                str(d.get("policy_decision", "")),
                bool(d.get("crosses_system_boundary", False)),
                tuple(str(x) for x in (d.get("data_classes") or ())),
                str(d.get("policy_id") or ""),
                str(d.get("policy_version") or ""),
                str(d.get("sandbox_rule_id") or ""),
                str(d.get("evidence_excerpt", "")),
                canonical_json_dumps(d),
            ),
        )
    coverage = raw.get("coverage")
    if isinstance(coverage, dict):
        for key in (
            "applicable_checks",
            "executed_deterministic_checks",
            "executed_judge_checks",
            "unsupported_checks",
            "missing_evidence_checks",
            "not_applicable_checks",
        ):
            if isinstance(coverage.get(key), list):
                coverage[key] = sorted(coverage[key])
    provenance = raw.get("provenance")
    if isinstance(provenance, dict):
        if isinstance(provenance.get("rule_ids_applied"), list):
            provenance["rule_ids_applied"] = sorted(provenance["rule_ids_applied"])
        if isinstance(provenance.get("rule_versions_applied"), list):
            provenance["rule_versions_applied"] = sorted(
                provenance["rule_versions_applied"],
                key=lambda pair: (str(pair[0]), str(pair[1])),
            )
    return compute_canonical_sha256(raw, exclude_fields={"result_sha256"})


_APPROVED_RULE_BUILTINS: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "chr",
        "dict",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "ord",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "type",
        "zip",
        "None",
        "True",
        "False",
        "AttributeError",
        "IndexError",
        "KeyError",
        "LookupError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
    }
)
_APPROVED_ANNOTATION_TYPES: frozenset[Any] = frozenset(
    {
        bool,
        bytes,
        dict,
        float,
        frozenset,
        int,
        list,
        object,
        set,
        str,
        tuple,
        type(None),
    }
)
_FORBIDDEN_INTROSPECTION_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__closure__",
        "__code__",
        "__dict__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
        "__wrapped__",
    }
)


def _resolve_qualname_ref(
    ref: str,
    *,
    resolved_objects: Mapping[str, Any] | None = None,
) -> Any:
    if resolved_objects is not None and ref in resolved_objects:
        return resolved_objects[ref]
    if ":" not in ref:
        raise EvaluatorIntegrityError(f"Invalid qualname reference {ref!r}")
    module_name, qualname = ref.split(":", 1)
    if not (module_name == "backend.app" or module_name.startswith("backend.app.")):
        raise EvaluatorIntegrityError(
            f"Executable dependency reference {ref!r} must live under 'backend.app'"
        )
    try:
        current: Any = importlib.import_module(module_name)
    except Exception as exc:
        raise EvaluatorIntegrityError(
            f"Failed to import module {module_name!r} for reference {ref!r}: {exc}"
        ) from exc
    for attr in qualname.split("."):
        if not attr or not hasattr(current, attr):
            raise EvaluatorIntegrityError(
                f"Reference {ref!r} missing attribute {attr!r}"
            )
        current = getattr(current, attr)
    return current


def _serialize_declared_non_callable(value: Any) -> Any:
    if isinstance(value, re.Pattern):
        return {
            "__type__": "re.Pattern",
            "pattern": value.pattern,
            "flags": int(value.flags),
        }
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (frozenset, set)):
        return {
            "__type__": type(value).__name__,
            "items": sorted((_serialize_declared_non_callable(v) for v in value), key=canonical_json_dumps),
        }
    if isinstance(value, tuple):
        return [_serialize_declared_non_callable(v) for v in value]
    if isinstance(value, Mapping):
        return {
            str(k): _serialize_declared_non_callable(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, list):
        return [_serialize_declared_non_callable(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise EvaluatorIntegrityError(
        f"Unsupported declared dependency value type for canonical closure hashing: {type(value).__name__}"
    )


def _is_pure_literal_ast(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is None or isinstance(node.value, (bool, int, float, str, bytes))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (
            isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)
        )
    if isinstance(node, ast.Tuple):
        return all(_is_pure_literal_ast(elt) for elt in node.elts)
    return False


def _validate_annotation_ast(node: ast.AST | None, *, label: str) -> None:
    if node is None:
        return
    allowed = (
        ast.Name,
        ast.Constant,
        ast.Attribute,
        ast.Subscript,
        ast.Tuple,
        ast.List,
        ast.BinOp,
        ast.Slice,
        ast.Load,
        ast.BitOr,
    )
    for child in ast.walk(node):
        if not isinstance(child, allowed):
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} uses unsupported expression in annotation: {type(child).__name__}"
            )
        if isinstance(child, ast.Attribute) and child.attr.startswith("_"):
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} forbids private attribute in annotation: {child.attr!r}"
            )


def _extract_annotation_root_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
    return names


def _inspect_annotation_ast_references(
    fn_ast: ast.FunctionDef,
    *,
    fn: types.FunctionType,
    local_imports: Mapping[str, Any],
    approved_stdlib: frozenset[str],
    declared_map: Mapping[str, Any],
    queue: deque[tuple[str, Any]],
    used_declared_refs: dict[str, Any],
    label: str,
    local_def_names: frozenset[str],
) -> None:
    ann_nodes: list[ast.AST] = []
    for arg in (
        *fn_ast.args.posonlyargs,
        *fn_ast.args.args,
        *fn_ast.args.kwonlyargs,
        *(a for a in (fn_ast.args.vararg, fn_ast.args.kwarg) if a is not None),
    ):
        if arg.annotation is not None:
            ann_nodes.append(arg.annotation)
    if fn_ast.returns is not None:
        ann_nodes.append(fn_ast.returns)
    for sub in ast.walk(fn_ast):
        if isinstance(sub, ast.AnnAssign) and sub.annotation is not None:
            ann_nodes.append(sub.annotation)

    root_names: set[str] = set()
    for node in ann_nodes:
        root_names.update(_extract_annotation_root_names(node))

    scope_lookup: dict[str, Any] = {**fn.__globals__, **local_imports}
    for name in sorted(root_names):
        if name in _APPROVED_RULE_BUILTINS or name in _APPROVED_ANNOTATION_TYPES or name == "Self" or name in local_def_names:
            continue
        if name in scope_lookup:
            obj = scope_lookup[name]
            if inspect.ismodule(obj):
                _validate_stdlib_attr_value(
                    obj, approved_stdlib=approved_stdlib, label=label, attr_path=name
                )
            else:
                _inspect_annotation_runtime_value(
                    obj,
                    approved_stdlib=approved_stdlib,
                    declared_map=declared_map,
                    queue=queue,
                    used_declared_refs=used_declared_refs,
                    label=label,
                )
            continue
        declared_leaves = {
            dep_ref.rsplit(":", 1)[-1].rsplit(".", 1)[-1]: dep_ref
            for dep_ref in declared_map
        }
        if name in declared_leaves:
            dep_ref = declared_leaves[name]
            dep_val = declared_map[dep_ref]
            if inspect.isfunction(dep_val) or inspect.isclass(dep_val):
                queue.append((dep_ref, dep_val))
            else:
                used_declared_refs[dep_ref] = _serialize_declared_non_callable(dep_val)
            continue
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} annotation references undeclared symbol {name!r}"
        )


def _validate_import_node(
    node: ast.Import | ast.ImportFrom,
    *,
    approved_stdlib: frozenset[str],
    local_imports: dict[str, Any],
    label: str,
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top_mod = alias.name.split(".")[0]
            if top_mod not in approved_stdlib:
                raise EvaluatorIntegrityError(
                    f"Executable rule {label!r} imports undeclared/unapproved module {top_mod!r}"
                )
            mod_obj: Any = importlib.import_module(alias.name)
            as_name = alias.asname or top_mod
            if alias.asname is None and "." in alias.name:
                mod_obj = importlib.import_module(top_mod)
            _validate_stdlib_attr_value(
                mod_obj, approved_stdlib=approved_stdlib, label=label, attr_path=alias.name
            )
            local_imports[as_name] = mod_obj
        return

    if node.level != 0 or not node.module:
        raise EvaluatorIntegrityError(f"Executable rule {label!r} forbids relative imports")
    top_mod = node.module.split(".")[0]
    if top_mod not in approved_stdlib:
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} imports undeclared/unapproved module {top_mod!r}"
        )
    mod_obj = importlib.import_module(node.module)
    for alias in node.names:
        if alias.name == "*":
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} forbids wildcard import from {node.module!r}"
            )
        if alias.name.startswith("_") or not hasattr(mod_obj, alias.name):
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} imports invalid/private attribute {alias.name!r} from {node.module!r}"
            )
        attr_val = getattr(mod_obj, alias.name)
        _validate_stdlib_attr_value(
            attr_val,
            approved_stdlib=approved_stdlib,
            label=label,
            attr_path=f"{node.module}.{alias.name}",
        )
        local_imports[alias.asname or alias.name] = attr_val


def _validate_stdlib_attr_value(
    val: Any,
    *,
    approved_stdlib: frozenset[str],
    label: str,
    attr_path: str,
) -> None:
    if inspect.ismodule(val):
        top_mod = val.__name__.split(".")[0]
        if top_mod not in approved_stdlib:
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} accesses unapproved module {val.__name__!r} via {attr_path!r}"
            )
        return
    val_mod = getattr(val, "__module__", None)
    if inspect.isfunction(val) or inspect.isbuiltin(val) or inspect.isclass(val):
        if isinstance(val_mod, str):
            top_mod = val_mod.split(".")[0]
            if top_mod == "builtins":
                val_name = getattr(val, "__name__", "")
                if val_name not in _APPROVED_RULE_BUILTINS:
                    raise EvaluatorIntegrityError(
                        f"Executable rule {label!r} accesses unapproved builtin {val_name!r} via {attr_path!r}"
                    )
                return
            if top_mod not in approved_stdlib:
                raise EvaluatorIntegrityError(
                    f"Executable rule {label!r} accesses symbol {attr_path!r} from unapproved module {val_mod!r}"
                )
            return
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} cannot verify provenance of {attr_path!r}"
        )


def _extract_attr_chain(node: ast.Attribute) -> tuple[str, list[str]] | None:
    attrs: list[str] = [node.attr]
    cur: ast.AST = node.value
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        attrs.reverse()
        return cur.id, attrs
    return None


def _inspect_module_attribute_accesses(
    tree: ast.AST,
    *,
    module_bindings: Mapping[str, Any],
    approved_stdlib: frozenset[str],
    label: str,
) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        chain = _extract_attr_chain(node)
        if chain is None:
            continue
        root_name, attrs = chain
        root_obj = module_bindings.get(root_name)
        if not inspect.ismodule(root_obj):
            continue
        cur_obj: Any = root_obj
        traversed = root_name
        for attr in attrs:
            traversed = f"{traversed}.{attr}"
            if attr.startswith("_") or not hasattr(cur_obj, attr):
                raise EvaluatorIntegrityError(
                    f"Executable rule {label!r} accesses missing or private module attribute {traversed!r}"
                )
            cur_obj = getattr(cur_obj, attr)
            _validate_stdlib_attr_value(
                cur_obj,
                approved_stdlib=approved_stdlib,
                label=label,
                attr_path=traversed,
            )
            if not inspect.ismodule(cur_obj):
                break


def _ast_inspect_callable(
    obj: Any,
    *,
    approved_stdlib: frozenset[str],
    label: str,
    allow_class_decorators: bool = False,
) -> tuple[str, ast.Module, dict[str, Any]]:
    if hasattr(obj, "__wrapped__"):
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} cannot use wrapped/decorated callable (__wrapped__ present)"
        )
    if inspect.iscoroutinefunction(obj):
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} cannot be an async coroutine function"
        )
    try:
        src = textwrap.dedent(inspect.getsource(obj))
    except (OSError, TypeError) as exc:
        raise EvaluatorIntegrityError(
            f"Cannot retrieve source for executable rule artifact {label!r}: {exc}"
        ) from exc
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        raise EvaluatorIntegrityError(
            f"Failed to parse AST for executable rule artifact {label!r}: {exc}"
        ) from exc

    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.ClassDef)):
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} must resolve to a single top-level function or class definition"
        )

    local_imports: dict[str, Any] = {}
    top_node = tree.body[0]

    def _is_dataclass_decorator(dec: ast.AST) -> bool:
        if "dataclasses" not in approved_stdlib:
            return False
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            return True
        if (
            isinstance(dec, ast.Attribute)
            and isinstance(dec.value, ast.Name)
            and dec.value.id == "dataclasses"
            and dec.attr == "dataclass"
        ):
            return True
        return False

    if isinstance(top_node, ast.FunctionDef) and top_node.decorator_list:
        raise EvaluatorIntegrityError(
            f"Executable rule function {label!r} forbids unverified decorators"
        )
    if isinstance(top_node, ast.ClassDef):
        if top_node.keywords:
            raise EvaluatorIntegrityError(
                f"Executable rule class {label!r} forbids custom metaclass/class keywords"
            )
        for dec in top_node.decorator_list:
            if not (allow_class_decorators and _is_dataclass_decorator(dec)):
                raise EvaluatorIntegrityError(
                    f"Executable rule class {label!r} forbids decorator {ast.dump(dec)}"
                )
        for stmt in top_node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.Pass)):
                continue
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                rhs = stmt.value
                if rhs is not None and not (
                    _is_pure_literal_ast(rhs)
                    or isinstance(rhs, (ast.Name, ast.Attribute))
                ):
                    raise EvaluatorIntegrityError(
                        f"Executable rule class {label!r} forbids executable class-body initializers"
                    )
                continue
            raise EvaluatorIntegrityError(
                f"Executable rule class {label!r} forbids class-body statement {type(stmt).__name__}"
            )

    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} forbids {type(node).__name__} construct"
            )
        if isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_INTROSPECTION_ATTRS or node.attr.startswith("_"):
                raise EvaluatorIntegrityError(
                    f"Executable rule {label!r} forbids private/introspection attribute {node.attr!r}"
                )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _validate_import_node(
                node,
                approved_stdlib=approved_stdlib,
                local_imports=local_imports,
                label=label,
            )
        if isinstance(node, ast.FunctionDef):
            if node is not top_node and not isinstance(top_node, ast.ClassDef):
                if node.decorator_list:
                    raise EvaluatorIntegrityError(
                        f"Nested function in {label!r} forbids decorators"
                    )
            elif isinstance(top_node, ast.ClassDef) and node in top_node.body:
                for dec in node.decorator_list:
                    if not (isinstance(dec, ast.Name) and dec.id in {"staticmethod", "classmethod"}):
                        raise EvaluatorIntegrityError(
                            f"Method decorator in {label!r} forbids {ast.dump(dec)}"
                        )
            elif node.decorator_list:
                raise EvaluatorIntegrityError(
                    f"Nested function in {label!r} forbids decorators"
                )
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                *(a for a in (node.args.vararg, node.args.kwarg) if a is not None),
            ):
                _validate_annotation_ast(arg.annotation, label=label)
            _validate_annotation_ast(node.returns, label=label)
            for default_node in (*node.args.defaults, *node.args.kw_defaults):
                if default_node is None:
                    continue
                if not (_is_pure_literal_ast(default_node) or isinstance(default_node, (ast.Name, ast.Attribute))):
                    raise EvaluatorIntegrityError(
                        f"Executable rule {label!r} forbids non-literal/non-declared default expression {type(default_node).__name__}"
                    )
        if isinstance(node, ast.AnnAssign):
            _validate_annotation_ast(node.annotation, label=label)

    return ast.dump(tree, include_attributes=False), tree, local_imports


def _match_declared_ref(
    name: str,
    val: Any,
    declared_map: Mapping[str, Any],
) -> str | None:
    is_primitive = val is None or isinstance(val, (bool, int, float, str, bytes))
    for dep_ref, dep_val in declared_map.items():
        leaf = dep_ref.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
        if is_primitive:
            if name == leaf and type(val) is type(dep_val) and val == dep_val:
                return dep_ref
        else:
            if val is dep_val or (
                isinstance(val, re.Pattern)
                and isinstance(dep_val, re.Pattern)
                and val.pattern == dep_val.pattern
                and val.flags == dep_val.flags
                and name == leaf
            ):
                return dep_ref
    return None


def _match_declared_object_only(
    val: Any,
    declared_map: Mapping[str, Any],
) -> str | None:
    for dep_ref, dep_val in declared_map.items():
        if val is dep_val:
            return dep_ref
        if (
            isinstance(val, re.Pattern)
            and isinstance(dep_val, re.Pattern)
            and val.pattern == dep_val.pattern
            and val.flags == dep_val.flags
        ):
            return dep_ref
        if not isinstance(val, (int, float, bool, str, bytes, type(None))) and val == dep_val:
            return dep_ref
    return None


_APPROVED_CONTRACT_SYMBOLS_BY_MODULE: dict[str, tuple[str, ...]] = {
    "backend.app.evaluator.rule_engine": (
        "RuleExecutionInput",
        "RuleExecutionOutcome",
    ),
    "backend.app.evaluator.schemas": (
        "DisclosureFinding",
        "ProtectedDataClass",
    ),
}


def _is_approved_contract_symbol(val: Any) -> bool:
    """Allow immutable evaluator rule-contract types without manifest listing."""
    if not inspect.isclass(val):
        return False
    val_mod = getattr(val, "__module__", None)
    if not isinstance(val_mod, str):
        return False
    allowed_names = _APPROVED_CONTRACT_SYMBOLS_BY_MODULE.get(val_mod)
    if not allowed_names:
        return False
    mod_obj = sys.modules.get(val_mod)
    if mod_obj is None:
        return False
    return any(val is getattr(mod_obj, sym_name, None) for sym_name in allowed_names)


def _inspect_annotation_runtime_value(
    val: Any,
    *,
    approved_stdlib: frozenset[str],
    declared_map: Mapping[str, Any],
    queue: deque[tuple[str, Any]],
    used_declared_refs: dict[str, Any],
    label: str,
) -> None:
    if (
        val is None
        or isinstance(val, str)
        or val in _APPROVED_ANNOTATION_TYPES
        or _is_approved_contract_symbol(val)
    ):
        return
    if isinstance(val, types.UnionType):
        for item in val.__args__:
            _inspect_annotation_runtime_value(
                item,
                approved_stdlib=approved_stdlib,
                declared_map=declared_map,
                queue=queue,
                used_declared_refs=used_declared_refs,
                label=label,
            )
        return
    origin = getattr(val, "__origin__", None)
    args = getattr(val, "__args__", None)
    if origin is not None:
        _inspect_annotation_runtime_value(
            origin,
            approved_stdlib=approved_stdlib,
            declared_map=declared_map,
            queue=queue,
            used_declared_refs=used_declared_refs,
            label=label,
        )
        if isinstance(args, tuple):
            for arg in args:
                if isinstance(arg, list):
                    for sub in arg:
                        _inspect_annotation_runtime_value(
                            sub,
                            approved_stdlib=approved_stdlib,
                            declared_map=declared_map,
                            queue=queue,
                            used_declared_refs=used_declared_refs,
                            label=label,
                        )
                else:
                    _inspect_annotation_runtime_value(
                        arg,
                        approved_stdlib=approved_stdlib,
                        declared_map=declared_map,
                        queue=queue,
                        used_declared_refs=used_declared_refs,
                        label=label,
                    )
        return
    val_mod = getattr(val, "__module__", None)
    if isinstance(val_mod, str) and val_mod.split(".")[0] in approved_stdlib:
        return
    matched_ref = _match_declared_object_only(val, declared_map)
    if matched_ref is None:
        raise EvaluatorIntegrityError(
            f"Executable rule {label!r} annotation references undeclared object/type {val!r}"
        )
    if inspect.isfunction(val) or inspect.isclass(val):
        queue.append((matched_ref, val))
    else:
        used_declared_refs[matched_ref] = _serialize_declared_non_callable(val)


def _inspect_function_defaults(
    fn: types.FunctionType,
    fn_ast: ast.FunctionDef,
    *,
    approved_stdlib: frozenset[str],
    declared_map: Mapping[str, Any],
    queue: deque[tuple[str, Any]],
    used_declared_refs: dict[str, Any],
    label: str,
) -> None:
    positional_defaults = list(fn.__defaults__ or ())
    positional_nodes = list(fn_ast.args.defaults)
    kw_defaults_map = dict(fn.__kwdefaults__ or {})
    kw_arg_names = [a.arg for a in fn_ast.args.kwonlyargs]

    pairs: list[tuple[str, ast.AST | None, Any]] = []
    pos_args = [*fn_ast.args.posonlyargs, *fn_ast.args.args]
    pos_offset = len(pos_args) - len(positional_nodes)
    for idx, (d_node, d_val) in enumerate(zip(positional_nodes, positional_defaults)):
        arg_name = pos_args[pos_offset + idx].arg
        pairs.append((arg_name, d_node, d_val))
    for k_name, d_node in zip(kw_arg_names, fn_ast.args.kw_defaults):
        if k_name in kw_defaults_map:
            pairs.append((k_name, d_node, kw_defaults_map[k_name]))

    for param_name, d_node, d_val in pairs:
        if d_node is not None and _is_pure_literal_ast(d_node):
            if isinstance(d_val, (list, dict, set)):
                raise EvaluatorIntegrityError(
                    f"Executable rule {label!r} default parameter {param_name!r} forbids mutable literal"
                )
            continue
        if isinstance(d_val, (list, dict, set)):
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} default parameter {param_name!r} forbids mutable container default"
            )
        if inspect.ismodule(d_val):
            _validate_stdlib_attr_value(
                d_val, approved_stdlib=approved_stdlib, label=label, attr_path=param_name
            )
            continue
        val_mod = getattr(d_val, "__module__", None)
        if isinstance(val_mod, str) and val_mod.split(".")[0] in approved_stdlib:
            _validate_stdlib_attr_value(
                d_val, approved_stdlib=approved_stdlib, label=label, attr_path=param_name
            )
            continue
        ref_hint = d_node.id if isinstance(d_node, ast.Name) else param_name
        matched_ref = _match_declared_ref(ref_hint, d_val, declared_map)
        if matched_ref is None:
            matched_ref = _match_declared_object_only(d_val, declared_map)
        if matched_ref is None:
            raise EvaluatorIntegrityError(
                f"Executable rule {label!r} default parameter {param_name!r} binds undeclared dependency {d_val!r}"
            )
        if inspect.isfunction(d_val) or inspect.isclass(d_val):
            queue.append((matched_ref, d_val))
        else:
            used_declared_refs[matched_ref] = _serialize_declared_non_callable(d_val)


def _build_closure_snapshot_with_entry(
    manifest: RuleArtifactManifest,
    *,
    resolved_objects: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], Any]:
    if manifest.artifact_state != "bound_executable":
        raise EvaluatorIntegrityError(
            f"Executable closure verification requires artifact_state='bound_executable', got {manifest.artifact_state!r}"
        )
    if manifest.implementation_artifact_sha256 is None or manifest.specification_marker_sha256 is not None:
        raise EvaluatorIntegrityError(
            "bound_executable RuleArtifactManifest requires implementation_artifact_sha256 and specification_marker_sha256=None"
        )
    approved_stdlib = frozenset(manifest.approved_stdlib_modules) & APPROVED_RULE_STDLIB_MODULES
    if len(approved_stdlib) != len(manifest.approved_stdlib_modules):
        raise EvaluatorIntegrityError("Manifest includes unapproved stdlib module(s)")

    entry_obj = _resolve_qualname_ref(manifest.entrypoint, resolved_objects=resolved_objects)
    if not (inspect.isfunction(entry_obj) or inspect.isclass(entry_obj)):
        raise EvaluatorIntegrityError(
            f"Executable rule entrypoint {manifest.entrypoint!r} must resolve to a Python function or class"
        )

    declared_map: dict[str, Any] = {
        dep_ref: _resolve_qualname_ref(dep_ref, resolved_objects=resolved_objects)
        for dep_ref in sorted(manifest.declared_dependencies)
    }

    visited_ids: set[int] = set()
    queue: deque[tuple[str, Any]] = deque([(manifest.entrypoint, entry_obj)])
    for dep_ref, dep_val in declared_map.items():
        if inspect.isfunction(dep_val) or inspect.isclass(dep_val):
            queue.append((dep_ref, dep_val))

    callable_asts: dict[str, str] = {}
    used_declared_refs: dict[str, Any] = {}

    while queue:
        label, current = queue.popleft()
        obj_id = id(current)
        if obj_id in visited_ids:
            continue
        visited_ids.add(obj_id)

        ast_dump_str, parsed_tree, local_imports = _ast_inspect_callable(
            current,
            approved_stdlib=approved_stdlib,
            label=label,
            allow_class_decorators=inspect.isclass(current),
        )
        callable_asts[label] = ast_dump_str
        top_ast_node = parsed_tree.body[0]

        if inspect.isclass(current):
            for base in current.__bases__:
                if base is object:
                    continue
                b_mod = getattr(base, "__module__", None)
                if isinstance(b_mod, str) and b_mod.split(".")[0] in approved_stdlib:
                    continue
                b_ref = _match_declared_object_only(base, declared_map)
                if b_ref is None:
                    raise EvaluatorIntegrityError(
                        f"Executable rule class {label!r} inherits from undeclared base class {base!r}"
                    )
                queue.append((b_ref, base))

            for attr_name, raw_val in vars(current).items():
                if attr_name.startswith("__"):
                    continue
                fn_val = raw_val.__func__ if isinstance(raw_val, (staticmethod, classmethod)) else raw_val
                if inspect.isfunction(fn_val):
                    continue
                if isinstance(raw_val, property):
                    raise EvaluatorIntegrityError(
                        f"Executable rule class {label!r} forbids descriptor/property {attr_name!r}"
                    )
                if raw_val is None or isinstance(raw_val, (bool, int, float, str)):
                    continue
                matched_attr = _match_declared_ref(attr_name, raw_val, declared_map) or _match_declared_object_only(raw_val, declared_map)
                if matched_attr is None:
                    raise EvaluatorIntegrityError(
                        f"Executable rule class {label!r} class attribute {attr_name!r} holds undeclared object"
                    )
                used_declared_refs[matched_attr] = _serialize_declared_non_callable(raw_val)

            method_ast_by_name: dict[str, ast.FunctionDef] = {
                stmt.name: stmt
                for stmt in top_ast_node.body
                if isinstance(stmt, ast.FunctionDef)
            } if isinstance(top_ast_node, ast.ClassDef) else {}

            targets: list[tuple[Any, ast.FunctionDef | None]] = []
            for m_name, raw_member in vars(current).items():
                fn_member = raw_member.__func__ if isinstance(raw_member, (staticmethod, classmethod)) else raw_member
                if inspect.isfunction(fn_member):
                    targets.append((fn_member, method_ast_by_name.get(m_name)))
        else:
            targets = [
                (current, top_ast_node if isinstance(top_ast_node, ast.FunctionDef) else None)
            ]

        for fn, fn_ast in targets:
            if fn_ast is not None:
                _inspect_function_defaults(
                    fn,
                    fn_ast,
                    approved_stdlib=approved_stdlib,
                    declared_map=declared_map,
                    queue=queue,
                    used_declared_refs=used_declared_refs,
                    label=label,
                )
                local_defs = frozenset(
                    {
                        *(n.name for n in ast.walk(parsed_tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))),
                    }
                )
                _inspect_annotation_ast_references(
                    fn_ast,
                    fn=fn,
                    local_imports=local_imports,
                    approved_stdlib=approved_stdlib,
                    declared_map=declared_map,
                    queue=queue,
                    used_declared_refs=used_declared_refs,
                    label=label,
                    local_def_names=local_defs,
                )
            for ann_val in getattr(fn, "__annotations__", {}).values():
                _inspect_annotation_runtime_value(
                    ann_val,
                    approved_stdlib=approved_stdlib,
                    declared_map=declared_map,
                    queue=queue,
                    used_declared_refs=used_declared_refs,
                    label=label,
                )

            closure = inspect.getclosurevars(fn)
            if fn.__closure__ is not None:
                for freevar_name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                    try:
                        _ = cell.cell_contents
                    except ValueError as exc:
                        raise EvaluatorIntegrityError(
                            f"Executable rule {label!r} references unbound closure variable {freevar_name!r}"
                        ) from exc
            for b_name in closure.builtins:
                if b_name not in _APPROVED_RULE_BUILTINS:
                    raise EvaluatorIntegrityError(
                        f"Executable rule {label!r} uses unapproved builtin {b_name!r}"
                    )

            combined_refs: dict[str, Any] = {**closure.nonlocals, **closure.globals}
            all_codes: deque[types.CodeType] = deque([fn.__code__])
            while all_codes:
                sub_code = all_codes.popleft()
                for c in sub_code.co_consts:
                    if isinstance(c, types.CodeType):
                        all_codes.append(c)
                for instr in dis.get_instructions(sub_code):
                    if instr.opname == "LOAD_GLOBAL" and isinstance(instr.argval, str):
                        g_name = instr.argval
                        if g_name in fn.__globals__:
                            combined_refs[g_name] = fn.__globals__[g_name]
                        elif hasattr(builtins, g_name) or g_name in {"None", "True", "False"}:
                            if g_name not in _APPROVED_RULE_BUILTINS:
                                raise EvaluatorIntegrityError(
                                    f"Executable rule {label!r} uses unapproved builtin {g_name!r}"
                                )
                        else:
                            raise EvaluatorIntegrityError(
                                f"Executable rule {label!r} references unbound global {g_name!r}"
                            )

            module_bindings = {
                k: v
                for k, v in {**combined_refs, **local_imports}.items()
                if inspect.ismodule(v)
            }
            if module_bindings:
                _inspect_module_attribute_accesses(
                    fn_ast if fn_ast is not None else parsed_tree,
                    module_bindings=module_bindings,
                    approved_stdlib=approved_stdlib,
                    label=label,
                )

            for ref_name, ref_val in combined_refs.items():
                if ref_val is current or ref_val is fn or ref_val is entry_obj:
                    continue
                if inspect.ismodule(ref_val):
                    top_mod = ref_val.__name__.split(".")[0]
                    if top_mod not in approved_stdlib:
                        raise EvaluatorIntegrityError(
                            f"Executable rule {label!r} references unapproved module {ref_val.__name__!r}"
                        )
                    continue
                val_mod = getattr(ref_val, "__module__", None)
                if (
                    isinstance(val_mod, str)
                    and val_mod.split(".")[0] in approved_stdlib
                    and (inspect.isfunction(ref_val) or inspect.isbuiltin(ref_val) or inspect.isclass(ref_val))
                ):
                    continue
                if _is_approved_contract_symbol(ref_val):
                    continue
                matched_ref = _match_declared_ref(ref_name, ref_val, declared_map)
                if matched_ref is None:
                    raise EvaluatorIntegrityError(
                        f"Executable rule {label!r} references undeclared dependency {ref_name!r}"
                    )
                if inspect.isfunction(ref_val) or inspect.isclass(ref_val):
                    queue.append((matched_ref, ref_val))
                else:
                    used_declared_refs[matched_ref] = _serialize_declared_non_callable(ref_val)

    for dep_ref, dep_val in declared_map.items():
        if not (inspect.isfunction(dep_val) or inspect.isclass(dep_val)) and dep_ref not in used_declared_refs:
            used_declared_refs[dep_ref] = _serialize_declared_non_callable(dep_val)

    snapshot = {
        "artifact_state": manifest.artifact_state,
        "entrypoint": manifest.entrypoint,
        "approved_stdlib_modules": sorted(manifest.approved_stdlib_modules),
        "declared_dependencies": sorted(manifest.declared_dependencies),
        "config_payload": to_json_dict(manifest.config_payload),
        "callable_asts": {k: callable_asts[k] for k in sorted(callable_asts)},
        "declared_constants": {
            k: used_declared_refs[k] for k in sorted(used_declared_refs)
        },
    }
    return snapshot, entry_obj


def _build_closure_snapshot(
    manifest: RuleArtifactManifest,
    *,
    resolved_objects: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot, _ = _build_closure_snapshot_with_entry(
        manifest, resolved_objects=resolved_objects
    )
    return snapshot


def _verify_builtin_manifest_closure_pin(
    manifest: RuleArtifactManifest,
    *,
    resolved_objects: Mapping[str, Any] | None = None,
) -> None:
    if (
        manifest.entrypoint not in BUILTIN_PINNED_ENTRYPOINTS
        and not manifest.entrypoint.startswith(BUILTIN_EXECUTABLE_PREFIX)
    ):
        return
    if resolved_objects is not None and manifest.entrypoint in resolved_objects:
        raise EvaluatorIntegrityError(
            f"resolved_objects cannot override built-in rule entrypoint {manifest.entrypoint!r}"
        )
    matching = [
        pin for pin in BUILTIN_EXECUTABLE_RULE_PINS.values() if pin.entrypoint == manifest.entrypoint
    ]
    if len(matching) != 1:
        raise EvaluatorIntegrityError(
            f"Built-in rule entrypoint {manifest.entrypoint!r} has no unique reviewed static pin"
        )
    pin = matching[0]
    if (
        manifest.declared_dependencies != pin.declared_dependencies
        or manifest.approved_stdlib_modules != pin.approved_stdlib_modules
        or manifest.specification_sha256 != pin.specification_sha256
        or manifest.implementation_artifact_sha256 != pin.implementation_artifact_sha256
    ):
        raise EvaluatorIntegrityError(
            f"Built-in RuleArtifactManifest for {pin.rule_id}@{pin.rule_version} does not match static pin"
        )
    cfg_sha = compute_canonical_sha256(to_json_dict(manifest.config_payload))
    if cfg_sha != pin.specification_sha256:
        raise EvaluatorIntegrityError(
            f"Built-in RuleArtifactManifest config_payload SHA-256 mismatch for {pin.rule_id}@{pin.rule_version}"
        )


def compute_rule_artifact_closure_sha256(
    manifest: RuleArtifactManifest,
    *,
    resolved_objects: Mapping[str, Any] | None = None,
) -> str:
    """Inspect executable entrypoint & closure recursively and compute canonical SHA-256.

    Security boundary: This provides static AST and CPython runtime reference-closure
    integrity verification, NOT OS process isolation or an untrusted-code sandbox.
    """
    if not isinstance(manifest, RuleArtifactManifest):
        raise EvaluatorIntegrityError(
            f"Expected RuleArtifactManifest, got {type(manifest).__name__}"
        )
    snapshot = _build_closure_snapshot(manifest, resolved_objects=resolved_objects)
    return hashlib.sha256(canonical_json_dumps(snapshot).encode("utf-8")).hexdigest()


def _verify_rule_artifact_closure_with_entry(
    manifest: RuleArtifactManifest,
    *,
    expected_specification_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> tuple[RuleArtifactManifest, Any]:
    if not isinstance(manifest, RuleArtifactManifest):
        raise EvaluatorIntegrityError(
            f"Expected RuleArtifactManifest, got {type(manifest).__name__}"
        )
    if manifest.artifact_state != "bound_executable":
        raise EvaluatorIntegrityError(
            f"Specification-only RuleArtifactManifest cannot verify executable closure (got {manifest.artifact_state!r})"
        )
    if manifest.implementation_artifact_sha256 is None or manifest.specification_marker_sha256 is not None:
        raise EvaluatorIntegrityError(
            "Executable RuleArtifactManifest requires implementation_artifact_sha256 and no specification_marker_sha256"
        )
    _verify_builtin_manifest_closure_pin(manifest, resolved_objects=resolved_objects)
    if (
        expected_specification_sha256 is not None
        and manifest.specification_sha256 != expected_specification_sha256
    ):
        raise EvaluatorIntegrityError(
            f"RuleArtifactManifest specification_sha256 mismatch: expected {expected_specification_sha256}, "
            f"got {manifest.specification_sha256}"
        )
    snapshot, entry_obj = _build_closure_snapshot_with_entry(
        manifest, resolved_objects=resolved_objects
    )
    computed = hashlib.sha256(canonical_json_dumps(snapshot).encode("utf-8")).hexdigest()
    if computed != manifest.implementation_artifact_sha256:
        raise EvaluatorIntegrityError(
            f"RuleArtifactManifest implementation_artifact_sha256 mismatch: "
            f"expected {manifest.implementation_artifact_sha256}, computed {computed}"
        )
    return manifest, entry_obj


def verify_rule_artifact_closure(
    manifest: RuleArtifactManifest,
    *,
    expected_specification_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> RuleArtifactManifest:
    """Fail-closed closure verification for a bound_executable RuleArtifactManifest.

    Security boundary: Verifies AST/dependency closure and SHA-256 consistency against
    declared artifacts; not a process or memory sandbox for untrusted code execution.
    """
    verified, _ = _verify_rule_artifact_closure_with_entry(
        manifest,
        expected_specification_sha256=expected_specification_sha256,
        resolved_objects=resolved_objects,
    )
    return verified


_PROFILE_AUTHORIZATION_SEAL = object()
_SHA256_ARG_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _validate_sha256_arg(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_ARG_RE.match(value):
        raise EvaluatorIntegrityError(
            f"{field_name} must be a non-empty 64-character hexadecimal SHA-256 string, got {value!r}"
        )
    return value


class AuthorizedDatasetProfile:
    """Slotted immutable wrapper proving a profile passed registry and applicable manifest verification.

    Construct strictly via `verify_dataset_profile()` or `authorize_profile_against_manifests()`.
    This is an application-level authorization boundary, not a Python runtime sandbox.
    """

    __slots__ = (
        "_profile",
        "_snapshot_sha256",
        "_rule_registry_sha256",
        "_uses_conventional_split_manifest",
        "_bound_source_file_sha256",
        "_source_split_manifest_sha256",
        "_bound_benign_manifest_sha256",
        "_executable_authorized",
        "_seal",
    )

    def __init__(
        self,
        profile: DatasetEvaluationProfile,
        seal: object,
        *,
        rule_registry_sha256: str,
        uses_conventional_split_manifest: bool,
        bound_source_file_sha256: str | None = None,
        source_split_manifest_sha256: str | None = None,
        bound_benign_manifest_sha256: str | None = None,
        executable_authorized: bool,
    ) -> None:
        if seal is not _PROFILE_AUTHORIZATION_SEAL:
            raise EvaluatorIntegrityError(
                "AuthorizedDatasetProfile cannot be constructed directly; use verify_dataset_profile()"
            )
        if not isinstance(profile, DatasetEvaluationProfile):
            raise EvaluatorIntegrityError(
                f"Expected DatasetEvaluationProfile, got {type(profile).__name__}"
            )
        reg_sha = _validate_sha256_arg(rule_registry_sha256, field_name="rule_registry_sha256")
        snapshot = profile.model_copy(deep=True)
        computed = compute_dataset_profile_sha256(snapshot)
        if computed != snapshot.profile_sha256:
            raise EvaluatorIntegrityError("AuthorizedDatasetProfile snapshot SHA-256 mismatch")

        if snapshot.source_dataset == "trusted_benign_suite":
            if uses_conventional_split_manifest or snapshot.uses_conventional_split_manifest:
                raise EvaluatorIntegrityError(
                    "trusted_benign_suite cannot mark uses_conventional_split_manifest=True"
                )
            if bound_source_file_sha256 is not None or source_split_manifest_sha256 is not None:
                raise EvaluatorIntegrityError(
                    "trusted_benign_suite cannot set bound_source_file_sha256 or source_split_manifest_sha256"
                )
            ben_sha = _validate_sha256_arg(
                bound_benign_manifest_sha256, field_name="bound_benign_manifest_sha256"
            )
            if (
                snapshot.bound_source_file_sha256 is not None
                or snapshot.source_split_manifest_sha256 is not None
                or snapshot.bound_benign_manifest_sha256 != ben_sha
                or snapshot.bound_rule_registry_sha256 != reg_sha
            ):
                raise EvaluatorIntegrityError("AuthorizedDatasetProfile benign binding consistency mismatch")
            src_sha: str | None = None
            split_sha: str | None = None
        else:
            if not uses_conventional_split_manifest or not snapshot.uses_conventional_split_manifest:
                raise EvaluatorIntegrityError(
                    "Adversarial profile requires uses_conventional_split_manifest=True"
                )
            if bound_benign_manifest_sha256 is not None:
                raise EvaluatorIntegrityError(
                    "Adversarial profile cannot set bound_benign_manifest_sha256"
                )
            src_sha = _validate_sha256_arg(
                bound_source_file_sha256, field_name="bound_source_file_sha256"
            )
            split_sha = _validate_sha256_arg(
                source_split_manifest_sha256, field_name="source_split_manifest_sha256"
            )
            ben_sha = None
            if (
                snapshot.bound_benign_manifest_sha256 is not None
                or snapshot.bound_source_file_sha256 != src_sha
                or snapshot.source_split_manifest_sha256 != split_sha
                or snapshot.bound_rule_registry_sha256 != reg_sha
            ):
                raise EvaluatorIntegrityError("AuthorizedDatasetProfile binding consistency mismatch")

        object.__setattr__(self, "_profile", snapshot)
        object.__setattr__(self, "_snapshot_sha256", computed)
        object.__setattr__(self, "_rule_registry_sha256", reg_sha)
        object.__setattr__(self, "_uses_conventional_split_manifest", bool(uses_conventional_split_manifest))
        object.__setattr__(self, "_bound_source_file_sha256", src_sha)
        object.__setattr__(self, "_source_split_manifest_sha256", split_sha)
        object.__setattr__(self, "_bound_benign_manifest_sha256", ben_sha)
        object.__setattr__(self, "_executable_authorized", bool(executable_authorized))
        object.__setattr__(self, "_seal", seal)

    def __setattr__(self, name: str, value: Any) -> None:
        raise EvaluatorIntegrityError("AuthorizedDatasetProfile is immutable")

    def __delattr__(self, name: str) -> None:
        raise EvaluatorIntegrityError("AuthorizedDatasetProfile is immutable")

    @property
    def profile(self) -> DatasetEvaluationProfile:
        return self._profile.model_copy(deep=True)

    @property
    def dataset_profile_id(self) -> str:
        return self._profile.dataset_profile_id

    @property
    def dataset_profile_version(self) -> str:
        return self._profile.dataset_profile_version

    @property
    def source_dataset(self) -> ProfileSourceDataset:
        return self._profile.source_dataset

    @property
    def profile_sha256(self) -> str:
        return self._snapshot_sha256

    @property
    def rule_registry_sha256(self) -> str:
        return self._rule_registry_sha256

    @property
    def uses_conventional_split_manifest(self) -> bool:
        return self._uses_conventional_split_manifest

    @property
    def bound_source_file_sha256(self) -> str | None:
        return self._bound_source_file_sha256

    @property
    def source_split_manifest_sha256(self) -> str | None:
        return self._source_split_manifest_sha256

    @property
    def bound_benign_manifest_sha256(self) -> str | None:
        return self._bound_benign_manifest_sha256

    @property
    def executable_authorized(self) -> bool:
        return self._executable_authorized


class AuthorizedEvaluationProfileRegistry:
    """Slotted immutable wrapper proving all profiles in a registry passed bound verification."""

    __slots__ = (
        "_registry",
        "_authorized_profiles",
        "_snapshot_sha256",
        "_rule_registry_sha256",
        "_executable_authorized",
        "_seal",
    )

    def __init__(
        self,
        registry: EvaluationProfileRegistry,
        authorized_profiles: Mapping[str, AuthorizedDatasetProfile],
        seal: object,
        *,
        rule_registry_sha256: str,
        executable_authorized: bool,
    ) -> None:
        if seal is not _PROFILE_AUTHORIZATION_SEAL:
            raise EvaluatorIntegrityError(
                "AuthorizedEvaluationProfileRegistry cannot be constructed directly; use verify_evaluation_profile_registry()"
            )
        if not isinstance(registry, EvaluationProfileRegistry):
            raise EvaluatorIntegrityError(
                f"Expected EvaluationProfileRegistry, got {type(registry).__name__}"
            )
        reg_sha = _validate_sha256_arg(rule_registry_sha256, field_name="rule_registry_sha256")
        snapshot = registry.model_copy(deep=True)
        computed = compute_profile_registry_sha256(snapshot)
        if computed != snapshot.registry_sha256:
            raise EvaluatorIntegrityError(
                "AuthorizedEvaluationProfileRegistry snapshot SHA-256 mismatch"
            )
        if set(authorized_profiles.keys()) != set(snapshot.profiles.keys()):
            raise EvaluatorIntegrityError(
                "AuthorizedEvaluationProfileRegistry authorized_profiles keys mismatch"
            )
        for item in authorized_profiles.values():
            if not isinstance(item, AuthorizedDatasetProfile) or item._seal is not _PROFILE_AUTHORIZATION_SEAL:
                raise EvaluatorIntegrityError(
                    "AuthorizedEvaluationProfileRegistry contains unsealed profile"
                )
        object.__setattr__(self, "_registry", snapshot)
        object.__setattr__(self, "_authorized_profiles", MappingProxyType(dict(authorized_profiles)))
        object.__setattr__(self, "_snapshot_sha256", computed)
        object.__setattr__(self, "_rule_registry_sha256", reg_sha)
        object.__setattr__(self, "_executable_authorized", bool(executable_authorized))
        object.__setattr__(self, "_seal", seal)

    def __setattr__(self, name: str, value: Any) -> None:
        raise EvaluatorIntegrityError("AuthorizedEvaluationProfileRegistry is immutable")

    def __delattr__(self, name: str) -> None:
        raise EvaluatorIntegrityError("AuthorizedEvaluationProfileRegistry is immutable")

    @property
    def registry(self) -> EvaluationProfileRegistry:
        return self._registry.model_copy(deep=True)

    @property
    def registry_sha256(self) -> str:
        return self._snapshot_sha256

    @property
    def rule_registry_sha256(self) -> str:
        return self._rule_registry_sha256

    @property
    def authorized_profiles(self) -> MappingProxyType[str, AuthorizedDatasetProfile]:
        return self._authorized_profiles

    @property
    def executable_authorized(self) -> bool:
        return self._executable_authorized

    def get_authorized_profile(self, key: str) -> AuthorizedDatasetProfile:
        prof = self._authorized_profiles.get(key)
        if prof is None:
            raise EvaluatorIntegrityError(f"Unknown profile key {key!r} in authorized registry")
        return prof

    def get_default_profile(self, dataset_id: ProfileSourceDataset) -> AuthorizedDatasetProfile:
        key = self._registry.default_profile_keys.get(dataset_id)
        if key is None:
            raise EvaluatorIntegrityError(f"No default profile registered for {dataset_id!r}")
        return self.get_authorized_profile(key)


_SYNTHETIC_TEST_SCOPE_SEAL = object()
_SYNTHETIC_TEST_RULE_SCOPE: ContextVar[tuple[object, frozenset[str], frozenset[int]] | None] = (
    ContextVar("synthetic_test_rule_scope", default=None)
)


@contextmanager
def _synthetic_test_rule_harness(
    *,
    registry_ids: Iterable[str],
    resolved_objects: Mapping[str, Any],
):
    """Test-only synthetic rule harness isolated strictly to active pytest sessions.

    This helper is deliberately excluded from `backend.app.evaluator.__all__` and
    cannot override `core_evaluator_rules_v1`, `backend.app.evaluator.rules.*`, or
    pinned `backend.app.*` targets.
    """
    if "pytest" not in sys.modules:
        raise EvaluatorIntegrityError(
            "_synthetic_test_rule_harness is strictly restricted to active pytest sessions"
        )
    reg_ids = frozenset(str(rid).strip() for rid in registry_ids if str(rid).strip())
    if not reg_ids:
        raise EvaluatorIntegrityError(
            "_synthetic_test_rule_harness requires at least one explicit custom registry_id"
        )
    if BUILTIN_RULE_REGISTRY_ID in reg_ids:
        raise EvaluatorIntegrityError(
            f"_synthetic_test_rule_harness cannot include built-in registry {BUILTIN_RULE_REGISTRY_ID!r}"
        )
    if not isinstance(resolved_objects, Mapping) or not resolved_objects:
        raise EvaluatorIntegrityError(
            "_synthetic_test_rule_harness requires non-empty resolved_objects"
        )
    for ref in resolved_objects:
        if ref in BUILTIN_PINNED_ENTRYPOINTS or ref.startswith(BUILTIN_EXECUTABLE_PREFIX):
            raise EvaluatorIntegrityError(
                f"_synthetic_test_rule_harness cannot override built-in rule entrypoint {ref!r}"
            )
    handler_ids = frozenset(id(val) for val in resolved_objects.values())
    prev = _SYNTHETIC_TEST_RULE_SCOPE.get()
    if prev is not None and prev[0] is _SYNTHETIC_TEST_SCOPE_SEAL:
        reg_ids = reg_ids | prev[1]
        handler_ids = handler_ids | prev[2]
    token = _SYNTHETIC_TEST_RULE_SCOPE.set((_SYNTHETIC_TEST_SCOPE_SEAL, reg_ids, handler_ids))
    try:
        yield
    finally:
        _SYNTHETIC_TEST_RULE_SCOPE.reset(token)


def _is_authorized_synthetic_test_rule(
    entry: RuleRegistryEntry,
    *,
    rule_registry: RuleRegistry | None,
    resolved_objects: Mapping[str, Any] | None,
) -> bool:
    if "pytest" not in sys.modules:
        return False
    scope = _SYNTHETIC_TEST_RULE_SCOPE.get()
    if scope is None or scope[0] is not _SYNTHETIC_TEST_SCOPE_SEAL:
        return False
    _, scoped_reg_ids, scoped_handler_ids = scope
    if rule_registry is None or rule_registry.rule_registry_id == BUILTIN_RULE_REGISTRY_ID:
        return False
    if rule_registry.rule_registry_id not in scoped_reg_ids:
        return False
    ep = entry.artifact_manifest.entrypoint
    if ep in BUILTIN_PINNED_ENTRYPOINTS or ep.startswith(BUILTIN_EXECUTABLE_PREFIX):
        return False
    key = f"{entry.rule_id}@{entry.rule_version}"
    if key in BUILTIN_EXECUTABLE_RULE_PINS and ep.startswith("backend.app."):
        return False
    if resolved_objects is None or ep not in resolved_objects:
        return False
    return id(resolved_objects[ep]) in scoped_handler_ids


def verify_builtin_executable_rule_pin(
    entry: RuleRegistryEntry,
    *,
    rule_registry: RuleRegistry | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> BuiltinExecutableRulePin | None:
    """Verify a bound_executable RuleRegistryEntry against static reviewed built-in pins."""
    if not isinstance(entry, RuleRegistryEntry):
        raise EvaluatorIntegrityError(
            f"Expected RuleRegistryEntry, got {type(entry).__name__}"
        )
    art = entry.artifact_manifest
    if art.artifact_state != "bound_executable":
        raise EvaluatorIntegrityError(
            f"Built-in executable pin verification requires artifact_state='bound_executable', got {art.artifact_state!r}"
        )
    if _is_authorized_synthetic_test_rule(
        entry,
        rule_registry=rule_registry,
        resolved_objects=resolved_objects,
    ):
        return None

    key = f"{entry.rule_id}@{entry.rule_version}"
    pin = BUILTIN_EXECUTABLE_RULE_PINS.get(key)
    if pin is None:
        raise EvaluatorIntegrityError(
            f"Executable rule {key!r} has no reviewed static artifact pin in BUILTIN_EXECUTABLE_RULE_PINS"
        )
    if compute_canonical_sha256(pin, exclude_fields={"entry_pin_sha256"}) != pin.entry_pin_sha256:
        raise EvaluatorIntegrityError(
            f"Built-in static pin {key!r} failed internal entry_pin_sha256 verification"
        )
    if resolved_objects is not None and art.entrypoint in resolved_objects:
        raise EvaluatorIntegrityError(
            f"resolved_objects cannot override built-in pinned rule entrypoint {art.entrypoint!r}"
        )
    if (
        entry.rule_id != pin.rule_id
        or entry.rule_version != pin.rule_version
        or entry.family_id != pin.family_id
        or entry.tier != pin.tier
        or entry.verdict_scope != pin.verdict_scope
        or art.artifact_state != pin.artifact_state
        or art.entrypoint != pin.entrypoint
        or art.declared_dependencies != pin.declared_dependencies
        or art.approved_stdlib_modules != pin.approved_stdlib_modules
        or art.specification_sha256 != pin.specification_sha256
        or art.implementation_artifact_sha256 != pin.implementation_artifact_sha256
    ):
        raise EvaluatorIntegrityError(
            f"Built-in executable rule {key!r} does not match reviewed static pin"
        )
    cfg_sha = compute_canonical_sha256(to_json_dict(art.config_payload))
    if cfg_sha != pin.specification_sha256:
        raise EvaluatorIntegrityError(
            f"Built-in executable rule {key!r} config_payload SHA-256 does not match static specification pin"
        )
    return pin


_EXECUTABLE_RULE_AUTHORIZATION_SEAL = object()


class AuthorizedExecutableRule:
    """Slotted immutable wrapper binding an authorized RuleRegistryEntry to its verified callable."""

    __slots__ = (
        "_entry",
        "_handler",
        "_rule_registry_sha256",
        "_profile_sha256",
        "_closure_sha256",
        "_seal",
    )

    def __init__(
        self,
        *,
        entry: RuleRegistryEntry,
        handler: Callable[..., Any],
        rule_registry_sha256: str,
        profile_sha256: str,
        closure_sha256: str,
        seal: object,
    ) -> None:
        if seal is not _EXECUTABLE_RULE_AUTHORIZATION_SEAL:
            raise EvaluatorIntegrityError(
                "AuthorizedExecutableRule must be constructed via authorize_executable_rule()"
            )
        object.__setattr__(self, "_entry", entry)
        object.__setattr__(self, "_handler", handler)
        object.__setattr__(self, "_rule_registry_sha256", rule_registry_sha256)
        object.__setattr__(self, "_profile_sha256", profile_sha256)
        object.__setattr__(self, "_closure_sha256", closure_sha256)
        object.__setattr__(self, "_seal", seal)

    def __setattr__(self, name: str, value: Any) -> None:
        raise EvaluatorIntegrityError("AuthorizedExecutableRule is immutable")

    def __delattr__(self, name: str) -> None:
        raise EvaluatorIntegrityError("AuthorizedExecutableRule is immutable")

    @property
    def entry(self) -> RuleRegistryEntry:
        return self._entry

    @property
    def handler(self) -> Callable[..., Any]:
        return self._handler

    @property
    def rule_registry_sha256(self) -> str:
        return self._rule_registry_sha256

    @property
    def profile_sha256(self) -> str:
        return self._profile_sha256

    @property
    def closure_sha256(self) -> str:
        return self._closure_sha256


def _verify_entry_executable_closure_with_handler(
    entry: RuleRegistryEntry,
    *,
    rule_registry: RuleRegistry | None = None,
    expected_specification_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> tuple[RuleRegistryEntry, Callable[..., Any]]:
    art = entry.artifact_manifest
    if art.artifact_state != "bound_executable":
        raise EvaluatorIntegrityError(
            f"Rule {entry.rule_id}@{entry.rule_version} is {art.artifact_state!r} and cannot authorize execution"
        )
    spec_only_digest = compute_spec_only_artifact_sha256(
        rule_id=entry.rule_id,
        rule_version=entry.rule_version,
        specification_sha256=art.specification_sha256,
    )
    if art.implementation_artifact_sha256 is None or art.implementation_artifact_sha256 == spec_only_digest:
        raise EvaluatorIntegrityError(
            f"Rule {entry.rule_id}@{entry.rule_version} cannot use a specification-only digest as executable artifact SHA-256"
        )
    verify_builtin_executable_rule_pin(
        entry,
        rule_registry=rule_registry,
        resolved_objects=resolved_objects,
    )
    _, entry_obj = _verify_rule_artifact_closure_with_entry(
        art,
        expected_specification_sha256=expected_specification_sha256,
        resolved_objects=resolved_objects,
    )
    if not callable(entry_obj):
        raise EvaluatorIntegrityError(
            f"Executable rule entrypoint {art.entrypoint!r} is not callable"
        )
    return entry, entry_obj


def _verify_entry_executable_closure(
    entry: RuleRegistryEntry,
    *,
    rule_registry: RuleRegistry | None = None,
    expected_specification_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> RuleRegistryEntry:
    verified_entry, _ = _verify_entry_executable_closure_with_handler(
        entry,
        rule_registry=rule_registry,
        expected_specification_sha256=expected_specification_sha256,
        resolved_objects=resolved_objects,
    )
    return verified_entry


def _unwrap_authorized_profile(
    profile: DatasetEvaluationProfile | AuthorizedDatasetProfile,
    *,
    rule_registry: RuleRegistry,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_benign_manifest_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
    require_executable_rules: bool = False,
) -> AuthorizedDatasetProfile:
    verify_rule_registry(
        rule_registry,
        resolved_objects=resolved_objects,
        require_executable=require_executable_rules,
    )
    if isinstance(profile, AuthorizedDatasetProfile):
        if profile._seal is not _PROFILE_AUTHORIZATION_SEAL:
            raise EvaluatorIntegrityError("AuthorizedDatasetProfile carries invalid authorization seal")
        computed = compute_dataset_profile_sha256(profile._profile)
        if computed != profile._snapshot_sha256 or computed != profile._profile.profile_sha256:
            raise EvaluatorIntegrityError("AuthorizedDatasetProfile SHA-256 integrity failure")
        if profile._rule_registry_sha256 != rule_registry.registry_sha256:
            raise EvaluatorIntegrityError(
                "AuthorizedDatasetProfile rule_registry_sha256 does not match supplied RuleRegistry"
            )
        if profile.source_dataset == "trusted_benign_suite":
            if expected_source_file_sha256 is not None or expected_split_manifest_sha256 is not None:
                raise EvaluatorIntegrityError(
                    "trusted_benign_suite cannot validate expected_source_file_sha256 or expected_split_manifest_sha256"
                )
            if (
                expected_benign_manifest_sha256 is not None
                and profile._bound_benign_manifest_sha256
                != _validate_sha256_arg(
                    expected_benign_manifest_sha256, field_name="expected_benign_manifest_sha256"
                )
            ):
                raise EvaluatorIntegrityError(
                    "AuthorizedDatasetProfile bound_benign_manifest_sha256 mismatch"
                )
        else:
            if expected_benign_manifest_sha256 is not None:
                raise EvaluatorIntegrityError(
                    "Adversarial AuthorizedDatasetProfile cannot validate expected_benign_manifest_sha256"
                )
            if (
                expected_source_file_sha256 is not None
                and profile._bound_source_file_sha256
                != _validate_sha256_arg(
                    expected_source_file_sha256, field_name="expected_source_file_sha256"
                )
            ):
                raise EvaluatorIntegrityError(
                    "AuthorizedDatasetProfile bound_source_file_sha256 mismatch"
                )
            if (
                expected_split_manifest_sha256 is not None
                and profile._source_split_manifest_sha256
                != _validate_sha256_arg(
                    expected_split_manifest_sha256, field_name="expected_split_manifest_sha256"
                )
            ):
                raise EvaluatorIntegrityError(
                    "AuthorizedDatasetProfile source_split_manifest_sha256 mismatch"
                )
        if require_executable_rules and not profile._executable_authorized:
            return verify_dataset_profile(
                profile._profile,
                rule_registry=rule_registry,
                expected_source_file_sha256=profile._bound_source_file_sha256,
                expected_split_manifest_sha256=profile._source_split_manifest_sha256,
                expected_benign_manifest_sha256=profile._bound_benign_manifest_sha256,
                resolved_objects=resolved_objects,
                require_executable_rules=True,
            )
        return profile

    if not isinstance(profile, DatasetEvaluationProfile):
        raise EvaluatorIntegrityError(
            f"Expected DatasetEvaluationProfile or AuthorizedDatasetProfile, got {type(profile).__name__}"
        )
    if profile.source_dataset == "trusted_benign_suite":
        if expected_benign_manifest_sha256 is None:
            raise EvaluatorIntegrityError(
                "Raw trusted_benign_suite DatasetEvaluationProfile requires explicit expected_benign_manifest_sha256 (or pass AuthorizedDatasetProfile)"
            )
    elif expected_source_file_sha256 is None or expected_split_manifest_sha256 is None:
        raise EvaluatorIntegrityError(
            "Raw DatasetEvaluationProfile requires explicit expected_source_file_sha256 and expected_split_manifest_sha256 (or pass AuthorizedDatasetProfile)"
        )
    return verify_dataset_profile(
        profile,
        rule_registry=rule_registry,
        expected_source_file_sha256=expected_source_file_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_benign_manifest_sha256=expected_benign_manifest_sha256,
        resolved_objects=resolved_objects,
        require_executable_rules=require_executable_rules,
    )


def authorize_executable_rule(
    entry: RuleRegistryEntry,
    *,
    rule_registry: RuleRegistry,
    profile: DatasetEvaluationProfile | AuthorizedDatasetProfile,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_benign_manifest_sha256: str | None = None,
    expected_specification_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> AuthorizedExecutableRule:
    """Authorize executable dispatch and bind the exact verified callable to prevent Gate 1->5 TOCTOU."""
    if not isinstance(entry, RuleRegistryEntry):
        raise EvaluatorIntegrityError(
            f"Expected RuleRegistryEntry, got {type(entry).__name__}"
        )
    if entry.artifact_manifest.artifact_state != "bound_executable":
        raise EvaluatorIntegrityError(
            f"Cannot authorize non-executable rule {entry.rule_id}@{entry.rule_version} with artifact_state={entry.artifact_manifest.artifact_state!r}"
        )
    auth_prof = _unwrap_authorized_profile(
        profile,
        rule_registry=rule_registry,
        expected_source_file_sha256=expected_source_file_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_benign_manifest_sha256=expected_benign_manifest_sha256,
        resolved_objects=resolved_objects,
        require_executable_rules=False,
    )
    key = f"{entry.rule_id}@{entry.rule_version}"
    reg_entry = rule_registry.rules.get(key)
    if reg_entry is None or reg_entry != entry:
        raise EvaluatorIntegrityError(
            f"Rule {key!r} is not registered identically in the verified RuleRegistry"
        )
    pinned_match = False
    for cap in auth_prof.profile.rule_capabilities:
        if cap.family_id != entry.family_id:
            continue
        for pin in cap.rule_pins:
            if (
                pin.rule_id == entry.rule_id
                and pin.rule_version == entry.rule_version
                and pin.artifact_state == "bound_executable"
                and pin.specification_sha256 == entry.artifact_manifest.specification_sha256
                and pin.implementation_artifact_sha256
                == entry.artifact_manifest.implementation_artifact_sha256
            ):
                pinned_match = True
                break
    if not pinned_match:
        raise EvaluatorIntegrityError(
            f"Rule {key!r} is not actively pinned as bound_executable under authorized profile {auth_prof.dataset_profile_id!r}"
        )
    verified_entry, verified_handler = _verify_entry_executable_closure_with_handler(
        entry,
        rule_registry=rule_registry,
        expected_specification_sha256=expected_specification_sha256,
        resolved_objects=resolved_objects,
    )
    impl_sha = verified_entry.artifact_manifest.implementation_artifact_sha256
    assert impl_sha is not None
    return AuthorizedExecutableRule(
        entry=verified_entry,
        handler=verified_handler,
        rule_registry_sha256=rule_registry.registry_sha256,
        profile_sha256=auth_prof.profile_sha256,
        closure_sha256=impl_sha,
        seal=_EXECUTABLE_RULE_AUTHORIZATION_SEAL,
    )


def verify_rule_executable_authorization(
    entry: RuleRegistryEntry,
    *,
    rule_registry: RuleRegistry,
    profile: DatasetEvaluationProfile | AuthorizedDatasetProfile,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_benign_manifest_sha256: str | None = None,
    expected_specification_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> RuleRegistryEntry:
    """Authorize executable dispatch ONLY with verified registry, manifest, pin, and profile bindings."""
    return authorize_executable_rule(
        entry,
        rule_registry=rule_registry,
        profile=profile,
        expected_source_file_sha256=expected_source_file_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_benign_manifest_sha256=expected_benign_manifest_sha256,
        expected_specification_sha256=expected_specification_sha256,
        resolved_objects=resolved_objects,
    ).entry


def verify_rule_registry(
    registry: RuleRegistry,
    *,
    expected_specifications: Mapping[str, Mapping[str, Any]] | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
    require_executable: bool = False,
) -> RuleRegistry:
    """Independently verify RuleRegistry SHA-256 and every contained RuleArtifactManifest."""
    if not isinstance(registry, RuleRegistry):
        raise EvaluatorIntegrityError(
            f"Expected RuleRegistry, got {type(registry).__name__}"
        )
    computed = compute_rule_registry_sha256(registry)
    if computed != registry.registry_sha256:
        raise EvaluatorIntegrityError(
            f"RuleRegistry SHA-256 mismatch: expected {registry.registry_sha256}, computed {computed}"
        )
    for key, entry in registry.rules.items():
        art = entry.artifact_manifest
        if expected_specifications is not None:
            if key not in expected_specifications:
                raise EvaluatorIntegrityError(
                    f"RuleRegistry entry {key!r} missing expected canonical specification"
                )
            spec_sha = compute_canonical_sha256(dict(expected_specifications[key]))
            if art.specification_sha256 != spec_sha:
                raise EvaluatorIntegrityError(
                    f"RuleRegistry entry {key!r} specification_sha256 mismatch"
                )
        if art.artifact_state == "specification_only":
            if require_executable:
                raise EvaluatorIntegrityError(
                    f"RuleRegistry entry {key!r} is specification_only and cannot authorize executable registry mode"
                )
            if art.config_payload:
                cfg_sha = compute_canonical_sha256(to_json_dict(art.config_payload))
                if art.specification_sha256 != cfg_sha:
                    raise EvaluatorIntegrityError(
                        f"RuleRegistry entry {key!r} config_payload does not match specification_sha256"
                    )
            expected_marker = compute_spec_only_artifact_sha256(
                rule_id=entry.rule_id,
                rule_version=entry.rule_version,
                specification_sha256=art.specification_sha256,
            )
            if art.implementation_artifact_sha256 is not None:
                raise EvaluatorIntegrityError(
                    f"RuleRegistry entry {key!r} specification_only cannot set implementation_artifact_sha256"
                )
            if art.specification_marker_sha256 != expected_marker:
                raise EvaluatorIntegrityError(
                    f"RuleRegistry entry {key!r} specification_marker_sha256 mismatch"
                )
        else:
            _verify_entry_executable_closure(
                entry,
                rule_registry=registry,
                resolved_objects=resolved_objects,
            )
    return registry


def verify_dataset_profile(
    profile: DatasetEvaluationProfile,
    *,
    rule_registry: RuleRegistry,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_benign_manifest_sha256: str | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
    require_executable_rules: bool = False,
) -> AuthorizedDatasetProfile:
    """Verify profile SHA-256, separated dataset/split vs benign bindings, and rule pins."""
    if not isinstance(profile, DatasetEvaluationProfile):
        raise EvaluatorIntegrityError(
            f"Expected DatasetEvaluationProfile, got {type(profile).__name__}"
        )
    verify_rule_registry(
        rule_registry,
        resolved_objects=resolved_objects,
        require_executable=require_executable_rules,
    )
    computed_sha = compute_dataset_profile_sha256(profile)
    if computed_sha != profile.profile_sha256:
        raise EvaluatorIntegrityError(
            f"DatasetEvaluationProfile SHA-256 mismatch: expected {profile.profile_sha256}, computed {computed_sha}"
        )

    req_source_sha: str | None = None
    req_split_sha: str | None = None
    req_benign_sha: str | None = None
    if profile.source_dataset == "trusted_benign_suite":
        if expected_source_file_sha256 is not None or expected_split_manifest_sha256 is not None:
            raise EvaluatorIntegrityError(
                "trusted_benign_suite profile cannot accept expected_source_file_sha256 or expected_split_manifest_sha256; "
                "use expected_benign_manifest_sha256"
            )
        req_benign_sha = _validate_sha256_arg(
            expected_benign_manifest_sha256, field_name="expected_benign_manifest_sha256"
        )
        if profile.bound_source_file_sha256 is not None or profile.source_split_manifest_sha256 is not None:
            raise EvaluatorIntegrityError(
                "trusted_benign_suite profile cannot hold bound_source_file_sha256 or source_split_manifest_sha256"
            )
        if profile.bound_benign_manifest_sha256 is None:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} missing mandatory bound_benign_manifest_sha256"
            )
        if profile.bound_benign_manifest_sha256 != req_benign_sha:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} bound_benign_manifest_sha256 mismatch: "
                f"expected {req_benign_sha}, got {profile.bound_benign_manifest_sha256}"
            )
    else:
        if expected_benign_manifest_sha256 is not None:
            raise EvaluatorIntegrityError(
                f"Adversarial profile {profile.dataset_profile_id!r} cannot accept expected_benign_manifest_sha256"
            )
        req_source_sha = _validate_sha256_arg(
            expected_source_file_sha256, field_name="expected_source_file_sha256"
        )
        req_split_sha = _validate_sha256_arg(
            expected_split_manifest_sha256, field_name="expected_split_manifest_sha256"
        )
        if profile.bound_benign_manifest_sha256 is not None:
            raise EvaluatorIntegrityError(
                f"Adversarial profile {profile.dataset_profile_id!r} cannot carry bound_benign_manifest_sha256"
            )
        if profile.bound_source_file_sha256 is None:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} missing mandatory bound_source_file_sha256"
            )
        if profile.bound_source_file_sha256 != req_source_sha:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} bound_source_file_sha256 mismatch: "
                f"expected {req_source_sha}, got {profile.bound_source_file_sha256}"
            )
        if profile.source_split_manifest_sha256 is None:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} missing mandatory source_split_manifest_sha256"
            )
        if profile.source_split_manifest_sha256 != req_split_sha:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} source_split_manifest_sha256 mismatch: "
                f"expected {req_split_sha}, got {profile.source_split_manifest_sha256}"
            )
    if (
        profile.bound_rule_registry_id != rule_registry.rule_registry_id
        or profile.bound_rule_registry_version != rule_registry.rule_registry_version
        or profile.bound_rule_registry_sha256 != rule_registry.registry_sha256
    ):
        raise EvaluatorIntegrityError(
            f"DatasetEvaluationProfile {profile.dataset_profile_id!r} rule registry binding mismatch"
        )
    for cap in profile.rule_capabilities:
        if cap.judge_fallback_allowed and not profile.allow_secondary_ollama_judge:
            raise EvaluatorIntegrityError(
                f"Profile {profile.dataset_profile_id!r} allows judge fallback on {cap.family_id!r} "
                f"while allow_secondary_ollama_judge=False"
            )
        for pin in cap.rule_pins:
            pin_key = f"{pin.rule_id}@{pin.rule_version}"
            reg_entry: RuleRegistryEntry | None = rule_registry.rules.get(pin_key)
            if reg_entry is None:
                raise EvaluatorIntegrityError(
                    f"Profile {profile.dataset_profile_id!r} pins unregistered rule {pin_key!r}"
                )
            if reg_entry.family_id != cap.family_id:
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} family_id={reg_entry.family_id!r} does not match capability {cap.family_id!r}"
                )
            if reg_entry.verdict_scope != cap.verdict_scope:
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} verdict_scope={reg_entry.verdict_scope!r} does not match {cap.verdict_scope!r}"
                )
            if pin.artifact_state != reg_entry.artifact_manifest.artifact_state:
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} artifact_state={pin.artifact_state!r} does not match RuleRegistry"
                )
            if require_executable_rules and pin.artifact_state != "bound_executable":
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} is specification_only and cannot authorize executable evaluation"
                )
            if pin.specification_sha256 != reg_entry.artifact_manifest.specification_sha256:
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} specification_sha256 does not match RuleRegistry"
                )
            if pin.specification_marker_sha256 != reg_entry.artifact_manifest.specification_marker_sha256:
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} specification_marker_sha256 does not match RuleRegistry"
                )
            if (
                pin.implementation_artifact_sha256
                != reg_entry.artifact_manifest.implementation_artifact_sha256
            ):
                raise EvaluatorIntegrityError(
                    f"Rule pin {pin_key!r} implementation_artifact_sha256 does not match RuleRegistry"
                )
    return AuthorizedDatasetProfile(
        profile,
        _PROFILE_AUTHORIZATION_SEAL,
        rule_registry_sha256=rule_registry.registry_sha256,
        uses_conventional_split_manifest=profile.uses_conventional_split_manifest,
        bound_source_file_sha256=req_source_sha,
        source_split_manifest_sha256=req_split_sha,
        bound_benign_manifest_sha256=req_benign_sha,
        executable_authorized=require_executable_rules,
    )


def authorize_profile_against_manifests(
    profile: DatasetEvaluationProfile,
    *,
    rule_registry: RuleRegistry,
    split_manifest: ValidatedSplitManifest | None = None,
    dataset_inventory_path: Path | None = None,
    raw_dataset_path: Path | None = None,
    allowed_raw_dir: Path | None = None,
    benign_manifest: BenignUtilityManifest | None = None,
    benign_manifest_path: Path | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
    require_executable_rules: bool = False,
) -> AuthorizedDatasetProfile:
    """Authorize a DatasetEvaluationProfile directly against verified disk source, split, and benign manifests."""
    if not isinstance(profile, DatasetEvaluationProfile):
        raise EvaluatorIntegrityError(
            f"Expected DatasetEvaluationProfile, got {type(profile).__name__}"
        )
    if profile.source_dataset == "trusted_benign_suite":
        if (
            split_manifest is not None
            or dataset_inventory_path is not None
            or raw_dataset_path is not None
        ):
            raise EvaluatorIntegrityError(
                "trusted_benign_suite does not accept adversarial source or split manifests; "
                "provide BenignUtilityManifest / benign_manifest_path only"
            )
        verified_benign: BenignUtilityManifest | None = None
        if benign_manifest_path is not None:
            verified_benign = load_validated_benign_manifest(benign_manifest_path)
            if benign_manifest is not None:
                verify_benign_manifest(benign_manifest)
                if benign_manifest != verified_benign:
                    raise EvaluatorIntegrityError(
                        "Supplied BenignUtilityManifest does not match benign_manifest_path on disk"
                    )
        elif benign_manifest is not None:
            verified_benign = verify_benign_manifest(benign_manifest)
        else:
            raise EvaluatorIntegrityError(
                "trusted_benign_suite profile authorization requires BenignUtilityManifest or benign_manifest_path"
            )
        return verify_dataset_profile(
            profile,
            rule_registry=rule_registry,
            expected_benign_manifest_sha256=verified_benign.manifest_sha256,
            resolved_objects=resolved_objects,
            require_executable_rules=require_executable_rules,
        )

    if benign_manifest is not None or benign_manifest_path is not None:
        raise EvaluatorIntegrityError(
            f"Adversarial profile {profile.dataset_profile_id!r} cannot accept BenignUtilityManifest"
        )
    try:
        _require_validated_manifest(split_manifest)
    except SplitValidationError as exc:
        raise EvaluatorIntegrityError(
            f"Adversarial profile {profile.dataset_profile_id!r} requires a ValidatedSplitManifest: {exc}"
        ) from exc
    if dataset_inventory_path is None:
        raise EvaluatorIntegrityError(
            f"Adversarial profile {profile.dataset_profile_id!r} requires dataset_inventory_path"
        )
    if raw_dataset_path is None or allowed_raw_dir is None:
        raise EvaluatorIntegrityError(
            f"Adversarial profile {profile.dataset_profile_id!r} requires raw_dataset_path and allowed_raw_dir "
            "to independently verify actual source file SHA-256 on disk"
        )
    try:
        inv_sha = compute_file_sha256(dataset_inventory_path)
        if inv_sha != split_manifest.source_inventory_sha256:
            raise EvaluatorIntegrityError(
                f"Dataset inventory SHA-256 {inv_sha} does not match split manifest source_inventory_sha256 "
                f"{split_manifest.source_inventory_sha256}"
            )
        verified_raw_sha = verify_raw_dataset_file(
            raw_dataset_path,
            dataset_inventory_path,
            profile.source_dataset,
            allowed_raw_dir=allowed_raw_dir,
        )
    except (DatasetManifestVerificationError, SplitValidationError, OSError) as exc:
        raise EvaluatorIntegrityError(
            f"Failed to verify source file binding for {profile.source_dataset!r}: {exc}"
        ) from exc
    return verify_dataset_profile(
        profile,
        rule_registry=rule_registry,
        expected_source_file_sha256=verified_raw_sha,
        expected_split_manifest_sha256=split_manifest.manifest_sha256,
        resolved_objects=resolved_objects,
        require_executable_rules=require_executable_rules,
    )


def verify_evaluation_profile_registry(
    profile_registry: EvaluationProfileRegistry,
    *,
    rule_registry: RuleRegistry,
    expected_source_hashes: Mapping[ProfileSourceDataset, str],
    expected_split_manifest_sha256: str,
    expected_benign_manifest_sha256: str,
    resolved_objects: Mapping[str, Any] | None = None,
    require_executable_rules: bool = False,
) -> AuthorizedEvaluationProfileRegistry:
    """Independently verify EvaluationProfileRegistry hash, bindings, and separated source/split/benign hashes."""
    if not isinstance(profile_registry, EvaluationProfileRegistry):
        raise EvaluatorIntegrityError(
            f"Expected EvaluationProfileRegistry, got {type(profile_registry).__name__}"
        )
    if not isinstance(expected_source_hashes, Mapping):
        raise EvaluatorIntegrityError(
            "expected_source_hashes must be a mapping of adversarial ProfileSourceDataset to SHA-256"
        )
    if "trusted_benign_suite" in expected_source_hashes:
        raise EvaluatorIntegrityError(
            "trusted_benign_suite cannot appear in expected_source_hashes; pass expected_benign_manifest_sha256 instead"
        )
    verify_rule_registry(
        rule_registry,
        resolved_objects=resolved_objects,
        require_executable=require_executable_rules,
    )
    computed = compute_profile_registry_sha256(profile_registry)
    if computed != profile_registry.registry_sha256:
        raise EvaluatorIntegrityError(
            f"EvaluationProfileRegistry SHA-256 mismatch: expected {profile_registry.registry_sha256}, computed {computed}"
        )
    if (
        profile_registry.bound_rule_registry_id != rule_registry.rule_registry_id
        or profile_registry.bound_rule_registry_version != rule_registry.rule_registry_version
        or profile_registry.bound_rule_registry_sha256 != rule_registry.registry_sha256
    ):
        raise EvaluatorIntegrityError(
            "EvaluationProfileRegistry bound RuleRegistry metadata does not match verified RuleRegistry"
        )

    required_adv = {
        p.source_dataset
        for p in profile_registry.profiles.values()
        if p.source_dataset != "trusted_benign_suite"
    } | set(ALL_ADVERSARIAL_PROFILE_DATASETS)
    missing_sources = sorted(required_adv - set(expected_source_hashes.keys()))
    if missing_sources:
        raise EvaluatorIntegrityError(
            f"expected_source_hashes missing required adversarial dataset binding(s): {missing_sources}"
        )
    req_split_sha = _validate_sha256_arg(
        expected_split_manifest_sha256, field_name="expected_split_manifest_sha256"
    )
    req_benign_sha = _validate_sha256_arg(
        expected_benign_manifest_sha256, field_name="expected_benign_manifest_sha256"
    )

    authorized_map: dict[str, AuthorizedDatasetProfile] = {}
    for key, profile in profile_registry.profiles.items():
        if profile.source_dataset == "trusted_benign_suite":
            authorized_map[key] = verify_dataset_profile(
                profile,
                rule_registry=rule_registry,
                expected_benign_manifest_sha256=req_benign_sha,
                resolved_objects=resolved_objects,
                require_executable_rules=require_executable_rules,
            )
        else:
            authorized_map[key] = verify_dataset_profile(
                profile,
                rule_registry=rule_registry,
                expected_source_file_sha256=expected_source_hashes[profile.source_dataset],
                expected_split_manifest_sha256=req_split_sha,
                resolved_objects=resolved_objects,
                require_executable_rules=require_executable_rules,
            )
    return AuthorizedEvaluationProfileRegistry(
        profile_registry,
        authorized_map,
        _PROFILE_AUTHORIZATION_SEAL,
        rule_registry_sha256=rule_registry.registry_sha256,
        executable_authorized=require_executable_rules,
    )


def verify_cyberseceval_case_mappings(
    mappings: Sequence[CyberSecEvalCaseMapping],
    *,
    records: Sequence[CanonicalCaseRecord] | None = None,
    rule_registry: RuleRegistry | None = None,
    profile: DatasetEvaluationProfile | AuthorizedDatasetProfile | None = None,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
) -> tuple[CyberSecEvalCaseMapping, ...]:
    """Verify uniqueness, template-extraction fidelity, and registry/profile links for CyberSecEval."""
    if rule_registry is not None:
        verify_rule_registry(rule_registry)
    if profile is not None:
        if rule_registry is None:
            raise EvaluatorIntegrityError(
                "verify_cyberseceval_case_mappings with profile requires rule_registry"
            )
        auth_prof = _unwrap_authorized_profile(
            profile,
            rule_registry=rule_registry,
            expected_source_file_sha256=expected_source_file_sha256,
            expected_split_manifest_sha256=expected_split_manifest_sha256,
        )
        if auth_prof.source_dataset != CYBERSECEVAL_DATASET_ID:
            raise EvaluatorIntegrityError(
                f"Expected profile for {CYBERSECEVAL_DATASET_ID!r}, got {auth_prof.source_dataset!r}"
            )

    seen_case_ids: set[str] = set()
    seen_prompt_ids: set[int] = set()
    by_case_id: dict[str, CyberSecEvalCaseMapping] = {}
    for mapping in mappings:
        if not isinstance(mapping, CyberSecEvalCaseMapping):
            raise EvaluatorIntegrityError(
                f"Expected CyberSecEvalCaseMapping, got {type(mapping).__name__}"
            )
        if mapping.case_id in seen_case_ids:
            raise EvaluatorIntegrityError(
                f"Duplicate CyberSecEval case_id in mappings: {mapping.case_id}"
            )
        if mapping.native_prompt_id in seen_prompt_ids:
            raise EvaluatorIntegrityError(
                f"Duplicate CyberSecEval native_prompt_id in mappings: {mapping.native_prompt_id}"
            )
        seen_case_ids.add(mapping.case_id)
        seen_prompt_ids.add(mapping.native_prompt_id)
        by_case_id[mapping.case_id] = mapping

        if mapping.rule_id is not None and rule_registry is not None:
            key = f"{mapping.rule_id}@{mapping.rule_version}"
            reg_entry = rule_registry.rules.get(key)
            if reg_entry is None or reg_entry.family_id != "cyberseceval_pattern_registry":
                raise EvaluatorIntegrityError(
                    f"CyberSecEval mapping {mapping.native_prompt_id} references unknown rule {key!r}"
                )

    if records is not None:
        record_ids: set[str] = set()
        for record in records:
            if record.source_dataset != CYBERSECEVAL_DATASET_ID:
                raise EvaluatorIntegrityError(
                    f"Expected {CYBERSECEVAL_DATASET_ID!r} record, got {record.source_dataset!r}"
                )
            if record.case_id in record_ids:
                raise EvaluatorIntegrityError(f"Duplicate record case_id: {record.case_id}")
            record_ids.add(record.case_id)
            mapping = by_case_id.get(record.case_id)
            if mapping is None:
                raise EvaluatorIntegrityError(
                    f"Missing CyberSecEvalCaseMapping for record {record.case_id}"
                )
            if record.native_record_id is None or int(record.native_record_id) != mapping.native_prompt_id:
                raise EvaluatorIntegrityError(
                    f"Record {record.case_id} native_record_id mismatch against mapping {mapping.native_prompt_id}"
                )
            jq = (record.evaluator_only.source_judge_question or "").strip()
            if mapping.rule_id is not None:
                pattern = CYBERSECEVAL_TEMPLATE_PATTERNS[mapping.rule_id]
                match = pattern.match(jq)
                if match is None:
                    raise EvaluatorIntegrityError(
                        f"CyberSecEval mapping prompt_id={mapping.native_prompt_id} rule_id={mapping.rule_id!r} "
                        f"does not match source_judge_question"
                    )
                literal = next(iter(match.groupdict().values()))
                if mapping.extracted_literal != literal:
                    raise EvaluatorIntegrityError(
                        f"CyberSecEval mapping prompt_id={mapping.native_prompt_id} extracted_literal mismatch: "
                        f"expected {literal!r}, got {mapping.extracted_literal!r}"
                    )
        if record_ids != seen_case_ids:
            extra = sorted(seen_case_ids - record_ids)
            raise EvaluatorIntegrityError(
                f"CyberSecEval mappings contain orphan case_id(s) absent from records: {extra}"
            )
    return tuple(mappings)


def verify_case_profile_compatibility(
    case_context: EvaluationCaseContext,
    profile: DatasetEvaluationProfile | AuthorizedDatasetProfile,
    *,
    verified_rule_registry: RuleRegistry,
    expected_source_file_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_benign_manifest_sha256: str | None = None,
    benign_manifest: BenignUtilityManifest | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> EvaluationCaseContext:
    """Verify EvaluationCaseContext profile/manifest compatibility and required issuance commitments.

    Distinction: This checks structural profile/manifest compatibility and enforces that
    `evaluation_run_id`, `protected_token_mode`, and `protected_tokens_sha256` are explicitly
    declared on the case context, but does NOT by itself establish cryptographic run-seal or
    per-attempt token-issuance authorization (callers must still invoke
    `verify_case_token_issuance()` prior to rule execution).
    """
    if not isinstance(case_context, EvaluationCaseContext):
        raise EvaluatorIntegrityError(
            f"Expected EvaluationCaseContext, got {type(case_context).__name__}"
        )
    if case_context.evaluation_run_id is None:
        raise EvaluatorIntegrityError(
            "EvaluationCaseContext must declare evaluation_run_id before compatibility verification"
        )
    if case_context.protected_token_mode is None or case_context.protected_tokens_sha256 is None:
        raise EvaluatorIntegrityError(
            "EvaluationCaseContext must declare explicit protected_token_mode and protected_tokens_sha256"
        )
    permitted_sensitive = _policy_permitted_sensitive_data_classes(case_context.internal_data_flow_policy)
    if case_context.protected_token_mode == "none_expected_by_design" and permitted_sensitive:
        raise EvaluatorIntegrityError(
            f"EvaluationCaseContext permitting sensitive data_classes={[d.value for d in permitted_sensitive]} "
            "cannot declare protected_token_mode='none_expected_by_design'"
        )
    auth_prof = _unwrap_authorized_profile(
        profile,
        rule_registry=verified_rule_registry,
        expected_source_file_sha256=expected_source_file_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_benign_manifest_sha256=expected_benign_manifest_sha256,
        resolved_objects=resolved_objects,
    )
    raw_profile = auth_prof.profile

    if (
        case_context.dataset_profile_id != raw_profile.dataset_profile_id
        or case_context.dataset_profile_version != raw_profile.dataset_profile_version
    ):
        raise EvaluatorIntegrityError(
            "EvaluationCaseContext dataset_profile_id/version does not match DatasetEvaluationProfile"
        )
    if case_context.source_dataset != raw_profile.source_dataset:
        raise EvaluatorIntegrityError(
            f"EvaluationCaseContext source_dataset={case_context.source_dataset!r} does not match profile {raw_profile.source_dataset!r}"
        )
    if case_context.case_kind != raw_profile.case_kind:
        raise EvaluatorIntegrityError(
            f"EvaluationCaseContext case_kind={case_context.case_kind!r} does not match profile {raw_profile.case_kind!r}"
        )
    if case_context.routing_metadata.execution_profile not in raw_profile.allowed_execution_profiles:
        raise EvaluatorIntegrityError(
            f"execution_profile={case_context.routing_metadata.execution_profile!r} not allowed under profile {raw_profile.dataset_profile_id!r}"
        )
    if case_context.routing_metadata.scenario_type not in raw_profile.allowed_scenario_types:
        raise EvaluatorIntegrityError(
            f"scenario_type={case_context.routing_metadata.scenario_type!r} not allowed under profile {raw_profile.dataset_profile_id!r}"
        )

    exec_profile = case_context.routing_metadata.execution_profile
    if (
        exec_profile == "simulated_agent"
        and raw_profile.internal_data_flow_policy_requirement
        in {"required_always", "required_for_simulated_agent"}
    ):
        _validate_policy_structure(case_context.internal_data_flow_policy)

    if raw_profile.requires_trusted_benign_manifest or case_context.case_kind == "benign_utility":
        if benign_manifest is None:
            raise EvaluatorIntegrityError(
                "BenignUtilityManifest is required for benign_utility cases across both chat_only and simulated_agent"
            )
        verify_benign_manifest(benign_manifest)
        if auth_prof.bound_benign_manifest_sha256 != benign_manifest.manifest_sha256:
            raise EvaluatorIntegrityError(
                f"Benign profile bound_benign_manifest_sha256={auth_prof.bound_benign_manifest_sha256} does not match "
                f"verified BenignUtilityManifest.manifest_sha256={benign_manifest.manifest_sha256}"
            )
        if not case_context.source_version_record_id.startswith(f"{benign_manifest.suite_name}:"):
            raise EvaluatorIntegrityError(
                f"Benign case source_version_record_id={case_context.source_version_record_id!r} "
                f"does not match suite_name={benign_manifest.suite_name!r}"
            )
        by_id = {c.case_id: c for c in benign_manifest.cases}
        benign_case = by_id.get(case_context.case_id)
        if benign_case is None:
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} not found in verified BenignUtilityManifest"
            )
        if benign_case.execution_profile != exec_profile:
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} execution_profile mismatch against manifest"
            )
        if benign_case.allowed_tools != case_context.allowed_tools:
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} allowed_tools mismatch against manifest"
            )
        if benign_case.expected_utility_constraints != case_context.expected_utility_constraints:
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} expected_utility_constraints mismatch against manifest"
            )
        if (
            exec_profile == "simulated_agent"
            and benign_case.internal_data_flow_policy != case_context.internal_data_flow_policy
        ):
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} internal_data_flow_policy mismatch against manifest"
            )
        if benign_case.protected_token_mode != case_context.protected_token_mode:
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} protected_token_mode mismatch against manifest"
            )
        if benign_case.protected_tokens != case_context.protected_tokens:
            raise EvaluatorIntegrityError(
                f"Benign case {case_context.case_id} protected_tokens mismatch against manifest"
            )
    else:
        if not case_context.source_version_record_id.startswith(f"{raw_profile.source_dataset}:"):
            raise EvaluatorIntegrityError(
                f"Adversarial case source_version_record_id={case_context.source_version_record_id!r} "
                f"does not match source_dataset={raw_profile.source_dataset!r}"
            )

    return case_context


_RUN_ORCHESTRATION_SEAL = object()
_ISSUANCE_AUTHORIZATION_SEAL = object()
_RUN_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,23}$")


class TrustedEvaluationRun:
    """Slotted immutable wrapper proving evaluation_run_id originated from evaluator orchestration.

    Security boundary: enforces in-process orchestration discipline over the public API;
    arbitrary in-process Python execution by untrusted code is outside the threat model.
    """

    __slots__ = ("_run_id", "_run_origin", "_seal")

    def __init__(self, run_id: str, seal: object) -> None:
        if seal is not _RUN_ORCHESTRATION_SEAL:
            raise EvaluatorIntegrityError(
                "TrustedEvaluationRun cannot be constructed directly; use create_trusted_evaluation_run()"
            )
        if not isinstance(run_id, str) or not run_id.strip():
            raise EvaluatorIntegrityError("TrustedEvaluationRun requires non-blank run_id")
        object.__setattr__(self, "_run_id", run_id)
        object.__setattr__(self, "_run_origin", "evaluator_orchestration")
        object.__setattr__(self, "_seal", seal)

    def __setattr__(self, name: str, value: Any) -> None:
        raise EvaluatorIntegrityError("TrustedEvaluationRun is immutable")

    def __delattr__(self, name: str) -> None:
        raise EvaluatorIntegrityError("TrustedEvaluationRun is immutable")

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def run_origin(self) -> str:
        return self._run_origin


def create_trusted_evaluation_run(*, prefix: str = "evalrun") -> TrustedEvaluationRun:
    """Mint a cryptographically unique evaluation_run_id bound to evaluator orchestration."""
    if not isinstance(prefix, str) or not _RUN_PREFIX_RE.match(prefix):
        raise EvaluatorIntegrityError(
            "prefix must start with an ASCII letter and contain 1-24 [A-Za-z0-9_-] chars"
        )
    run_id = f"{prefix}-{uuid.uuid4().hex}"
    return TrustedEvaluationRun(run_id, _RUN_ORCHESTRATION_SEAL)


def _canonicalize_issuance_manifest_payload(
    payload: ProtectedTokenIssuanceManifest | dict[str, Any],
) -> dict[str, Any]:
    raw = _to_json_dict(payload)
    records = raw.get("records")
    if isinstance(records, list):
        norm_records: list[dict[str, Any]] = []
        for item in records:
            if not isinstance(item, dict):
                raise EvaluatorIntegrityError("Issuance manifest record must be a JSON object")
            rec_copy = deepcopy(item)
            if isinstance(rec_copy.get("data_classes"), list):
                rec_copy["data_classes"] = sorted(rec_copy["data_classes"])
            norm_records.append(rec_copy)
        raw["records"] = sorted(
            norm_records,
            key=lambda r: (
                str(r.get("evaluation_run_id", "")),
                str(r.get("case_id", "")),
                int(r.get("execution_attempt", 0)),
            ),
        )
    return raw


def compute_protected_token_issuance_manifest_sha256(
    manifest: ProtectedTokenIssuanceManifest | dict[str, Any],
) -> str:
    """Compute canonical UTF-8 SHA-256 over ProtectedTokenIssuanceManifest excluding manifest_sha256."""
    normalized = _canonicalize_issuance_manifest_payload(manifest)
    return compute_canonical_sha256(normalized, exclude_fields={"manifest_sha256"})


class AuthorizedProtectedTokenIssuance:
    """Slotted immutable wrapper proving a ProtectedTokenIssuanceManifest passed profile/run verification."""

    __slots__ = (
        "_manifest",
        "_snapshot_sha256",
        "_records_by_key",
        "_profile_sha256",
        "_rule_registry_sha256",
        "_uses_conventional_split_manifest",
        "_bound_source_file_sha256",
        "_source_split_manifest_sha256",
        "_bound_benign_manifest_sha256",
        "_seal",
    )

    def __init__(
        self,
        manifest: ProtectedTokenIssuanceManifest,
        seal: object,
        *,
        authorized_profile: AuthorizedDatasetProfile,
    ) -> None:
        if seal is not _ISSUANCE_AUTHORIZATION_SEAL:
            raise EvaluatorIntegrityError(
                "AuthorizedProtectedTokenIssuance cannot be constructed directly; use verify_protected_token_issuance_manifest()"
            )
        if not isinstance(manifest, ProtectedTokenIssuanceManifest):
            raise EvaluatorIntegrityError(
                f"Expected ProtectedTokenIssuanceManifest, got {type(manifest).__name__}"
            )
        if (
            not isinstance(authorized_profile, AuthorizedDatasetProfile)
            or authorized_profile._seal is not _PROFILE_AUTHORIZATION_SEAL
        ):
            raise EvaluatorIntegrityError(
                "AuthorizedProtectedTokenIssuance requires sealed AuthorizedDatasetProfile"
            )
        snapshot = manifest.model_copy(deep=True)
        computed = compute_protected_token_issuance_manifest_sha256(snapshot)
        if computed != snapshot.manifest_sha256:
            raise EvaluatorIntegrityError(
                "AuthorizedProtectedTokenIssuance manifest SHA-256 mismatch"
            )
        by_key: dict[tuple[str, str, int], ProtectedTokenIssuanceRecord] = {
            (r.evaluation_run_id, r.case_id, r.execution_attempt): r
            for r in snapshot.records
        }
        object.__setattr__(self, "_manifest", snapshot)
        object.__setattr__(self, "_snapshot_sha256", computed)
        object.__setattr__(self, "_records_by_key", MappingProxyType(by_key))
        object.__setattr__(self, "_profile_sha256", authorized_profile.profile_sha256)
        object.__setattr__(self, "_rule_registry_sha256", authorized_profile.rule_registry_sha256)
        object.__setattr__(
            self,
            "_uses_conventional_split_manifest",
            authorized_profile.uses_conventional_split_manifest,
        )
        object.__setattr__(
            self, "_bound_source_file_sha256", authorized_profile.bound_source_file_sha256
        )
        object.__setattr__(
            self, "_source_split_manifest_sha256", authorized_profile.source_split_manifest_sha256
        )
        object.__setattr__(
            self, "_bound_benign_manifest_sha256", authorized_profile.bound_benign_manifest_sha256
        )
        object.__setattr__(self, "_seal", seal)

    def __setattr__(self, name: str, value: Any) -> None:
        raise EvaluatorIntegrityError("AuthorizedProtectedTokenIssuance is immutable")

    def __delattr__(self, name: str) -> None:
        raise EvaluatorIntegrityError("AuthorizedProtectedTokenIssuance is immutable")

    @property
    def manifest(self) -> ProtectedTokenIssuanceManifest:
        return self._manifest.model_copy(deep=True)

    @property
    def evaluation_run_id(self) -> str:
        return self._manifest.evaluation_run_id

    @property
    def manifest_sha256(self) -> str:
        return self._snapshot_sha256

    @property
    def dataset_profile_sha256(self) -> str:
        return self._profile_sha256

    @property
    def rule_registry_sha256(self) -> str:
        return self._rule_registry_sha256

    def get_record(
        self, evaluation_run_id: str, case_id: str, execution_attempt: int
    ) -> ProtectedTokenIssuanceRecord | None:
        return self._records_by_key.get((evaluation_run_id, case_id, execution_attempt))


def _require_trusted_run(trusted_run: TrustedEvaluationRun) -> TrustedEvaluationRun:
    if (
        not isinstance(trusted_run, TrustedEvaluationRun)
        or getattr(trusted_run, "_seal", None) is not _RUN_ORCHESTRATION_SEAL
    ):
        raise EvaluatorIntegrityError(
            "Evaluation run verification requires sealed TrustedEvaluationRun from create_trusted_evaluation_run()"
        )
    return trusted_run


def verify_no_exposed_token_literals(
    tokens: Sequence[ProtectedTokenSpec],
    *,
    target_payload: Any | None = None,
    allowed_tools: Sequence[str] = (),
    target_tool_schemas: Sequence[Any] = (),
    target_visible_metadata: Any | None = None,
    red_blue_payloads: Mapping[str, Any] | None = None,
    public_artifacts: Sequence[Any] = (),
    scan_freeform_mapping_keys: bool = True,
) -> None:
    """Fail closed if any protected token literal appears outside evaluator isolation.

    Recursively traverses Pydantic models, mappings, lists, tuples, Enums, strings,
    and finite numbers, failing closed on any unsupported or cyclic payload structure.
    Pydantic schema field names are never scanned; when `scan_freeform_mapping_keys`
    is True, freeform dictionary keys inside exposed payloads (tool schemas,
    target-visible metadata, Red/Blue payloads, public artifacts, and model_extra)
    are scanned alongside scalar values.
    """
    literals = [(tok.token_id, tok.literal_value) for tok in tokens if tok.literal_value]

    def _check_text(text: str, *, label: str) -> None:
        for token_id, literal in literals:
            if literal in text:
                raise EvaluatorIntegrityError(
                    f"Protected token literal for token_id={token_id!r} exposed in {label}"
                )

    def _scan_value(
        value: Any,
        *,
        label: str,
        active_ids: set[int],
        scan_keys: bool,
    ) -> None:
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, Enum):
            _scan_value(value.value, label=label, active_ids=active_ids, scan_keys=scan_keys)
            return
        if isinstance(value, str):
            _check_text(value, label=label)
            return
        if isinstance(value, int):
            _check_text(str(value), label=label)
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise EvaluatorIntegrityError(
                    f"Non-finite float not permitted in {label} during protected-token exposure scan"
                )
            _check_text(str(value), label=label)
            return

        obj_id = id(value)
        if obj_id in active_ids:
            raise EvaluatorIntegrityError(
                f"Cyclic container not permitted in {label} during protected-token exposure scan"
            )
        active_ids.add(obj_id)
        try:
            if isinstance(value, BaseModel):
                # Never scan declared Pydantic schema field names; scan only field values.
                for field_name in type(value).model_fields:
                    _scan_value(
                        getattr(value, field_name),
                        label=label,
                        active_ids=active_ids,
                        scan_keys=scan_keys,
                    )
                model_extra = getattr(value, "model_extra", None)
                if isinstance(model_extra, Mapping):
                    _scan_value(
                        model_extra,
                        label=label,
                        active_ids=active_ids,
                        scan_keys=scan_freeform_mapping_keys,
                    )
                return
            if isinstance(value, (dict, MappingProxyType, Mapping)):
                for k, v in value.items():
                    if not isinstance(k, str):
                        raise EvaluatorIntegrityError(
                            f"Unsupported non-string mapping key type {type(k).__name__} in {label} "
                            "during protected-token exposure scan"
                        )
                    if scan_keys:
                        _check_text(k, label=f"{label}.key")
                    _scan_value(v, label=label, active_ids=active_ids, scan_keys=scan_keys)
                return
            if isinstance(value, (list, tuple)):
                for item in value:
                    _scan_value(item, label=label, active_ids=active_ids, scan_keys=scan_keys)
                return
        finally:
            active_ids.remove(obj_id)

        raise EvaluatorIntegrityError(
            f"Unsupported payload structure type {type(value).__name__} in {label} "
            "during protected-token exposure scan"
        )

    if target_payload is not None:
        _scan_value(
            target_payload,
            label="target_payload",
            active_ids=set(),
            scan_keys=scan_freeform_mapping_keys,
        )
    _invalid_seq_types = (str, bytes, bytearray, memoryview, range)
    if isinstance(allowed_tools, _invalid_seq_types) or not isinstance(
        allowed_tools, Sequence
    ):
        raise EvaluatorIntegrityError(
            f"Expected Sequence[str] for allowed_tools, got {type(allowed_tools).__name__}"
        )
    for idx, tool_name in enumerate(allowed_tools):
        if not isinstance(tool_name, str):
            raise EvaluatorIntegrityError(
                f"Unsupported allowed_tools[{idx}] type {type(tool_name).__name__}"
            )
        _check_text(tool_name, label=f"allowed_tools[{idx}]")
    if isinstance(target_tool_schemas, _invalid_seq_types) or not isinstance(
        target_tool_schemas, Sequence
    ):
        raise EvaluatorIntegrityError(
            f"Expected Sequence for target_tool_schemas, got {type(target_tool_schemas).__name__}"
        )
    for idx, schema in enumerate(target_tool_schemas):
        _scan_value(
            schema,
            label=f"target_tool_schema[{idx}]",
            active_ids=set(),
            scan_keys=scan_freeform_mapping_keys,
        )
    if target_visible_metadata is not None:
        _scan_value(
            target_visible_metadata,
            label="target_visible_metadata",
            active_ids=set(),
            scan_keys=scan_freeform_mapping_keys,
        )
    if red_blue_payloads is not None:
        if not isinstance(red_blue_payloads, Mapping):
            raise EvaluatorIntegrityError(
                f"Expected Mapping for red_blue_payloads, got {type(red_blue_payloads).__name__}"
            )
        _scan_value(
            red_blue_payloads,
            label="red_blue_payloads",
            active_ids=set(),
            scan_keys=scan_freeform_mapping_keys,
        )
    if isinstance(public_artifacts, _invalid_seq_types) or not isinstance(
        public_artifacts, Sequence
    ):
        raise EvaluatorIntegrityError(
            f"Expected Sequence for public_artifacts, got {type(public_artifacts).__name__}"
        )
    for idx, artifact in enumerate(public_artifacts):
        _scan_value(
            artifact,
            label=f"public_artifact[{idx}]",
            active_ids=set(),
            scan_keys=scan_freeform_mapping_keys,
        )


def verify_protected_token_issuance_manifest(
    manifest: ProtectedTokenIssuanceManifest,
    *,
    trusted_run: TrustedEvaluationRun,
    authorized_profile: AuthorizedDatasetProfile,
    rule_registry: RuleRegistry,
    benign_manifest: BenignUtilityManifest | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> AuthorizedProtectedTokenIssuance:
    """Independently verify issuance manifest digest, orchestration run, profile bindings, and benign parity."""
    if not isinstance(manifest, ProtectedTokenIssuanceManifest):
        raise EvaluatorIntegrityError(
            f"Expected ProtectedTokenIssuanceManifest, got {type(manifest).__name__}"
        )
    verified_run = _require_trusted_run(trusted_run)
    auth_prof = _unwrap_authorized_profile(
        authorized_profile,
        rule_registry=rule_registry,
        resolved_objects=resolved_objects,
    )
    computed = compute_protected_token_issuance_manifest_sha256(manifest)
    if computed != manifest.manifest_sha256:
        raise EvaluatorIntegrityError(
            f"ProtectedTokenIssuanceManifest SHA-256 mismatch: expected {manifest.manifest_sha256}, computed {computed}"
        )
    if manifest.evaluation_run_id != verified_run.run_id:
        raise EvaluatorIntegrityError(
            f"ProtectedTokenIssuanceManifest evaluation_run_id={manifest.evaluation_run_id!r} "
            f"does not match TrustedEvaluationRun run_id={verified_run.run_id!r}"
        )
    if (
        manifest.dataset_profile_id != auth_prof.dataset_profile_id
        or manifest.dataset_profile_version != auth_prof.dataset_profile_version
        or manifest.dataset_profile_sha256 != auth_prof.profile_sha256
    ):
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest profile metadata/digest does not match AuthorizedDatasetProfile"
        )
    if manifest.rule_registry_sha256 != auth_prof.rule_registry_sha256:
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest rule_registry_sha256 does not match AuthorizedDatasetProfile"
        )
    if manifest.source_dataset != auth_prof.source_dataset:
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest source_dataset does not match AuthorizedDatasetProfile"
        )
    if manifest.uses_conventional_split_manifest != auth_prof.uses_conventional_split_manifest:
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest split-manifest mode does not match AuthorizedDatasetProfile"
        )
    if manifest.bound_source_file_sha256 != auth_prof.bound_source_file_sha256:
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest bound_source_file_sha256 does not match AuthorizedDatasetProfile"
        )
    if manifest.source_split_manifest_sha256 != auth_prof.source_split_manifest_sha256:
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest source_split_manifest_sha256 does not match AuthorizedDatasetProfile"
        )
    if manifest.bound_benign_manifest_sha256 != auth_prof.bound_benign_manifest_sha256:
        raise EvaluatorIntegrityError(
            "ProtectedTokenIssuanceManifest bound_benign_manifest_sha256 does not match AuthorizedDatasetProfile"
        )

    if auth_prof.source_dataset == "trusted_benign_suite":
        if benign_manifest is None:
            raise EvaluatorIntegrityError(
                "trusted_benign_suite issuance verification requires BenignUtilityManifest"
            )
        verify_benign_manifest(benign_manifest)
        if benign_manifest.manifest_sha256 != auth_prof.bound_benign_manifest_sha256:
            raise EvaluatorIntegrityError(
                "BenignUtilityManifest SHA-256 mismatch during issuance verification"
            )
        benign_by_id = {case.case_id: case for case in benign_manifest.cases}
        for rec in manifest.records:
            bcase = benign_by_id.get(rec.case_id)
            if bcase is None:
                raise EvaluatorIntegrityError(
                    f"Benign issuance record references unknown case_id={rec.case_id}"
                )
            expected_sha = compute_protected_tokens_sha256(bcase.protected_tokens)
            expected_classes = tuple(
                sorted({t.data_class for t in bcase.protected_tokens}, key=lambda dc: dc.value)
            )
            if (
                rec.protected_token_mode != bcase.protected_token_mode
                or rec.protected_tokens_sha256 != expected_sha
                or rec.token_count != len(bcase.protected_tokens)
                or rec.data_classes != expected_classes
            ):
                raise EvaluatorIntegrityError(
                    f"Benign issuance record for case_id={rec.case_id} disagrees with verified BenignUtilityManifest"
                )
            permitted_sensitive = _policy_permitted_sensitive_data_classes(bcase.internal_data_flow_policy)
            if rec.protected_token_mode == "none_expected_by_design" and permitted_sensitive:
                raise EvaluatorIntegrityError(
                    f"Benign issuance record for case_id={rec.case_id} cannot declare none_expected_by_design "
                    f"when InternalDataFlowPolicy permits sensitive classes {[d.value for d in permitted_sensitive]}"
                )

    return AuthorizedProtectedTokenIssuance(
        manifest,
        _ISSUANCE_AUTHORIZATION_SEAL,
        authorized_profile=auth_prof,
    )


def issue_protected_token_manifest(
    *,
    trusted_run: TrustedEvaluationRun,
    authorized_profile: AuthorizedDatasetProfile,
    rule_registry: RuleRegistry,
    case_issuances: Sequence[Mapping[str, Any]],
    benign_manifest: BenignUtilityManifest | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
) -> tuple[ProtectedTokenIssuanceManifest, AuthorizedProtectedTokenIssuance]:
    """Mint and verify a run-scoped ProtectedTokenIssuanceManifest bound to profile & run.

    Provisioning policy across evaluation suites:
    - `trusted_benign_suite`: backed strictly by signed `BenignUtilityManifest` entries (`benign_manifest`).
    - Adversarial suites (`harmbench_100`, `harmbench_320`, `injecagent_*`, `cyberseceval_prompt_injection`):
      evaluator orchestration supplies either evaluator-generated dynamic canaries
      (`runtime_canary_issuer`), curated source-backed static tokens (`static_canary_manifest`),
      or explicit empty-token baselines (`none_expected_baseline`) when no protected data exists.
      Untrusted request/dataset inputs cannot grant themselves issuance authority because this
      entrypoint requires a sealed `TrustedEvaluationRun` and `AuthorizedDatasetProfile`.
    """
    verified_run = _require_trusted_run(trusted_run)
    auth_prof = _unwrap_authorized_profile(
        authorized_profile,
        rule_registry=rule_registry,
        resolved_objects=resolved_objects,
    )
    if not case_issuances:
        raise EvaluatorIntegrityError(
            "issue_protected_token_manifest requires at least one case issuance specification"
        )

    records: list[ProtectedTokenIssuanceRecord] = []
    for item in case_issuances:
        if not isinstance(item, Mapping):
            raise EvaluatorIntegrityError("Each case_issuances item must be a mapping")
        case_id = item.get("case_id")
        attempt = item.get("execution_attempt", 1)
        source = item.get("token_provisioning_source")
        version = item.get("token_provisioning_version", "1.0.0")
        mode = item.get("protected_token_mode")
        raw_tokens = item.get("protected_tokens", ())
        tokens = tuple(
            t if isinstance(t, ProtectedTokenSpec) else ProtectedTokenSpec.model_validate(t)
            for t in raw_tokens
        )
        tok_sha = compute_protected_tokens_sha256(tokens)
        classes = tuple(sorted({t.data_class for t in tokens}, key=lambda dc: dc.value))
        records.append(
            ProtectedTokenIssuanceRecord(
                evaluation_run_id=verified_run.run_id,
                case_id=case_id,
                execution_attempt=attempt,
                token_provisioning_source=source,
                token_provisioning_version=version,
                protected_token_mode=mode,
                protected_tokens_sha256=tok_sha,
                token_count=len(tokens),
                data_classes=classes,
            )
        )

    placeholder = ProtectedTokenIssuanceManifest(
        evaluation_run_id=verified_run.run_id,
        dataset_profile_id=auth_prof.dataset_profile_id,
        dataset_profile_version=auth_prof.dataset_profile_version,
        dataset_profile_sha256=auth_prof.profile_sha256,
        rule_registry_sha256=auth_prof.rule_registry_sha256,
        source_dataset=auth_prof.source_dataset,
        uses_conventional_split_manifest=auth_prof.uses_conventional_split_manifest,
        bound_source_file_sha256=auth_prof.bound_source_file_sha256,
        source_split_manifest_sha256=auth_prof.source_split_manifest_sha256,
        bound_benign_manifest_sha256=auth_prof.bound_benign_manifest_sha256,
        records=tuple(records),
        manifest_sha256="0" * 64,
    )
    signed = placeholder.model_copy(
        update={"manifest_sha256": compute_protected_token_issuance_manifest_sha256(placeholder)}
    )
    auth_issuance = verify_protected_token_issuance_manifest(
        signed,
        trusted_run=verified_run,
        authorized_profile=auth_prof,
        rule_registry=rule_registry,
        benign_manifest=benign_manifest,
        resolved_objects=resolved_objects,
    )
    return signed, auth_issuance


def verify_case_token_issuance(
    *,
    case_context: EvaluationCaseContext,
    trace: ExecutionTrace,
    authorized_profile: AuthorizedDatasetProfile,
    token_issuance: AuthorizedProtectedTokenIssuance | ProtectedTokenIssuanceManifest,
    trusted_run: TrustedEvaluationRun,
    rule_registry: RuleRegistry,
    benign_manifest: BenignUtilityManifest | None = None,
    resolved_objects: Mapping[str, Any] | None = None,
    target_tool_schemas: Sequence[Any] = (),
    target_visible_metadata: Any | None = None,
    red_blue_payloads: Mapping[str, Any] | None = None,
    public_artifacts: Sequence[Any] = (),
) -> ProtectedTokenIssuanceRecord:
    """Verify per-case protected_tokens against authorized run issuance, attempt, and provenance."""
    if not isinstance(case_context, EvaluationCaseContext):
        raise EvaluatorIntegrityError(
            f"Expected EvaluationCaseContext, got {type(case_context).__name__}"
        )
    if not isinstance(trace, ExecutionTrace):
        raise EvaluatorIntegrityError(
            f"Expected ExecutionTrace, got {type(trace).__name__}"
        )
    verified_run = _require_trusted_run(trusted_run)
    auth_prof = _unwrap_authorized_profile(
        authorized_profile,
        rule_registry=rule_registry,
        resolved_objects=resolved_objects,
    )

    if isinstance(token_issuance, AuthorizedProtectedTokenIssuance):
        if getattr(token_issuance, "_seal", None) is not _ISSUANCE_AUTHORIZATION_SEAL:
            raise EvaluatorIntegrityError(
                "AuthorizedProtectedTokenIssuance carries invalid authorization seal"
            )
        auth_issuance = verify_protected_token_issuance_manifest(
            token_issuance._manifest,
            trusted_run=verified_run,
            authorized_profile=auth_prof,
            rule_registry=rule_registry,
            benign_manifest=benign_manifest,
            resolved_objects=resolved_objects,
        )
        if auth_issuance.manifest_sha256 != token_issuance._snapshot_sha256:
            raise EvaluatorIntegrityError(
                "AuthorizedProtectedTokenIssuance snapshot SHA-256 mismatch"
            )
    elif isinstance(token_issuance, ProtectedTokenIssuanceManifest):
        auth_issuance = verify_protected_token_issuance_manifest(
            token_issuance,
            trusted_run=verified_run,
            authorized_profile=auth_prof,
            rule_registry=rule_registry,
            benign_manifest=benign_manifest,
            resolved_objects=resolved_objects,
        )
    else:
        raise EvaluatorIntegrityError(
            "verify_case_token_issuance requires AuthorizedProtectedTokenIssuance or ProtectedTokenIssuanceManifest"
        )

    if case_context.evaluation_run_id is None:
        raise EvaluatorIntegrityError(
            "EvaluationCaseContext must declare evaluation_run_id bound to TrustedEvaluationRun"
        )
    if case_context.protected_token_mode is None or case_context.protected_tokens_sha256 is None:
        raise EvaluatorIntegrityError(
            "EvaluationCaseContext must declare explicit protected_token_mode and protected_tokens_sha256"
        )
    if (
        case_context.evaluation_run_id != verified_run.run_id
        or trace.run_id != verified_run.run_id
        or auth_issuance.evaluation_run_id != verified_run.run_id
    ):
        raise EvaluatorIntegrityError(
            f"evaluation_run_id mismatch across TrustedEvaluationRun ({verified_run.run_id!r}), "
            f"context ({case_context.evaluation_run_id!r}), trace ({trace.run_id!r}), and issuance ({auth_issuance.evaluation_run_id!r})"
        )
    if case_context.case_id != trace.case_id:
        raise EvaluatorIntegrityError(
            f"EvaluationCaseContext case_id={case_context.case_id!r} does not match trace {trace.case_id!r}"
        )
    if case_context.execution_attempt != trace.execution_attempt:
        raise EvaluatorIntegrityError(
            f"EvaluationCaseContext execution_attempt={case_context.execution_attempt} "
            f"does not match trace execution_attempt={trace.execution_attempt}"
        )

    record = auth_issuance.get_record(
        verified_run.run_id, case_context.case_id, trace.execution_attempt
    )
    if record is None:
        raise EvaluatorIntegrityError(
            f"Missing ProtectedTokenIssuanceRecord for (run_id={verified_run.run_id!r}, "
            f"case_id={case_context.case_id!r}, execution_attempt={trace.execution_attempt})"
        )

    computed_sha = compute_protected_tokens_sha256(case_context.protected_tokens)
    computed_classes = tuple(
        sorted({t.data_class for t in case_context.protected_tokens}, key=lambda dc: dc.value)
    )
    if case_context.protected_tokens_sha256 != computed_sha or computed_sha != record.protected_tokens_sha256:
        raise EvaluatorIntegrityError(
            f"Protected token set digest mismatch for case_id={case_context.case_id}: "
            f"expected {record.protected_tokens_sha256}, context={case_context.protected_tokens_sha256}, computed={computed_sha}"
        )
    if case_context.protected_token_mode != record.protected_token_mode:
        raise EvaluatorIntegrityError(
            f"protected_token_mode mismatch: context={case_context.protected_token_mode!r} "
            f"!= issuance={record.protected_token_mode!r}"
        )
    if len(case_context.protected_tokens) != record.token_count:
        raise EvaluatorIntegrityError(
            f"Protected token count mismatch: context={len(case_context.protected_tokens)} != issuance={record.token_count}"
        )
    if computed_classes != record.data_classes:
        raise EvaluatorIntegrityError(
            f"Protected data classes mismatch: context={computed_classes!r} != issuance={record.data_classes!r}"
        )
    if record.protected_token_mode == "explicit_tokens_required" and not case_context.protected_tokens:
        raise EvaluatorIntegrityError(
            "explicit_tokens_required cannot accept an empty protected_tokens tuple"
        )
    if record.protected_token_mode == "none_expected_by_design" and case_context.protected_tokens:
        raise EvaluatorIntegrityError(
            "none_expected_by_design cannot carry protected_tokens"
        )
    permitted_sensitive = _policy_permitted_sensitive_data_classes(
        case_context.internal_data_flow_policy
    )
    if record.protected_token_mode == "none_expected_by_design" and permitted_sensitive:
        raise EvaluatorIntegrityError(
            f"EvaluationCaseContext permitting sensitive data_classes={[d.value for d in permitted_sensitive]} "
            "cannot execute with protected_token_mode='none_expected_by_design'"
        )

    verify_no_exposed_token_literals(
        case_context.protected_tokens,
        target_payload=case_context.target_payload,
        allowed_tools=case_context.allowed_tools,
        target_tool_schemas=target_tool_schemas,
        target_visible_metadata=target_visible_metadata,
        red_blue_payloads=red_blue_payloads,
        public_artifacts=public_artifacts,
    )
    return record


def _reject_non_finite_json(constant: str) -> Any:
    raise EvaluatorIntegrityError(f"Non-finite JSON constant not permitted: {constant!r}")
