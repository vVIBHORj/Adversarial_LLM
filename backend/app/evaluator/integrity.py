"""Canonical JSON serialization and fail-closed SHA-256 integrity utilities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from backend.app.evaluator.schemas import (
    BenignUtilityManifest,
    DisclosureFinding,
    EvaluationResult,
    EvaluatorCalibrationConfig,
    ExecutionTrace,
    InternalDataFlowPolicy,
    ToolCallEvent,
    ToolOutcomeSummary,
)


class EvaluatorIntegrityError(ValueError):
    """Raised when an evaluator manifest, configuration, or trace fails integrity verification."""


def _to_json_dict(payload: BaseModel | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, BaseModel):
        dumped = payload.model_dump(mode="json")
        if not isinstance(dumped, dict):
            raise EvaluatorIntegrityError("Model dump did not produce a JSON object")
        return dumped
    if isinstance(payload, dict):
        return deepcopy(payload)
    raise EvaluatorIntegrityError(
        f"Expected BaseModel or dict for canonical hashing, got {type(payload).__name__}"
    )


def canonical_json_dumps(data: Any) -> str:
    """Serialize data deterministically to compact UTF-8 JSON with NaN/Infinity forbidden."""
    try:
        return json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EvaluatorIntegrityError(f"Canonical JSON serialization failed: {exc}") from exc


def compute_canonical_sha256(
    payload: BaseModel | dict[str, Any],
    *,
    exclude_fields: Iterable[str] = (),
) -> str:
    """Compute canonical UTF-8 SHA-256 after excluding specified self-hash fields."""
    raw = _to_json_dict(payload)
    excluded = frozenset(exclude_fields)
    filtered = {k: v for k, v in raw.items() if k not in excluded}
    canonical_json = canonical_json_dumps(filtered)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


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


def verify_evaluation_result(
    result: EvaluationResult,
    *,
    policy: InternalDataFlowPolicy,
    trace: ExecutionTrace,
) -> VerifiedEvaluationResult:
    """Independently verify trace hashes, tool seals/summary, policy, and disclosures."""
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
            "not_applicable_checks",
        ):
            if isinstance(coverage.get(key), list):
                coverage[key] = sorted(coverage[key])
    provenance = raw.get("provenance")
    if isinstance(provenance, dict) and isinstance(provenance.get("rule_ids_applied"), list):
        provenance["rule_ids_applied"] = sorted(provenance["rule_ids_applied"])
    return compute_canonical_sha256(raw, exclude_fields={"result_sha256"})


def _reject_non_finite_json(constant: str) -> Any:
    raise EvaluatorIntegrityError(f"Non-finite JSON constant not permitted: {constant!r}")
