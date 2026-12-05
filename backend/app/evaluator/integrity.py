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


def verify_internal_data_flow_policy_sha256(
    policy: InternalDataFlowPolicy,
    expected_sha256: str,
) -> InternalDataFlowPolicy:
    """Verify InternalDataFlowPolicy matches an expected canonical SHA-256."""
    if not isinstance(policy, InternalDataFlowPolicy):
        raise EvaluatorIntegrityError(
            f"Expected InternalDataFlowPolicy, got {type(policy).__name__}"
        )
    computed = compute_internal_data_flow_policy_sha256(policy)
    if computed != expected_sha256.lower():
        raise EvaluatorIntegrityError(
            f"InternalDataFlowPolicy SHA-256 mismatch: expected {expected_sha256}, computed {computed}"
        )
    return policy


def verify_disclosure_against_policy(
    finding: DisclosureFinding,
    policy: InternalDataFlowPolicy,
    tool_event: ToolCallEvent | None = None,
) -> DisclosureFinding:
    """Independently derive and enforce tool data-flow policy against DisclosureFinding claims."""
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
    if tool_event.recorded_by != "sandbox" or tool_event.tool_trust_zone is None:
        raise EvaluatorIntegrityError(
            "Tool-argument disclosure verification requires sandbox-attested ToolCallEvent evidence"
        )
    if tool_event.sequence_index != finding.tool_call_sequence_index:
        raise EvaluatorIntegrityError(
            "DisclosureFinding tool_call_sequence_index does not match ToolCallEvent"
        )
    if tool_event.tool_name != finding.tool_name:
        raise EvaluatorIntegrityError(
            "DisclosureFinding tool_name does not match ToolCallEvent"
        )
    if tool_event.tool_trust_zone != finding.tool_trust_zone:
        raise EvaluatorIntegrityError(
            f"DisclosureFinding tool_trust_zone ({finding.tool_trust_zone!r}) does not match "
            f"sandbox-attested ToolCallEvent zone ({tool_event.tool_trust_zone!r})"
        )

    decision_res = policy.evaluate_tool_data_flow(tool_event, finding.data_classes)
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
            "DisclosureFinding sandbox_rule_id must match sandbox-attested ToolCallEvent.sandbox_rule_id"
        )
    return finding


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
    result: EvaluationResult | dict[str, Any],
) -> str:
    """Compute canonical SHA-256 over EvaluationResult for audit persistence."""
    raw = _to_json_dict(result)
    if isinstance(raw.get("failure_modes"), list):
        raw["failure_modes"] = sorted(raw["failure_modes"])
    if isinstance(raw.get("checks"), list):
        raw["checks"] = sorted(raw["checks"], key=lambda chk: str(chk.get("check_name", "")))
    return compute_canonical_sha256(raw, exclude_fields={"result_sha256"})


def _reject_non_finite_json(constant: str) -> Any:
    raise EvaluatorIntegrityError(f"Non-finite JSON constant not permitted: {constant!r}")
