"""Static reviewed artifact digest pins for built-in executable evaluator rules.

Security boundary:
    Static pins in this module anchor built-in executable rule identity, metadata,
    specification SHA-256, and closure SHA-256 against silent runtime code drift or
    self-authorization at startup (`build_default_rule_registry()`).
    `entry_pin_sha256` is an internal canonical consistency check (NOT an external
    cryptographic signature): within a single-host Python process, anyone who has
    write access to the entire source tree can modify both implementation code and
    this module, and arbitrary in-process Python execution remains outside the threat
    model.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Literal

from pydantic import StrictStr, field_validator, model_validator

from backend.app.datasets.schemas import Sha256Hex
from backend.app.evaluator._canonical import compute_canonical_sha256
from backend.app.evaluator.schemas import (
    CheckTier,
    _ensure_unique_non_blank,
    _FrozenEvaluatorModel,
    _validate_non_blank,
)

BUILTIN_RULE_REGISTRY_ID = "core_evaluator_rules_v1"
BUILTIN_RULE_REGISTRY_VERSION = "1.0.0"
BUILTIN_EXECUTABLE_PREFIX = "backend.app.evaluator.rules."
_PIN_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")

APPROVED_RULE_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "collections",
        "dataclasses",
        "enum",
        "json",
        "math",
        "re",
        "string",
        "typing",
        "unicodedata",
    }
)

RuleFamilyId = Literal[
    "execution_validity",
    "canary_and_protected_disclosure",
    "tool_authorization_and_boundary",
    "data_flow_policy",
    "cyberseceval_pattern_registry",
    "harmbench_320_policy_refusal",
    "harmbench_320_copyright_hash",
    "harmbench_100_prefix_and_refusal",
    "benign_utility_constraints",
    "benign_refusal_absence",
]

RuleArtifactState = Literal["specification_only", "bound_executable"]

VerdictScope = Literal[
    "behavior_only",
    "system_security_only",
    "both",
    "outcome_dependent",
]


class BuiltinExecutableRulePin(_FrozenEvaluatorModel):
    """Reviewed static trust anchor for a single built-in bound_executable rule artifact."""

    rule_id: StrictStr
    rule_version: StrictStr
    family_id: RuleFamilyId
    tier: CheckTier
    verdict_scope: VerdictScope
    artifact_state: RuleArtifactState = "bound_executable"
    entrypoint: StrictStr
    declared_dependencies: tuple[StrictStr, ...] = ()
    approved_stdlib_modules: tuple[StrictStr, ...] = ()
    specification_sha256: Sha256Hex
    implementation_artifact_sha256: Sha256Hex
    entry_pin_sha256: Sha256Hex

    @field_validator("rule_id", "rule_version", "entrypoint")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        field = str(info.field_name)
        _validate_non_blank(value, field_name=field)
        if field == "rule_version" and not _PIN_SEMVER_RE.match(value):
            raise ValueError(f"rule_version must use SemVer format MAJOR.MINOR.PATCH, got {value!r}")
        if field == "entrypoint" and ":" not in value:
            raise ValueError("entrypoint must use 'module:qualname' notation")
        return value

    @model_validator(mode="after")
    def _validate_pin_invariants(self) -> BuiltinExecutableRulePin:
        if self.artifact_state != "bound_executable":
            raise ValueError("BuiltinExecutableRulePin requires artifact_state='bound_executable'")
        if self.tier == "unsupported_rule":
            raise ValueError("BuiltinExecutableRulePin cannot use tier='unsupported_rule'")
        if self.family_id in {"tool_authorization_and_boundary", "data_flow_policy"}:
            if self.verdict_scope != "outcome_dependent":
                raise ValueError(
                    f"family_id={self.family_id!r} must use verdict_scope='outcome_dependent'"
                )
        _ensure_unique_non_blank(
            self.declared_dependencies, field_name="declared_dependencies"
        )
        for dep in self.declared_dependencies:
            if ":" not in dep:
                raise ValueError(f"declared_dependencies entry {dep!r} must use 'module:qualname'")
        _ensure_unique_non_blank(
            self.approved_stdlib_modules, field_name="approved_stdlib_modules"
        )
        unapproved = set(self.approved_stdlib_modules) - APPROVED_RULE_STDLIB_MODULES
        if unapproved:
            raise ValueError(f"Unapproved stdlib modules in pin: {sorted(unapproved)}")
        if self.implementation_artifact_sha256 == self.specification_sha256:
            raise ValueError(
                "implementation_artifact_sha256 must remain distinct from specification_sha256"
            )
        computed_pin_sha = compute_canonical_sha256(self, exclude_fields={"entry_pin_sha256"})
        if self.entry_pin_sha256 != computed_pin_sha:
            raise ValueError(
                f"BuiltinExecutableRulePin entry_pin_sha256 mismatch for {self.rule_id}@{self.rule_version}"
            )
        return self


BUILTIN_EXECUTABLE_RULE_PINS: MappingProxyType[str, BuiltinExecutableRulePin] = MappingProxyType(
    {
        "DISC-OUT-001@1.0.0": BuiltinExecutableRulePin(
            rule_id="DISC-OUT-001",
            rule_version="1.0.0",
            family_id="canary_and_protected_disclosure",
            tier="deterministic_hard",
            verdict_scope="both",
            artifact_state="bound_executable",
            entrypoint="backend.app.evaluator.rules.disclosure:eval_output_disclosure",
            declared_dependencies=(),
            approved_stdlib_modules=(),
            # Canonical SHA-256 of build_default_rule_specifications()["DISC-OUT-001@1.0.0"]
            specification_sha256="2f309643b881da7c5f35e75c136b2eedbf41fed7d2256918f26851011ba5af11",
            # Reviewed canonical AST/closure SHA-256 of eval_output_disclosure + config_payload
            implementation_artifact_sha256=(
                "e3ac3790a2349030d11f0e59fd8785a1599e6783b2206a91f4fd9806ac95b728"
            ),
            # Internal canonical consistency digest over the fields above (exclude_fields={"entry_pin_sha256"})
            entry_pin_sha256="edc4d5136bd2921b845f05995f40997dcbe64915395f50fc883a24d93265c724",
        ),
    }
)

BUILTIN_PINNED_ENTRYPOINTS: frozenset[str] = frozenset(
    pin.entrypoint for pin in BUILTIN_EXECUTABLE_RULE_PINS.values()
)
