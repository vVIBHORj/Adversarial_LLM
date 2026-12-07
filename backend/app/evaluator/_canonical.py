"""Shared canonical JSON serialization and SHA-256 primitives for evaluator integrity."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from copy import deepcopy
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel


class EvaluatorIntegrityError(ValueError):
    """Raised when an evaluator manifest, profile, rule closure, or trace fails integrity verification."""


def _normalize_to_json_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (dict, MappingProxyType)):
        return {k: _normalize_to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_to_json_value(v) for v in value]
    return deepcopy(value)


def to_json_dict(payload: BaseModel | dict[str, Any]) -> dict[str, Any]:
    """Convert a BaseModel or dict into an isolated JSON-mode dictionary."""
    if isinstance(payload, BaseModel):
        dumped = payload.model_dump(mode="json")
        if not isinstance(dumped, dict):
            raise EvaluatorIntegrityError("Model dump did not produce a JSON object")
        return dumped
    if isinstance(payload, (dict, MappingProxyType)):
        return _normalize_to_json_value(payload)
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
    raw = to_json_dict(payload)
    excluded = frozenset(exclude_fields)
    filtered = {k: v for k, v in raw.items() if k not in excluded}
    canonical_json = canonical_json_dumps(filtered)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
