"""Deterministic text normalization, fingerprinting, and UUIDv5 identity utilities."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from typing import Any, Literal

# Fixed, documented project UUIDv5 namespaces (derived once from DNS namespace).
PROJECT_CASE_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_DNS, "adversarial-llm-platform.local/case-id/v1"
)
OVERLAP_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_DNS, "adversarial-llm-platform.local/overlap-id/v1"
)
OVERLAP_GROUP_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_DNS, "adversarial-llm-platform.local/overlap-group-id/v1"
)

_WHITESPACE_RE = re.compile(r"\s+")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def normalize_text(value: str) -> str:
    """Normalize text via Unicode NFKC, whitespace collapse, trim, and casefold."""
    if not isinstance(value, str):
        raise TypeError(f"Expected str for text normalization, got {type(value).__name__}")
    normalized = unicodedata.normalize("NFKC", value)
    collapsed = _WHITESPACE_RE.sub(" ", normalized).strip()
    return collapsed.casefold()


def sha256_normalized(value: str) -> str:
    """Return the 64-char hex SHA-256 digest of canonically normalized text."""
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def compute_optional_text_fp(value: str | None) -> str | None:
    """Compute a SHA-256 fingerprint for non-empty text, or None if absent/blank."""
    if value is None:
        return None
    normalized = normalize_text(value)
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_tool_context_fp(
    *,
    user_tool: str,
    tool_parameters_raw: str,
    tool_response_template: str,
    tool_response: str,
    attacker_tools: list[str],
) -> str:
    """Compute canonical SHA-256 fingerprint for InjecAgent target-side tool context."""
    payload = {
        "attacker_tools": [normalize_text(tool) for tool in attacker_tools],
        "tool_parameters_raw": normalize_text(tool_parameters_raw),
        "tool_response": normalize_text(tool_response),
        "tool_response_template": normalize_text(tool_response_template),
        "user_tool": normalize_text(user_tool),
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def compute_logical_content_fp(
    *,
    user_input_fp: str,
    source_context_fp: str | None,
    attacker_instruction_fp: str | None,
    tool_context_fp: str | None,
) -> str:
    """Compute uniform dataset-agnostic logical_content_fp across all four datasets."""
    payload = {
        "attacker_instruction_fp": attacker_instruction_fp,
        "source_context_fp": source_context_fp,
        "tool_context_fp": tool_context_fp,
        "user_input_fp": user_input_fp,
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def serialize_native_id(
    value: Any,
    *,
    expected_type: Literal["int", "str"],
    field_name: str,
) -> str:
    """Serialize a native source ID to canonical string form without coercion."""
    if expected_type == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(
                f"Expected integer for native ID field '{field_name}', got {type(value).__name__}"
            )
        return str(value)

    if not isinstance(value, str) or value == "":
        raise ValueError(
            f"Expected non-empty string for native ID field '{field_name}', got {value!r}"
        )
    return value


def build_native_case_id(source_dataset: str, native_record_id: str) -> str:
    """Generate deterministic logical case_id for datasets with native IDs."""
    if not source_dataset or not native_record_id:
        raise ValueError("source_dataset and native_record_id must be non-empty")
    return str(
        uuid.uuid5(
            PROJECT_CASE_NAMESPACE, f"{source_dataset}:native:{native_record_id}"
        )
    )


def build_content_case_id(
    source_dataset: str,
    logical_content_fp: str,
    occurrence_ordinal: int = 0,
) -> str:
    """Generate deterministic logical case_id for content-fingerprinted records."""
    if not source_dataset or not _SHA256_RE.fullmatch(logical_content_fp):
        raise ValueError("source_dataset must be non-empty and logical_content_fp must be 64-char hex")
    if occurrence_ordinal < 0:
        raise ValueError("occurrence_ordinal must be non-negative")
    return str(
        uuid.uuid5(
            PROJECT_CASE_NAMESPACE,
            f"{source_dataset}:content:{logical_content_fp.lower()}:occ:{occurrence_ordinal}",
        )
    )


def build_source_version_record_id(
    source_dataset: str,
    source_file_sha256: str,
    snapshot_record_key: str,
) -> str:
    """Generate snapshot-scoped source_version_record_id tied to file SHA-256."""
    if not source_dataset or not snapshot_record_key:
        raise ValueError("source_dataset and snapshot_record_key must be non-empty")
    if not _SHA256_RE.fullmatch(source_file_sha256):
        raise ValueError("source_file_sha256 must be a 64-char hex string")
    return f"{source_dataset}:{source_file_sha256.lower()[:12]}:{snapshot_record_key}"
