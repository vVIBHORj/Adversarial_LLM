"""Raw dataset pre-flight SHA-256 verification against the provenance manifest."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class DatasetManifestVerificationError(ValueError):
    """Raised when a raw dataset file fails manifest lookup or SHA-256 checks."""


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the hex SHA-256 digest of a file without modifying it."""
    if not file_path.is_file():
        raise DatasetManifestVerificationError(
            f"Expected regular file for SHA-256 calculation: {file_path}"
        )
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset_manifest_entry(manifest_path: Path, dataset_id: str) -> dict[str, Any]:
    """Read dataset_inventory.json and return the unique manifest entry for dataset_id."""
    if not manifest_path.is_file():
        raise DatasetManifestVerificationError(
            f"Dataset manifest file not found: {manifest_path}"
        )

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetManifestVerificationError(
            f"Failed to parse dataset manifest {manifest_path}: {exc}"
        ) from exc

    if not isinstance(manifest_data, dict):
        raise DatasetManifestVerificationError(
            f"Manifest {manifest_path} root must be a JSON object, got {type(manifest_data).__name__}"
        )

    entries = manifest_data.get("datasets")
    if not isinstance(entries, list):
        raise DatasetManifestVerificationError(
            f"Manifest {manifest_path} is missing a 'datasets' list"
        )

    matches = [
        entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("dataset_id") == dataset_id
    ]
    if not matches:
        raise DatasetManifestVerificationError(
            f"Dataset '{dataset_id}' not registered in manifest {manifest_path}"
        )
    if len(matches) > 1:
        raise DatasetManifestVerificationError(
            f"Duplicate manifest entries for dataset '{dataset_id}' in {manifest_path}"
        )
    return matches[0]


def verify_raw_dataset_file(
    raw_path: Path,
    manifest_path: Path,
    dataset_id: str,
    *,
    allowed_raw_dir: Path | None = None,
) -> str:
    """Verify raw_path stays inside allowed_raw_dir, is a file, and matches SHA-256."""
    if allowed_raw_dir is None:
        raise DatasetManifestVerificationError(
            "allowed_raw_dir must be configured; unrestricted dataset reads are prohibited"
        )
    if not allowed_raw_dir.is_dir():
        raise DatasetManifestVerificationError(
            f"Configured allowed_raw_dir does not exist or is not a directory: {allowed_raw_dir}"
        )

    resolved_allowed = allowed_raw_dir.resolve(strict=True)
    # Resolve symlinks and '..' segments before containment and file-type checks.
    resolved_raw = raw_path.resolve(strict=False)
    if not resolved_raw.is_relative_to(resolved_allowed):
        raise DatasetManifestVerificationError(
            f"Raw dataset path {raw_path} resolves outside allowed directory {allowed_raw_dir}"
        )

    if not resolved_raw.is_file():
        raise DatasetManifestVerificationError(
            f"Raw dataset path not found or not a regular file: {raw_path}"
        )

    entry = load_dataset_manifest_entry(manifest_path, dataset_id)
    expected_sha256 = entry.get("sha256")
    if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.fullmatch(expected_sha256):
        raise DatasetManifestVerificationError(
            f"Invalid expected sha256 in manifest for '{dataset_id}': {expected_sha256!r}"
        )

    actual_sha256 = compute_file_sha256(resolved_raw)
    if actual_sha256.lower() != expected_sha256.lower():
        raise DatasetManifestVerificationError(
            f"SHA-256 mismatch for '{dataset_id}' at {raw_path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    return actual_sha256.lower()
