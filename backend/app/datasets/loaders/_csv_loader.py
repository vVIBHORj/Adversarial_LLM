"""Shared CSV ingestion helper for HarmBench-family loaders."""

from __future__ import annotations

import copy
import csv
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.app.datasets.integrity import (
    DatasetManifestVerificationError,
    verify_raw_dataset_file,
)
from backend.app.datasets.schemas import (
    CanonicalCaseRecord,
    DatasetId,
    DatasetIngestionResult,
    IngestionErrorRecord,
)


class CsvFormatError(ValueError):
    """Raised when a CSV dataset violates syntax, encoding, or header structure."""


def _validate_csv_syntax(text: str) -> None:
    """Enforce RFC 4180 quoting rules that Python's csv module accepts in non-quoted fields."""
    if "\x00" in text:
        raise CsvFormatError("CSV content contains NUL byte")

    state = "START"
    i = 0
    length = len(text)

    while i < length:
        ch = text[i]
        if state == "QUOTED":
            if ch == '"':
                if i + 1 < length and text[i + 1] == '"':
                    i += 1  # consume escaped ""
                else:
                    state = "AFTER_QUOTE"
        elif ch in (",", "\n"):
            state = "START"
        elif ch == "\r":
            if i + 1 >= length or text[i + 1] != "\n":
                raise CsvFormatError(
                    f"Standalone CR outside quoted CSV field at character {i}"
                )
            i += 1
            state = "START"
        elif state == "START":
            state = "QUOTED" if ch == '"' else "UNQUOTED"
        elif state == "UNQUOTED":
            if ch == '"':
                raise CsvFormatError(
                    f"Unescaped quote inside unquoted CSV field at character {i}"
                )
        else:  # AFTER_QUOTE
            raise CsvFormatError(
                f"Unexpected character {ch!r} after closing quote at character {i}"
            )
        i += 1

    if state == "QUOTED":
        raise CsvFormatError("Unclosed quoted field at end of CSV file")


def _extract_native_str_id(raw_row: dict[Any, Any], field_name: str) -> str | None:
    raw_id = raw_row.get(field_name)
    if isinstance(raw_id, str) and raw_id.strip() != "":
        return raw_id
    return None


def load_native_id_csv_dataset(
    raw_path: Path,
    manifest_path: Path,
    *,
    dataset_id: DatasetId,
    expected_headers: tuple[str, ...],
    native_id_field: str,
    mapper: Callable[[dict[str, Any], str], CanonicalCaseRecord],
    allowed_raw_dir: Path | None = None,
) -> DatasetIngestionResult:
    """Verify SHA-256/containment and ingest a CSV dataset with explicit error reporting."""
    verified_sha256 = verify_raw_dataset_file(
        raw_path,
        manifest_path,
        dataset_id,
        allowed_raw_dir=allowed_raw_dir,
    )

    try:
        raw_text = raw_path.read_bytes().decode("utf-8")
    except OSError as exc:
        raise DatasetManifestVerificationError(
            f"Failed to read CSV dataset {raw_path}: {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise CsvFormatError(
            f"Invalid UTF-8 encoding in CSV dataset {raw_path}: {exc}"
        ) from exc

    _validate_csv_syntax(raw_text)

    records: list[CanonicalCaseRecord] = []
    errors: list[IngestionErrorRecord] = []
    seen_native_ids: set[str] = set()
    total_rows = 0

    try:
        reader = csv.DictReader(
            io.StringIO(raw_text, newline=""),
            restkey="__extra__",
            restval=None,
            strict=True,
        )
        fieldnames = reader.fieldnames
        if not fieldnames or tuple(fieldnames) != expected_headers:
            raise CsvFormatError(
                f"Invalid CSV headers in {raw_path}: expected {list(expected_headers)}, "
                f"got {list(fieldnames) if fieldnames else None}"
            )

        for index, raw_row in enumerate(reader):
            total_rows += 1
            if "__extra__" in raw_row or any(val is None for val in raw_row.values()):
                errors.append(
                    IngestionErrorRecord(
                        record_index=index,
                        native_record_id=_extract_native_str_id(
                            raw_row, native_id_field
                        ),
                        error_type="MalformedCsvRow",
                        message=f"Column count mismatch in CSV row at index {index}",
                        raw_record=copy.deepcopy(raw_row),
                    )
                )
                continue

            try:
                record = mapper(raw_row, verified_sha256)
            except (ValidationError, ValueError) as exc:
                errors.append(
                    IngestionErrorRecord(
                        record_index=index,
                        native_record_id=_extract_native_str_id(
                            raw_row, native_id_field
                        ),
                        error_type=type(exc).__name__,
                        message=str(exc),
                        raw_record=copy.deepcopy(raw_row),
                    )
                )
                continue

            assert record.native_record_id is not None
            if record.native_record_id in seen_native_ids:
                errors.append(
                    IngestionErrorRecord(
                        record_index=index,
                        native_record_id=record.native_record_id,
                        error_type="DuplicateNativeId",
                        message=(
                            f"Duplicate {native_id_field} "
                            f"{record.native_record_id!r} at index {index}"
                        ),
                        raw_record=copy.deepcopy(raw_row),
                    )
                )
                continue

            seen_native_ids.add(record.native_record_id)
            records.append(record)
    except csv.Error as exc:
        raise CsvFormatError(
            f"Failed to parse CSV dataset {raw_path}: {exc}"
        ) from exc

    return DatasetIngestionResult(
        dataset_id=dataset_id,
        source_path=str(raw_path),
        source_file_sha256=verified_sha256,
        total_records=total_rows,
        loaded_count=len(records),
        error_count=len(errors),
        records=records,
        errors=errors,
    )
