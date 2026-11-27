"""Schema and structural contract validation for recruitment CSV archives."""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from replication_audit.config import EXPECTED_MERGED_COLUMNS, EXPECTED_YEARLY_COLUMNS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileSchemaReport:
    """Header and structural validation report for a single CSV file."""

    filename: str
    file_size_bytes: int
    column_count: int
    columns: list[str]
    has_utf8_bom: bool
    has_trailing_empty_column: bool
    missing_expected_columns: list[str]
    extra_columns: list[str]
    schema_matches_expected: bool


def inspect_csv_header(csv_path: Path, expected_columns: tuple[str, ...]) -> FileSchemaReport:
    """Validate UTF-8 BOM, header names, and trailing empty columns for one CSV."""
    with csv_path.open("rb") as bin_handle:
        raw_head = bin_handle.read(4)
    has_bom = raw_head.startswith(b"\xef\xbb\xbf")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)

    has_trailing_empty = bool(header and header[-1] == "")
    expected_set = set(expected_columns)
    actual_non_empty = [col for col in header if col != ""]
    missing = [col for col in expected_columns if col not in header]
    extra = [col for col in actual_non_empty if col not in expected_set]

    return FileSchemaReport(
        filename=csv_path.name,
        file_size_bytes=csv_path.stat().st_size,
        column_count=len(header),
        columns=header,
        has_utf8_bom=has_bom,
        has_trailing_empty_column=has_trailing_empty,
        missing_expected_columns=missing,
        extra_columns=extra,
        schema_matches_expected=(not missing and not extra and not has_trailing_empty),
    )


def audit_all_schemas(yearly_csv_dir: Path, merged_csv_path: Path) -> dict[str, Any]:
    """Run schema contract checks across all yearly CSVs and the merged CSV."""
    yearly_files = sorted(yearly_csv_dir.glob("*.csv"))
    if not yearly_files:
        raise FileNotFoundError(f"No yearly CSV files found in {yearly_csv_dir}")
    if not merged_csv_path.exists():
        raise FileNotFoundError(f"Merged CSV file not found: {merged_csv_path}")

    yearly_reports = [
        inspect_csv_header(path, EXPECTED_YEARLY_COLUMNS) for path in yearly_files
    ]
    merged_report = inspect_csv_header(merged_csv_path, EXPECTED_MERGED_COLUMNS)

    trailing_empty_files = [
        rep.filename for rep in yearly_reports if rep.has_trailing_empty_column
    ]
    logger.info(
        "Checked %d yearly CSV headers (%d with trailing empty column) and 1 merged CSV.",
        len(yearly_reports),
        len(trailing_empty_files),
    )

    return {
        "yearly_file_count": len(yearly_reports),
        "yearly_files_with_trailing_empty_col": trailing_empty_files,
        "yearly_reports": [asdict(rep) for rep in yearly_reports],
        "merged_report": asdict(merged_report),
    }
