"""Command-line entry point for the recruitment data replication audit pipeline.

Usage:
    python scripts/run_audit.py --threads 8
    python scripts/run_audit.py --cleanup-tmp
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

# Ensure package import works whether installed editable or executed directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from replication_audit.config import AuditPaths  # noqa: E402
from replication_audit.data_profiler import run_full_data_profile  # noqa: E402
from replication_audit.panel_builder import build_clean_firm_year_panel  # noqa: E402
from replication_audit.report_generator import generate_html_report  # noqa: E402
from replication_audit.schema import audit_all_schemas  # noqa: E402
from replication_audit.variable_feasibility import build_feasibility_matrix  # noqa: E402

logger = logging.getLogger("run_audit")


def configure_logging(verbose: bool) -> None:
    """Configure structured console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ensure_csv_extracted(paths: AuditPaths) -> Path:
    """Ensure yearly CSVs and merged CSV are extracted to temporary audit directories."""
    paths.yearly_csv_dir.mkdir(parents=True, exist_ok=True)
    paths.merged_csv_dir.mkdir(parents=True, exist_ok=True)

    yearly_csvs = list(paths.yearly_csv_dir.glob("*.csv"))
    if len(yearly_csvs) < 13:
        logger.info("Extracting yearly CSV files from %s ...", paths.yearly_archive)
        subprocess.run(
            [
                str(paths.seven_zip_bin),
                "e",
                "-y",
                f"-o{paths.yearly_csv_dir}",
                str(paths.yearly_archive),
                "*.csv",
            ],
            check=True,
        )

    merged_csvs = list(paths.merged_csv_dir.glob("*.csv"))
    if not merged_csvs:
        logger.info("Extracting merged CSV file from %s ...", paths.merged_archive)
        subprocess.run(
            [
                str(paths.seven_zip_bin),
                "e",
                "-y",
                f"-o{paths.merged_csv_dir}",
                str(paths.merged_archive),
            ],
            check=True,
        )
        merged_csvs = list(paths.merged_csv_dir.glob("*.csv"))

    if not merged_csvs:
        raise FileNotFoundError(f"Merged CSV missing in {paths.merged_csv_dir}")
    return merged_csvs[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Audit local recruitment RAR datasets against Zhang et al. (2025a, 2025b)."
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Directory containing the two RAR archives (default: <repo_root>/raw_data).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Number of DuckDB worker threads (default: 8).",
    )
    parser.add_argument(
        "--cleanup-tmp",
        action="store_true",
        help="Remove temporary extracted CSV directory after audit outputs are written.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute schema check, full profiling, panel export, feasibility matrix, and HTML report."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    paths = AuditPaths.default(args.workspace_root)
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    merged_csv_path = ensure_csv_extracted(paths)

    logger.info("Step 1/4: Auditing CSV schema contracts...")
    schema_audit = audit_all_schemas(paths.yearly_csv_dir, merged_csv_path)

    logger.info("Step 2/4: Running full-dataset DuckDB quality profiling...")
    data_profile = run_full_data_profile(
        paths.yearly_csv_dir,
        merged_csv_path,
        threads=args.threads,
    )

    logger.info("Step 3/4: Building clean 2014-2022 firm-year recruitment base panel...")
    panel_parquet = paths.output_dir / "firm_year_panel_2014_2022.parquet"
    panel_audit = build_clean_firm_year_panel(
        merged_csv_path,
        panel_parquet,
        start_year=2014,
        end_year=2022,
        threads=args.threads,
    )

    logger.info("Step 4/4: Evaluating variable feasibility and rendering HTML report...")
    feasibility = build_feasibility_matrix(data_profile)
    payload = {
        "schema_audit": schema_audit,
        "data_profile": data_profile,
        "panel_audit": panel_audit,
        "variable_feasibility": feasibility,
    }

    paths.metrics_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved full audit metrics JSON to %s", paths.metrics_json)

    generate_html_report(payload, paths.html_report)

    if args.cleanup_tmp and paths.temp_extract_root.exists():
        logger.info("Cleaning up temporary extracted CSVs at %s ...", paths.temp_extract_root)
        shutil.rmtree(paths.temp_extract_root)

    logger.info("Audit pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
