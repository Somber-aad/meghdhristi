"""CLI entry point for the MeghDrishti Historical Dataset Integrity Auditor.

Usage:
    python -m audit.cli [audit-data] [--summary] [--detailed] [--json] [--csv-matrix] [--strict]
"""
import argparse
import json
import sys
from pathlib import Path

from audit.imd_audit import audit_imd_rainfall
from audit.era5_audit import audit_era5_land
from audit.processed_audit import audit_processed_timeseries
from audit.matrix import generate_coverage_matrix, coverage_matrix_to_csv, format_summary_report


def run_full_audit(
    raw_dir: Path = None,
    processed_dir: Path = None,
    boundary_path: Path = None,
) -> dict:
    """Executes a complete read-only audit across IMD, ERA5-Land, and processed timeseries."""
    raw_dir = Path(raw_dir) if raw_dir else Path("data/raw/era5_land_humidity")
    processed_dir = Path(processed_dir) if processed_dir else Path("data/processed/timeseries")
    boundary_path = Path(boundary_path) if boundary_path else Path("data/processed/study_area/greater_mumbai_boundary.geojson")

    imd_report = audit_imd_rainfall(raw_dir=raw_dir, aoi_boundary_path=boundary_path)
    era5_report = audit_era5_land(raw_dir=raw_dir)
    processed_report = audit_processed_timeseries(timeseries_dir=processed_dir)

    matrix = generate_coverage_matrix(imd_report, era5_report, processed_report)

    return {
        "imd_rainfall": imd_report,
        "era5_land": era5_report,
        "processed_timeseries": processed_report,
        "coverage_matrix": matrix,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MeghDrishti Read-Only Dataset Integrity Auditor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="audit-data",
        help="Command to run (default: audit-data)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        default=False,
        help="Display human-readable summary report (default)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        default=False,
        help="Display detailed breakdown for every month and year",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output complete machine-readable audit report as JSON",
    )
    parser.add_argument(
        "--csv-matrix",
        action="store_true",
        default=False,
        help="Output machine-readable coverage matrix as CSV",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Fail (exit 1) if ERA5 corpus is not yet 100%% complete or if any data has issues",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Override raw data directory (default: data/raw/era5_land_humidity)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help="Override processed timeseries directory (default: data/processed/timeseries)",
    )
    parser.add_argument(
        "--out-file",
        type=str,
        default=None,
        help="Optionally write report output to a designated file",
    )

    args = parser.parse_args()

    if args.command not in ("audit-data", "status", "audit"):
        print(f"Unknown command: {args.command}")
        print("Usage: python -m audit.cli [audit-data] [--summary | --detailed | --json | --csv-matrix]")
        sys.exit(1)

    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    processed_dir = Path(args.processed_dir) if args.processed_dir else None

    # Run the audit
    audit_results = run_full_audit(raw_dir=raw_dir, processed_dir=processed_dir)

    imd_report = audit_results["imd_rainfall"]
    era5_report = audit_results["era5_land"]
    processed_report = audit_results["processed_timeseries"]
    matrix = audit_results["coverage_matrix"]

    output_text = ""

    if args.json:
        output_text = json.dumps(audit_results, indent=2, default=str)
    elif args.csv_matrix:
        output_text = coverage_matrix_to_csv(matrix)
    else:
        # Default is summary or detailed
        detailed = args.detailed
        output_text = format_summary_report(imd_report, era5_report, processed_report, detailed=detailed)

    if args.out_file:
        out_path = Path(args.out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        print(f"Audit report written to {out_path}")
    else:
        print(output_text)

    # Determine exit code:
    # 0 = audit completed and required datasets are complete/valid (IMD is valid, ERA5 audited without corruption)
    # If there are actual file corruption / invalid files found: exit 1
    has_corruption = (imd_report["invalid_years"] > 0) or (era5_report["invalid_months_count"] > 0)
    if has_corruption:
        sys.exit(1)

    if args.strict:
        if not era5_report["is_corpus_fully_complete"] or not imd_report["all_data_valid"]:
            sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
