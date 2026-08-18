"""Matrix generator and report formatter for the historical dataset audit."""
import csv
import io
import json
from typing import Dict, List, Any


def generate_coverage_matrix(
    imd_audit: Dict[str, Any],
    era5_audit: Dict[str, Any],
    processed_audit: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Builds a unified machine-readable coverage matrix across all three audit areas."""
    matrix_rows = []

    # 1. IMD RF25
    for year, rec in sorted(imd_audit.get("yearly_records", {}).items()):
        status = rec["status"]
        vars_present = ["rainfall"] if rec["variable_present"] else []
        missing_vars = [] if rec["variable_present"] else ["rainfall"]
        notes = []
        if rec["is_leap_year"]:
            notes.append("leap_year_366d")
        if rec["provenance_status"] == "METADATA_INCOMPLETE":
            notes.append("missing_sidecar")
        if rec["issues"]:
            notes.extend(rec["issues"])

        matrix_rows.append({
            "dataset": "imd_rf25",
            "period": str(year),
            "granularity": "yearly",
            "status": status,
            "variables_present": ",".join(vars_present),
            "missing_variables": ",".join(missing_vars),
            "sidecar_present": "Y" if rec["sidecar_exists"] else "N",
            "days_or_hours_count": rec["actual_days"],
            "expected_count": rec["expected_days"],
            "notes": "; ".join(notes) if notes else "ok",
        })

    # 2. ERA5-Land
    for period, rec in sorted(era5_audit.get("monthly_records", {}).items()):
        status = rec["status"]
        vars_present = rec["variables_canon_present"]
        missing_vars = rec["missing_canon_variables"]
        notes = []
        if rec["candidate_files"]:
            notes.append(f"{len(rec['candidate_files'])}_file(s)")
        if rec["issues"]:
            notes.extend(rec["issues"])

        matrix_rows.append({
            "dataset": "era5_land_8var",
            "period": period,
            "granularity": "monthly",
            "status": status,
            "variables_present": ",".join(vars_present),
            "missing_variables": ",".join(missing_vars),
            "sidecar_present": "Y" if rec["sidecar_exists"] else "N",
            "days_or_hours_count": rec["actual_hourly_count"],
            "expected_count": rec["expected_hourly_count"],
            "notes": "; ".join(notes) if notes else "ok",
        })

    # 3. Processed Timeseries
    for rel_path, rec in sorted(processed_audit.get("datasets", {}).items()):
        notes = []
        if not rec["is_ml_ready"]:
            notes.append(rec["ml_readiness_reason"] or "not_ml_ready")
        if rec["issues"]:
            notes.extend(rec["issues"])

        matrix_rows.append({
            "dataset": f"processed_timeseries:{rel_path}",
            "period": f"{rec['first_date']}->{rec['last_date']}" if rec["first_date"] else "empty",
            "granularity": "daily",
            "status": "ML_READY" if rec["is_ml_ready"] else "NOT_ML_READY",
            "variables_present": ",".join(rec["columns"]),
            "missing_variables": "",
            "sidecar_present": "Y" if rec["metadata_sidecar_exists"] else "N",
            "days_or_hours_count": rec["row_count"],
            "expected_count": rec["span_days"],
            "notes": "; ".join(notes) if notes else "ml_ready",
        })

    return matrix_rows


def coverage_matrix_to_csv(matrix: List[Dict[str, Any]]) -> str:
    """Converts the coverage matrix list to a CSV string."""
    if not matrix:
        return ""
    fieldnames = [
        "dataset",
        "period",
        "granularity",
        "status",
        "variables_present",
        "missing_variables",
        "sidecar_present",
        "days_or_hours_count",
        "expected_count",
        "notes",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in matrix:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return buf.getvalue()


def format_summary_report(
    imd_audit: Dict[str, Any],
    era5_audit: Dict[str, Any],
    processed_audit: Dict[str, Any],
    detailed: bool = False,
) -> str:
    """Formats human-readable summary or detailed audit report."""
    lines = []
    lines.append("=" * 70)
    lines.append("MEGHDRISHTI HISTORICAL DATASET INTEGRITY AUDIT")
    lines.append("=" * 70)
    lines.append("")

    # --- 1. IMD RF25 ---
    lines.append("1. IMD RF25 DAILY GRIDDED RAINFALL (2001-2024)")
    lines.append("-" * 50)
    imd_total = imd_audit["total_years_expected"]
    imd_data_valid = imd_audit["data_valid_years"]
    imd_meta_gap = imd_audit["metadata_incomplete_years"]
    imd_missing = imd_audit["missing_years"]
    imd_invalid = imd_audit["invalid_years"]
    imd_grid_ok = imd_audit["grid_consistent_across_years"]

    if imd_data_valid == imd_total:
        lines.append(f"  Status:             COMPLETE & VALID ({imd_data_valid}/{imd_total} years valid)")
    else:
        lines.append(f"  Status:             PARTIAL ({imd_data_valid}/{imd_total} years valid)")

    lines.append(f"  Files On Disk:      {imd_audit['files_present']}/{imd_total} yearly NetCDF files")
    lines.append(f"  Data Content Valid: {imd_data_valid}/{imd_total} years (0 NaNs at AOI, 0 gaps)")
    lines.append(f"  Provenance Sidecar: {imd_audit['complete_and_valid_years']}/{imd_total} complete ({imd_meta_gap} provenance/metadata gap(s))")
    lines.append(f"  Spatial Grid:       {'Consistent 0.25° grid across all years' if imd_grid_ok else 'Grid INCONSISTENCY detected'}")
    if imd_audit.get("grid_issue"):
        lines.append(f"  Grid Warning:       {imd_audit['grid_issue']}")

    if detailed or imd_meta_gap > 0 or imd_invalid > 0 or imd_missing > 0:
        lines.append("  Yearly Breakdown:")
        for y, rec in sorted(imd_audit.get("yearly_records", {}).items()):
            tag = rec["status"]
            sc_tag = "sidecar OK" if rec["sidecar_valid"] else "no sidecar"
            leap_str = " (leap)" if rec["is_leap_year"] else ""
            lines.append(f"    - {y}{leap_str}: {tag} [{rec['actual_days']}/{rec['expected_days']} days, {sc_tag}]")
            if rec["issues"]:
                for iss in rec["issues"]:
                    lines.append(f"        * {iss}")

    lines.append("")

    # --- 2. ERA5-Land ---
    lines.append("2. ERA5-LAND 8-VARIABLE REANALYSIS (2001-2024)")
    lines.append("-" * 50)
    era5_total = era5_audit["total_months_expected"]
    era5_comp = era5_audit["complete_months_count"]
    era5_incomp = era5_audit["incomplete_months_count"]
    era5_miss = era5_audit["missing_months_count"]
    era5_inv = era5_audit["invalid_months_count"]

    if era5_comp == era5_total:
        lines.append(f"  Status:             COMPLETE ({era5_comp}/{era5_total} months 8/8 vars)")
    else:
        lines.append(f"  Status:             ACQUISITION IN PROGRESS / PARTIAL")

    lines.append(f"  Total Months:       {era5_total} expected (2001-01 -> 2024-12)")
    lines.append(f"  Complete Months:    {era5_comp}/{era5_total} (100% 8/8 variables)")
    lines.append(f"  Incomplete Months:  {era5_incomp}/{era5_total} (partial variable subset)")
    lines.append(f"  Missing Months:     {era5_miss}/{era5_total} (no file on disk)")
    if era5_inv > 0:
        lines.append(f"  Invalid/Corrupt:    {era5_inv}/{era5_total}")

    lines.append("  Variable Completeness Across 2001-2024:")
    for var, stat in era5_audit.get("variable_presence_summary", {}).items():
        lines.append(f"    - {var:<30}: {stat['present_months']:>3}/{stat['total_months']} ({stat['pct']:>5.1f}%)")

    if era5_audit.get("consistency_anomalies"):
        lines.append("  Grid/Dimension Anomalies:")
        for anom in era5_audit["consistency_anomalies"][:5]:
            lines.append(f"    * {anom}")

    if detailed:
        lines.append("  Monthly Status Detail:")
        for period, rec in sorted(era5_audit.get("monthly_records", {}).items()):
            p_vars = len(rec["variables_canon_present"])
            lines.append(f"    - {period}: {rec['status']:<10} [{p_vars}/8 vars, {rec['actual_hourly_count']}/{rec['expected_hourly_count']} hrs]")
            if rec["missing_canon_variables"] and rec["status"] != "MISSING":
                lines.append(f"        missing: {', '.join(rec['missing_canon_variables'])}")
            if rec["issues"] and rec["status"] != "MISSING":
                for iss in rec["issues"]:
                    lines.append(f"        issue: {iss}")

    lines.append("")

    # --- 3. Processed Timeseries ---
    lines.append("3. PROCESSED TIMESERIES DATASETS (data/processed/timeseries/)")
    lines.append("-" * 50)
    lines.append(f"  Datasets Found:     {processed_audit['total_datasets_found']}")
    lines.append(f"  ML-Ready Datasets:  {processed_audit['ml_ready_count']}/{processed_audit['total_datasets_found']}")
    lines.append("  Dataset Inventory:")

    for rel_path, rec in sorted(processed_audit.get("datasets", {}).items()):
        ready_tag = "ML-READY" if rec["is_ml_ready"] else "NOT-READY"
        span_str = f"{rec['first_date']} -> {rec['last_date']}" if rec["first_date"] else "empty"
        cols_str = ", ".join(rec["columns"])
        sc_tag = "metadata OK" if rec["metadata_sidecar_valid"] else "no metadata"
        lines.append(f"    * {rel_path:<40} [{ready_tag}]")
        lines.append(f"        Rows: {rec['row_count']} | Span: {span_str} ({rec['span_days']} days) | Nulls: {rec['total_null_cells']} | {sc_tag}")
        lines.append(f"        Columns: {cols_str}")
        if not rec["is_ml_ready"]:
            lines.append(f"        Reason: {rec['ml_readiness_reason']}")

    lines.append("")
    lines.append("=" * 70)
    lines.append("AUDIT SUMMARY VERDICT")
    lines.append("=" * 70)
    lines.append(f"  IMD Rainfall Corpus:      {'VALID & COMPLETE (24/24 yrs)' if imd_data_valid == imd_total else 'INCOMPLETE'}")
    lines.append(f"  ERA5-Land 8-Var Corpus:   {era5_comp}/{era5_total} complete ({era5_incomp} partial, {era5_miss} missing)")
    lines.append(f"  Processed ML Datasets:    {processed_audit['ml_ready_count']} ready for training")
    lines.append("=" * 70)

    return "\n".join(lines)
