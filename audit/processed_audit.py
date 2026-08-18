"""Read-only integrity auditor for prepared datasets under data/processed/timeseries/.

Audits row counts, column schemas, calendar continuity, missing values,
and sidecar metadata to assess ML readiness separately from raw acquisition.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd

DEFAULT_PROCESSED_TIMESERIES_DIR = Path("data/processed/timeseries")
MIN_OBSERVATIONS_FOR_ML = 60


def audit_single_processed_csv(
    csv_path: Path,
    base_dir: Path = DEFAULT_PROCESSED_TIMESERIES_DIR,
) -> Dict[str, Any]:
    """Audits one prepared CSV dataset for calendar continuity, nulls, and metadata."""
    csv_path = Path(csv_path)
    base_dir = Path(base_dir)

    try:
        rel_path = csv_path.relative_to(base_dir).as_posix()
    except Exception:
        rel_path = csv_path.name

    result: Dict[str, Any] = {
        "filename": csv_path.name,
        "relative_path": rel_path,
        "full_path": str(csv_path.as_posix()),
        "readable": False,
        "row_count": 0,
        "columns": [],
        "has_date_column": False,
        "date_column_name": None,
        "first_date": None,
        "last_date": None,
        "span_days": 0,
        "duplicate_dates_count": 0,
        "duplicate_dates": [],
        "missing_dates_count": 0,
        "missing_dates": [],
        "null_counts_by_column": {},
        "total_null_cells": 0,
        "metadata_sidecar_exists": False,
        "metadata_sidecar_path": None,
        "metadata_sidecar_valid": False,
        "source_provider": None,
        "dataset_description": None,
        "is_ml_ready": False,
        "ml_readiness_reason": None,
        "issues": [],
    }

    # Check metadata sidecars: <name>.meta.json or <name>.json or expanded_dataset_report.json
    sidecar_candidates = [
        csv_path.parent / f"{csv_path.name}.meta.json",
        csv_path.with_suffix(".meta.json"),
        csv_path.with_suffix(".json"),
        csv_path.parent / "expanded_dataset_report.json",
    ]
    for sc in sidecar_candidates:
        if sc.exists():
            result["metadata_sidecar_exists"] = True
            result["metadata_sidecar_path"] = str(sc.as_posix())
            try:
                with open(sc, "r", encoding="utf-8") as sf:
                    meta = json.load(sf)
                result["metadata_sidecar_valid"] = True
                result["source_provider"] = meta.get("source") or meta.get("provider") or meta.get("project_metadata", {}).get("provider")
                result["dataset_description"] = meta.get("dataset") or meta.get("variable_note") or meta.get("description")
            except Exception as se:
                result["issues"].append(f"Sidecar JSON read error ({sc.name}): {se}")
            break

    # Read CSV
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        result["issues"].append(f"Failed to read CSV: {type(exc).__name__}: {exc}")
        result["ml_readiness_reason"] = f"Unreadable CSV: {exc}"
        return result

    result["readable"] = True
    result["row_count"] = len(df)
    result["columns"] = list(df.columns)

    # Missing values
    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    result["null_counts_by_column"] = null_counts
    result["total_null_cells"] = sum(null_counts.values())
    if result["total_null_cells"] > 0:
        result["issues"].append(f"Dataset contains {result['total_null_cells']} null/NaN value(s)")

    # Identify date column
    date_cols = [c for c in df.columns if c.lower() in ("date", "time", "datetime", "timestamp")]
    date_col = date_cols[0] if date_cols else None

    if date_col:
        result["has_date_column"] = True
        result["date_column_name"] = date_col

        try:
            dates = pd.to_datetime(df[date_col], errors="coerce")
            valid_dates = dates.dropna()
            
            if len(valid_dates) > 0:
                d_min = valid_dates.min()
                d_max = valid_dates.max()
                result["first_date"] = str(d_min.date())
                result["last_date"] = str(d_max.date())
                result["span_days"] = (d_max - d_min).days + 1

                # Duplicate dates
                dupes = df[date_col][dates.duplicated()]
                result["duplicate_dates_count"] = len(dupes)
                if len(dupes) > 0:
                    result["duplicate_dates"] = [str(d) for d in dupes.iloc[:5]]
                    result["issues"].append(f"Duplicate date rows: {len(dupes)}")

                # Missing dates in daily sequence
                expected_calendar = pd.date_range(d_min, d_max, freq="D")
                date_set = set(valid_dates.dt.strftime("%Y-%m-%d"))
                missing_d = [d.strftime("%Y-%m-%d") for d in expected_calendar if d.strftime("%Y-%m-%d") not in date_set]
                result["missing_dates_count"] = len(missing_d)
                if missing_d:
                    result["missing_dates"] = missing_d[:5]
                    result["issues"].append(f"Gaps in daily calendar sequence: {len(missing_d)} missing dates")
        except Exception as de:
            result["issues"].append(f"Error parsing dates in column {date_col}: {de}")
    else:
        result["issues"].append("No standard date column found (expected 'date')")

    # Evaluate ML readiness
    ml_reasons = []
    if result["row_count"] < MIN_OBSERVATIONS_FOR_ML:
        ml_reasons.append(f"Insufficient observations: {result['row_count']} < {MIN_OBSERVATIONS_FOR_ML} minimum")
    if not result["has_date_column"]:
        ml_reasons.append("Missing date column")
    if result["duplicate_dates_count"] > 0:
        ml_reasons.append(f"{result['duplicate_dates_count']} duplicate dates")
    if result["missing_dates_count"] > 0:
        ml_reasons.append(f"{result['missing_dates_count']} missing calendar dates (gaps)")
    if result["total_null_cells"] > 0:
        ml_reasons.append(f"{result['total_null_cells']} null values")

    if not ml_reasons:
        result["is_ml_ready"] = True
        result["ml_readiness_reason"] = f"ML-Ready: {result['row_count']} daily rows ({result['first_date']} -> {result['last_date']}), 0 gaps, 0 duplicates, 0 nulls."
    else:
        result["is_ml_ready"] = False
        result["ml_readiness_reason"] = "; ".join(ml_reasons)

    return result


def audit_processed_timeseries(
    timeseries_dir: Path = DEFAULT_PROCESSED_TIMESERIES_DIR,
) -> Dict[str, Any]:
    """Discovers and audits all prepared CSV files under data/processed/timeseries/."""
    timeseries_dir = Path(timeseries_dir)

    if not timeseries_dir.exists():
        return {
            "dataset_name": "Processed Timeseries Directory",
            "directory": str(timeseries_dir.as_posix()),
            "total_datasets_found": 0,
            "ml_ready_count": 0,
            "datasets": {},
            "issues": [f"Directory does not exist: {timeseries_dir}"],
        }

    # Discover all CSV files recursively
    csv_files = sorted(timeseries_dir.rglob("*.csv"))
    datasets = {}
    ml_ready_count = 0

    for p in csv_files:
        rel_key = p.relative_to(timeseries_dir).as_posix()
        rec = audit_single_processed_csv(p, base_dir=timeseries_dir)
        datasets[rel_key] = rec
        if rec["is_ml_ready"]:
            ml_ready_count += 1

    return {
        "dataset_name": "Processed Timeseries Datasets (data/processed/timeseries/)",
        "directory": str(timeseries_dir.as_posix()),
        "total_datasets_found": len(csv_files),
        "ml_ready_count": ml_ready_count,
        "not_ml_ready_count": len(csv_files) - ml_ready_count,
        "datasets": datasets,
    }
