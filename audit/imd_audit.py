"""Read-only integrity auditor for the 2001-2024 IMD RF25 rainfall corpus.

Validates the full 24-year daily gridded rainfall dataset (Pai et al. 2014)
without altering raw files or sidecars.
"""
import calendar
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import xarray as xr

DEFAULT_RAW_DIR = Path("data/raw/era5_land_humidity")
DEFAULT_BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")

YEARS_2001_2024 = list(range(2001, 2025))
DATA_VAR = "RAINFALL"
EXPECTED_UNITS = "mm"
NATIVE_RESOLUTION = 0.25
LAT_NAME = "LATITUDE"
LON_NAME = "LONGITUDE"
TIME_NAME = "TIME"


def imd_rainfall_filename(year: int) -> str:
    """Conventional filename for yearly IMD RF25 NetCDF."""
    return f"RF25_ind{year}_rfp25.nc"


def audit_single_imd_year(
    year: int,
    raw_dir: Path = DEFAULT_RAW_DIR,
    aoi_boundary_path: Optional[Path] = DEFAULT_BOUNDARY_PATH,
) -> Dict[str, Any]:
    """Audits a single IMD RF25 NetCDF file for a specific year (read-only).

    Returns a structured dictionary with full verification details.
    """
    raw_dir = Path(raw_dir)
    filename = imd_rainfall_filename(year)
    file_path = raw_dir / filename
    sidecar_path = raw_dir / f"{filename}.json"

    is_leap = calendar.isleap(year)
    expected_days = 366 if is_leap else 365

    result: Dict[str, Any] = {
        "year": year,
        "filename": filename,
        "path": str(file_path.as_posix()),
        "file_exists": file_path.exists(),
        "is_leap_year": is_leap,
        "expected_days": expected_days,
        "actual_days": 0,
        "readable": False,
        "variable_present": False,
        "units": None,
        "units_valid": False,
        "time_start": None,
        "time_end": None,
        "duplicate_dates_count": 0,
        "duplicate_dates": [],
        "missing_dates_count": 0,
        "missing_dates": [],
        "out_of_year_dates_count": 0,
        "out_of_year_dates": [],
        "lat_count": 0,
        "lon_count": 0,
        "lat_range": None,
        "lon_range": None,
        "lat_step": None,
        "lon_step": None,
        "coordinates_valid": False,
        "aoi_overlap_valid": False,
        "aoi_cells_count": 0,
        "aoi_nan_count": 0,
        "negative_values_count": 0,
        "min_val": None,
        "max_val": None,
        "mean_val": None,
        "wet_days_count": None,
        "sidecar_exists": sidecar_path.exists(),
        "sidecar_path": str(sidecar_path.as_posix()) if sidecar_path.exists() else None,
        "sidecar_valid": False,
        "sidecar_details": None,
        "status": "MISSING",
        "data_status": "MISSING",
        "provenance_status": "MISSING",
        "issues": [],
    }

    if not file_path.exists():
        result["issues"].append(f"File not found: {filename}")
        return result

    # Sidecar check
    if sidecar_path.exists():
        try:
            with open(sidecar_path, "r", encoding="utf-8") as sf:
                sidecar_data = json.load(sf)
            result["sidecar_valid"] = True
            result["sidecar_details"] = {
                "source_id": sidecar_data.get("project_metadata", {}).get("source_id"),
                "provider": sidecar_data.get("project_metadata", {}).get("provider"),
                "created_at": sidecar_data.get("metadata_json_created_at"),
            }
        except Exception as se:
            result["issues"].append(f"Sidecar exists but is malformed JSON: {se}")
            result["sidecar_valid"] = False

    # Open and inspect NetCDF
    try:
        ds = xr.open_dataset(file_path)
    except Exception as exc:
        result["readable"] = False
        result["status"] = "CORRUPT"
        result["data_status"] = "CORRUPT"
        result["provenance_status"] = "INCOMPLETE" if not result["sidecar_valid"] else "AVAILABLE"
        result["issues"].append(f"Unreadable NetCDF file: {type(exc).__name__}: {exc}")
        return result

    try:
        result["readable"] = True

        # Check variable
        if DATA_VAR in ds.data_vars:
            result["variable_present"] = True
            units = ds[DATA_VAR].attrs.get("units")
            result["units"] = units
            if units == EXPECTED_UNITS:
                result["units_valid"] = True
            else:
                result["issues"].append(f"Unexpected units for {DATA_VAR}: {units!r} (expected {EXPECTED_UNITS!r})")
        else:
            result["issues"].append(f"Variable {DATA_VAR!r} not found in NetCDF")

        # Check time coordinates
        if TIME_NAME in ds.coords:
            raw_times = ds[TIME_NAME].values
            times = pd.to_datetime(raw_times)
            result["actual_days"] = len(times)

            if len(times) > 0:
                result["time_start"] = str(times.min().date())
                result["time_end"] = str(times.max().date())

                # Out of year timestamps
                out_of_year = [str(t.date()) for t in times if t.year != year]
                result["out_of_year_dates_count"] = len(out_of_year)
                if out_of_year:
                    result["out_of_year_dates"] = out_of_year[:5]
                    result["issues"].append(f"Timestamps outside calendar year {year}: {out_of_year[:3]}")

                # Duplicate dates
                dupes = times[times.duplicated()]
                result["duplicate_dates_count"] = len(dupes)
                if len(dupes) > 0:
                    result["duplicate_dates"] = [str(d.date()) for d in dupes[:5]]
                    result["issues"].append(f"Duplicate timestamps found: {len(dupes)}")

                # Missing dates (check against full expected calendar year)
                expected_cal = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
                missing = [str(d.date()) for d in expected_cal if d not in set(times)]
                result["missing_dates_count"] = len(missing)
                if missing:
                    result["missing_dates"] = missing[:5]
                    result["issues"].append(f"Missing calendar dates: {len(missing)} (e.g. {missing[:3]})")

                if len(times) != expected_days:
                    result["issues"].append(
                        f"Day count mismatch: {len(times)} days present, {expected_days} expected (is_leap={is_leap})"
                    )
        else:
            result["issues"].append(f"Time coordinate {TIME_NAME!r} missing")

        # Spatial coordinates
        if LAT_NAME in ds.coords and LON_NAME in ds.coords:
            lat = ds[LAT_NAME].values
            lon = ds[LON_NAME].values
            result["lat_count"] = int(lat.size)
            result["lon_count"] = int(lon.size)
            if lat.size > 0 and lon.size > 0:
                result["lat_range"] = (float(np.min(lat)), float(np.max(lat)))
                result["lon_range"] = (float(np.min(lon)), float(np.max(lon)))
                if lat.size > 1:
                    result["lat_step"] = float(round(abs(lat[1] - lat[0]), 4))
                if lon.size > 1:
                    result["lon_step"] = float(round(abs(lon[1] - lon[0]), 4))

                # Bounds check
                lat_ok = (lat.min() >= -90.0) and (lat.max() <= 90.0)
                lon_ok = (lon.min() >= -180.0) and (lon.max() <= 180.0)
                result["coordinates_valid"] = bool(lat_ok and lon_ok and result["lat_step"] == NATIVE_RESOLUTION and result["lon_step"] == NATIVE_RESOLUTION)
                if not result["coordinates_valid"]:
                    result["issues"].append(
                        f"Coordinate step or range unexpected: lat_step={result['lat_step']}, lon_step={result['lon_step']}"
                    )
        else:
            result["issues"].append(f"Spatial coordinates {LAT_NAME}/{LON_NAME} missing")

        # Numerical checks at AOI cells
        if result["variable_present"] and result["coordinates_valid"]:
            # Greater Mumbai AOI bbox approx: lat 18.8..19.35, lon 72.7..73.05
            try:
                lat = ds[LAT_NAME].values
                lon = ds[LON_NAME].values
                lat_mask = (lat >= 18.8) & (lat <= 19.35)
                lon_mask = (lon >= 72.7) & (lon <= 73.05)
                lat_indices = np.where(lat_mask)[0]
                lon_indices = np.where(lon_mask)[0]

                if len(lat_indices) > 0 and len(lon_indices) > 0:
                    aoi_slice = ds[DATA_VAR].isel({LAT_NAME: lat_indices, LON_NAME: lon_indices}).values
                    result["aoi_cells_count"] = int(len(lat_indices) * len(lon_indices))
                    
                    # Missing / NaN
                    nan_count = int(np.isnan(aoi_slice).sum())
                    result["aoi_nan_count"] = nan_count
                    if nan_count > 0:
                        result["issues"].append(f"NaN values found at AOI cells: {nan_count}")

                    # Negative values (excluding decoded NaNs)
                    valid_vals = aoi_slice[~np.isnan(aoi_slice)]
                    if len(valid_vals) > 0:
                        neg_count = int((valid_vals < 0).sum())
                        result["negative_values_count"] = neg_count
                        if neg_count > 0:
                            result["issues"].append(f"Negative rainfall values found at AOI cells: {neg_count}")

                        result["min_val"] = float(np.min(valid_vals))
                        result["max_val"] = float(np.max(valid_vals))
                        result["mean_val"] = float(np.mean(valid_vals))
                        result["aoi_overlap_valid"] = (nan_count == 0 and neg_count == 0)
                else:
                    result["issues"].append("No grid cells intersect the Greater Mumbai bounding box")
            except Exception as aoi_err:
                result["issues"].append(f"AOI numerical check error: {aoi_err}")

    finally:
        ds.close()

    # Determine overall data status and provenance status
    has_data_errors = (
        not result["readable"]
        or not result["variable_present"]
        or not result["units_valid"]
        or result["actual_days"] != expected_days
        or result["out_of_year_dates_count"] > 0
        or result["duplicate_dates_count"] > 0
        or result["missing_dates_count"] > 0
        or not result["coordinates_valid"]
        or result["aoi_nan_count"] > 0
        or result["negative_values_count"] > 0
    )

    if has_data_errors:
        result["data_status"] = "INVALID"
    else:
        result["data_status"] = "DATA_VALID"

    if result["sidecar_valid"]:
        result["provenance_status"] = "AVAILABLE"
    else:
        result["provenance_status"] = "METADATA_INCOMPLETE"

    if result["data_status"] == "DATA_VALID" and result["provenance_status"] == "AVAILABLE":
        result["status"] = "COMPLETE_AND_VALID"
    elif result["data_status"] == "DATA_VALID" and result["provenance_status"] == "METADATA_INCOMPLETE":
        result["status"] = "DATA_VALID_METADATA_INCOMPLETE"
    else:
        result["status"] = "INVALID"

    return result


def audit_imd_rainfall(
    raw_dir: Path = DEFAULT_RAW_DIR,
    years: Optional[List[int]] = None,
    aoi_boundary_path: Optional[Path] = DEFAULT_BOUNDARY_PATH,
) -> Dict[str, Any]:
    """Runs a complete audit across all requested years (default 2001-2024)

    Cross-checks coordinate consistency across years and compiles corpus totals.
    """
    raw_dir = Path(raw_dir)
    target_years = years if years is not None else YEARS_2001_2024

    yearly_results = {}
    lat_signatures = {}
    lon_signatures = {}

    for y in target_years:
        res = audit_single_imd_year(y, raw_dir=raw_dir, aoi_boundary_path=aoi_boundary_path)
        yearly_results[y] = res
        if res["readable"] and res["coordinates_valid"]:
            lat_signatures[y] = (res["lat_count"], res["lat_range"], res["lat_step"])
            lon_signatures[y] = (res["lon_count"], res["lon_range"], res["lon_step"])

    # Multi-year grid consistency check
    grid_consistent = True
    grid_issue = None
    if len(lat_signatures) > 1:
        first_lat_sig = next(iter(lat_signatures.values()))
        first_lon_sig = next(iter(lon_signatures.values()))
        for y, sig in lat_signatures.items():
            if sig != first_lat_sig:
                grid_consistent = False
                grid_issue = f"Latitude grid mismatch in year {y}: {sig} vs {first_lat_sig}"
                break
        if grid_consistent:
            for y, sig in lon_signatures.items():
                if sig != first_lon_sig:
                    grid_consistent = False
                    grid_issue = f"Longitude grid mismatch in year {y}: {sig} vs {first_lon_sig}"
                    break

    # Summary statistics
    total_years = len(target_years)
    files_present = sum(1 for r in yearly_results.values() if r["file_exists"])
    data_valid_count = sum(1 for r in yearly_results.values() if r["data_status"] == "DATA_VALID")
    complete_valid_count = sum(1 for r in yearly_results.values() if r["status"] == "COMPLETE_AND_VALID")
    metadata_incomplete_count = sum(
        1 for r in yearly_results.values() if r["data_status"] == "DATA_VALID" and r["provenance_status"] == "METADATA_INCOMPLETE"
    )
    invalid_count = sum(1 for r in yearly_results.values() if r["data_status"] == "INVALID")
    missing_count = sum(1 for r in yearly_results.values() if r["status"] == "MISSING")

    all_data_valid = (data_valid_count == total_years) and grid_consistent

    return {
        "dataset_name": "IMD RF25 Daily Gridded Rainfall (0.25°x0.25°)",
        "target_span": f"{target_years[0]}-{target_years[-1]}",
        "total_years_expected": total_years,
        "files_present": files_present,
        "data_valid_years": data_valid_count,
        "complete_and_valid_years": complete_valid_count,
        "metadata_incomplete_years": metadata_incomplete_count,
        "invalid_years": invalid_count,
        "missing_years": missing_count,
        "grid_consistent_across_years": grid_consistent,
        "grid_issue": grid_issue,
        "all_data_valid": all_data_valid,
        "yearly_records": yearly_results,
    }
