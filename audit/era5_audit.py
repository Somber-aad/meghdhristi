"""Read-only integrity auditor for the 2001-2024 ERA5-Land 8-variable reanalysis corpus.

Inspects actual on-disk NetCDF files across both flat and nested batch layouts,
evaluating actual hourly count, timestamp continuity, grid bounds, units,
and cross-variable consistency without trusting manifests or logs alone.
"""
import calendar
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set

import numpy as np
import pandas as pd
import xarray as xr

DEFAULT_RAW_DIR = Path("data/raw/era5_land_humidity")

# Canonical long name <-> CDS short name
CANON_TO_SHORT = {
    "total_precipitation": "tp",
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "surface_pressure": "sp",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
}
SHORT_TO_CANON = {v: k for k, v in CANON_TO_SHORT.items()}
CANONICAL_8_VARIABLES = list(CANON_TO_SHORT.keys())
SHORT_8_VARIABLES = list(SHORT_TO_CANON.keys())

EXPECTED_UNITS = {
    "t2m": "K",
    "d2m": "K",
    "tp": "m",
    "swvl1": "m**3 m**-3",
    "swvl2": "m**3 m**-3",
    "sp": "Pa",
    "u10": "m s**-1",
    "v10": "m s**-1",
}

# Expected bbox and spatial grid
EXPECTED_LAT_BOUNDS = (18.9, 19.3)
EXPECTED_LON_BOUNDS = (72.7, 73.0)
EXPECTED_LAT_POINTS = 5
EXPECTED_LON_POINTS = 4
EXPECTED_GRID_STEP = 0.1

YEARS_2001_2024 = list(range(2001, 2025))
MONTHS_1_12 = list(range(1, 13))


def expected_hourly_count(year: int, month: int) -> int:
    """Expected number of hourly timesteps in year/month."""
    return calendar.monthrange(year, month)[1] * 24


def month_periods_2001_2024() -> List[Tuple[int, int]]:
    """All 288 (year, month) tuples from 2001-01 through 2024-12."""
    periods = []
    for y in YEARS_2001_2024:
        for m in MONTHS_1_12:
            periods.append((y, m))
    return periods


def index_raw_era5_files(raw_dir: Path) -> Dict[Tuple[int, int], List[Path]]:
    """Indexes all existing on-disk ERA5 NetCDF files in a single pass."""
    raw_dir = Path(raw_dir)
    index: Dict[Tuple[int, int], List[Path]] = {}
    if not raw_dir.exists():
        return index

    flat_re = re.compile(r"^era5_land_(\d{4})_(\d{2})\.nc$")
    alt_re = re.compile(r"^(\d{4})_(\d{2})(?:_part\d+)?\.nc$")

    # 1. Direct files under raw_dir
    for p in raw_dir.glob("*.nc"):
        m = flat_re.match(p.name) or alt_re.match(p.name)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            index.setdefault(key, []).append(p)

    # 2. Nested batch directories: era5_land_*_*/raw/<year>/*.nc
    for batch_dir in raw_dir.glob("era5_land_*_*"):
        raw_sub = batch_dir / "raw"
        if raw_sub.exists():
            for p in raw_sub.glob("*/*.nc"):
                m = alt_re.match(p.name)
                if m:
                    key = (int(m.group(1)), int(m.group(2)))
                    if p not in index.setdefault(key, []):
                        index[key].append(p)

    return index


def find_era5_candidate_files(year: int, month: int, raw_dir: Path, file_index: Optional[Dict[Tuple[int, int], List[Path]]] = None) -> List[Path]:
    """Finds candidate NetCDF files for (year, month), using index if provided."""
    if file_index is not None:
        return file_index.get((year, month), [])
    
    # Fallback to single-month index lookup
    raw_dir = Path(raw_dir)
    idx = index_raw_era5_files(raw_dir)
    return idx.get((year, month), [])


def audit_single_era5_month(
    year: int,
    month: int,
    raw_dir: Path = DEFAULT_RAW_DIR,
    file_index: Optional[Dict[Tuple[int, int], List[Path]]] = None,
) -> Dict[str, Any]:
    """Audits the actual file state of a single ERA5-Land month (read-only)."""
    raw_dir = Path(raw_dir)
    period_str = f"{year:04d}-{month:02d}"
    expected_hours = expected_hourly_count(year, month)
    candidate_paths = find_era5_candidate_files(year, month, raw_dir, file_index=file_index)

    result: Dict[str, Any] = {
        "period": period_str,
        "year": year,
        "month": month,
        "file_exists": len(candidate_paths) > 0,
        "candidate_files": [str(p.as_posix()) for p in candidate_paths],
        "primary_file": str(candidate_paths[0].as_posix()) if candidate_paths else None,
        "readable": False,
        "expected_hourly_count": expected_hours,
        "actual_hourly_count": 0,
        "time_start": None,
        "time_end": None,
        "duplicate_timestamps_count": 0,
        "duplicate_timestamps": [],
        "missing_timestamps_count": 0,
        "missing_timestamps": [],
        "time_range_matches_month": False,
        "variables_short_present": [],
        "variables_canon_present": [],
        "missing_canon_variables": list(CANONICAL_8_VARIABLES),
        "present_canon_count": 0,
        "is_8_variable_complete": False,
        "units_found": {},
        "units_valid": False,
        "lat_count": 0,
        "lon_count": 0,
        "lat_range": None,
        "lon_range": None,
        "lat_step": None,
        "lon_step": None,
        "lat_descending": None,
        "lon_ascending": None,
        "coordinates_valid": False,
        "sidecar_exists": False,
        "sidecar_path": None,
        "sidecar_valid": False,
        "status": "MISSING",  # COMPLETE, INCOMPLETE, MISSING, CORRUPT, INVALID
        "issues": [],
    }

    if not candidate_paths:
        result["issues"].append(f"No NetCDF file found for {period_str}")
        return result

    # Prefer flat standard if present, otherwise first candidate
    primary_path = candidate_paths[0]
    sidecar_candidate = primary_path.with_suffix(".json")
    if sidecar_candidate.exists():
        result["sidecar_exists"] = True
        result["sidecar_path"] = str(sidecar_candidate.as_posix())
        try:
            with open(sidecar_candidate, "r", encoding="utf-8") as sf:
                json.load(sf)
            result["sidecar_valid"] = True
        except Exception as se:
            result["issues"].append(f"Sidecar JSON parse error: {se}")

    try:
        ds = xr.open_dataset(primary_path, decode_timedelta=False)
    except Exception as exc:
        result["readable"] = False
        result["status"] = "CORRUPT"
        result["issues"].append(f"Cannot read NetCDF file: {type(exc).__name__}: {exc}")
        return result

    try:
        result["readable"] = True

        # Variables check
        data_vars = list(ds.data_vars)
        canon_present = []
        short_present = []
        for var in data_vars:
            if var in SHORT_TO_CANON:
                short_present.append(var)
                canon_present.append(SHORT_TO_CANON[var])
            elif var in CANON_TO_SHORT:
                canon_present.append(var)
                short_present.append(CANON_TO_SHORT[var])

        result["variables_short_present"] = short_present
        result["variables_canon_present"] = canon_present
        result["present_canon_count"] = len(canon_present)
        missing_vars = [v for v in CANONICAL_8_VARIABLES if v not in canon_present]
        result["missing_canon_variables"] = missing_vars
        result["is_8_variable_complete"] = (len(missing_vars) == 0)

        # Units check
        units_dict = {}
        all_units_valid = True
        for short_var in short_present:
            u = ds[short_var].attrs.get("units")
            units_dict[short_var] = u
            expected_u = EXPECTED_UNITS.get(short_var)
            if expected_u and u != expected_u:
                all_units_valid = False
                result["issues"].append(f"Unit mismatch for {short_var}: {u!r} (expected {expected_u!r})")
        result["units_found"] = units_dict
        result["units_valid"] = all_units_valid if short_present else False

        # Time coordinate check
        tcoord = "valid_time" if "valid_time" in ds.coords else ("time" if "time" in ds.coords else None)
        if tcoord:
            raw_t = ds[tcoord].values
            result["actual_hourly_count"] = int(raw_t.size)
            n_days = calendar.monthrange(year, month)[1]

            if raw_t.size > 0:
                times = pd.DatetimeIndex(raw_t)
                t_min = times.min()
                t_max = times.max()
                result["time_start"] = str(t_min)
                result["time_end"] = str(t_max)

                # Check if matches calendar month
                expected_start = pd.Timestamp(year, month, 1, 0, 0)
                expected_end = pd.Timestamp(year, month, n_days, 23, 0)
                matches_month = (t_min.year == year and t_min.month == month and t_max.year == year and t_max.month == month)
                result["time_range_matches_month"] = matches_month
                if not matches_month:
                    result["issues"].append(f"Time range [{t_min}..{t_max}] does not match expected {period_str}")

                # Fast numpy unique count check for duplicates
                unique_count = len(np.unique(raw_t))
                if unique_count != raw_t.size:
                    dupes = times[times.duplicated()]
                    result["duplicate_timestamps_count"] = len(dupes)
                    result["duplicate_timestamps"] = [str(d) for d in dupes[:5]]
                    result["issues"].append(f"Duplicate hourly timestamps: {len(dupes)}")

                # Fast gap check: if count matches and bounds match and no duplicates, exactly 0 gaps
                if raw_t.size == expected_hours and t_min == expected_start and t_max == expected_end and unique_count == raw_t.size:
                    result["missing_timestamps_count"] = 0
                else:
                    expected_t_range = pd.date_range(expected_start, periods=expected_hours, freq="h")
                    set_times = set(times)
                    missing_t = [str(d) for d in expected_t_range if d not in set_times]
                    result["missing_timestamps_count"] = len(missing_t)
                    if missing_t:
                        result["missing_timestamps"] = missing_t[:5]
                        result["issues"].append(f"Missing hourly timestamps: {len(missing_t)} (expected {expected_hours})")

                if raw_t.size != expected_hours:
                    result["issues"].append(f"Hourly count mismatch: {raw_t.size} present, {expected_hours} expected")
        else:
            result["issues"].append("Time coordinate (valid_time or time) missing")

        # Coordinates check
        if "latitude" in ds.coords and "longitude" in ds.coords:
            lat = ds["latitude"].values
            lon = ds["longitude"].values
            result["lat_count"] = int(lat.size)
            result["lon_count"] = int(lon.size)
            if lat.size > 0 and lon.size > 0:
                result["lat_range"] = (float(np.min(lat)), float(np.max(lat)))
                result["lon_range"] = (float(np.min(lon)), float(np.max(lon)))
                if lat.size > 1:
                    result["lat_step"] = float(round(abs(lat[1] - lat[0]), 4))
                    result["lat_descending"] = bool(lat[0] > lat[-1])
                if lon.size > 1:
                    result["lon_step"] = float(round(abs(lon[1] - lon[0]), 4))
                    result["lon_ascending"] = bool(lon[0] < lon[-1])

                lat_ok = (
                    result["lat_count"] == EXPECTED_LAT_POINTS
                    and abs(result["lat_range"][0] - EXPECTED_LAT_BOUNDS[0]) < 0.05
                    and abs(result["lat_range"][1] - EXPECTED_LAT_BOUNDS[1]) < 0.05
                    and result["lat_step"] == EXPECTED_GRID_STEP
                )
                lon_ok = (
                    result["lon_count"] == EXPECTED_LON_POINTS
                    and abs(result["lon_range"][0] - EXPECTED_LON_BOUNDS[0]) < 0.05
                    and abs(result["lon_range"][1] - EXPECTED_LON_BOUNDS[1]) < 0.05
                    and result["lon_step"] == EXPECTED_GRID_STEP
                )
                result["coordinates_valid"] = bool(lat_ok and lon_ok)
                if not result["coordinates_valid"]:
                    result["issues"].append(
                        f"Coordinate bounds or count mismatch: lat={result['lat_count']} pts {result['lat_range']}, "
                        f"lon={result['lon_count']} pts {result['lon_range']}"
                    )
        else:
            result["issues"].append("Spatial coordinates latitude/longitude missing")

    finally:
        ds.close()

    # Determine status
    is_valid_file_structure = (
        result["readable"]
        and result["coordinates_valid"]
        and result["time_range_matches_month"]
        and result["duplicate_timestamps_count"] == 0
        and result["missing_timestamps_count"] == 0
        and result["actual_hourly_count"] == expected_hours
        and result["units_valid"]
    )

    if not result["readable"] or not result["coordinates_valid"]:
        result["status"] = "INVALID"
    elif is_valid_file_structure and result["is_8_variable_complete"]:
        result["status"] = "COMPLETE"
    elif result["readable"]:
        result["status"] = "INCOMPLETE"
    else:
        result["status"] = "INVALID"

    return result


def audit_era5_land(
    raw_dir: Path = DEFAULT_RAW_DIR,
    periods: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Audits the full 2001-2024 ERA5-Land historical corpus (288 months).

    Inspects all actual files, evaluates variables per month, and assesses
    cross-variable and temporal consistency.
    """
    raw_dir = Path(raw_dir)
    target_periods = periods if periods is not None else month_periods_2001_2024()
    file_index = index_raw_era5_files(raw_dir)

    monthly_results = {}
    complete_count = 0
    incomplete_count = 0
    missing_count = 0
    invalid_count = 0

    variable_presence_counts = {v: 0 for v in CANONICAL_8_VARIABLES}

    for (y, m) in target_periods:
        p_str = f"{y:04d}-{m:02d}"
        res = audit_single_era5_month(y, m, raw_dir=raw_dir, file_index=file_index)
        monthly_results[p_str] = res

        status = res["status"]
        if status == "COMPLETE":
            complete_count += 1
        elif status == "INCOMPLETE":
            incomplete_count += 1
        elif status == "MISSING":
            missing_count += 1
        else:
            invalid_count += 1

        for v in res["variables_canon_present"]:
            if v in variable_presence_counts:
                variable_presence_counts[v] += 1

    # Cross-variable consistency check on complete months
    consistency_anomalies = []
    completed_records = [r for r in monthly_results.values() if r["status"] == "COMPLETE"]

    if completed_records:
        first_rec = completed_records[0]
        ref_lat_count = first_rec["lat_count"]
        ref_lon_count = first_rec["lon_count"]
        ref_lat_range = first_rec["lat_range"]
        ref_lon_range = first_rec["lon_range"]
        ref_units = first_rec["units_found"]

        for rec in completed_records[1:]:
            p = rec["period"]
            if rec["lat_count"] != ref_lat_count or rec["lon_count"] != ref_lon_count:
                consistency_anomalies.append(f"{p}: Spatial grid dimension mismatch ({rec['lat_count']}x{rec['lon_count']} vs {ref_lat_count}x{ref_lon_count})")
            if rec["lat_range"] != ref_lat_range or rec["lon_range"] != ref_lon_range:
                consistency_anomalies.append(f"{p}: Spatial bounds mismatch ({rec['lat_range']}/{rec['lon_range']})")
            if rec["units_found"] != ref_units:
                consistency_anomalies.append(f"{p}: Variable units mismatch ({rec['units_found']} vs {ref_units})")

    total_months = len(target_periods)
    is_corpus_fully_complete = (complete_count == total_months) and (len(consistency_anomalies) == 0)

    return {
        "dataset_name": "ERA5-Land Hourly Reanalysis (8 Historical Variables, 0.1°x0.1°)",
        "target_span": f"{target_periods[0][0]}-{target_periods[0][1]:02d} -> {target_periods[-1][0]}-{target_periods[-1][1]:02d}",
        "total_months_expected": total_months,
        "complete_months_count": complete_count,
        "incomplete_months_count": incomplete_count,
        "missing_months_count": missing_count,
        "invalid_months_count": invalid_count,
        "is_corpus_fully_complete": is_corpus_fully_complete,
        "variable_presence_summary": {
            v: {
                "present_months": variable_presence_counts[v],
                "total_months": total_months,
                "pct": round(100.0 * variable_presence_counts[v] / total_months, 1),
            }
            for v in CANONICAL_8_VARIABLES
        },
        "consistency_anomalies": consistency_anomalies,
        "monthly_records": monthly_results,
    }
