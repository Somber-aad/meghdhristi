"""
Focused ERA5-Land acquisition audit: NEW 2006-2010 batch ONLY (READ-ONLY).

Scope: data/raw/era5_land_humidity/era5_land_2006_2010/raw/{2006..2010}/

Deliberately does NOT re-audit the previously verified batches
(era5_land_2001_2006, era5_land_2012_2016, era5_land_2017_2022) — their
properties are reused here only as a comparison baseline, exactly as
recorded by the prior full audit (scripts/audit_era5_land.py output).

Reuses existing project logic wherever possible instead of
reimplementing checks:
  - ingestion.providers.era5_land_humidity.validate_month_file() for
    per-month unit/duplicate/gap/bbox/all-NaN validation (the same
    function the real acquisition pipeline uses to accept/reject a
    downloaded month).
  - preparation.pipelines.prepare_era5_land_humidity.discover_raw_files()
    to empirically check whether the existing historical pipeline would
    even find these new files.

Does NOT modify, move, rename, or delete any file. Does NOT download,
fill, interpolate, or forward-fill anything.
"""
import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ingestion.providers import era5_land_humidity as era5
from preparation.pipelines.prepare_era5_land_humidity import discover_raw_files, RAW_DIR

BATCH_ROOT = Path("data/raw/era5_land_humidity/era5_land_2006_2010")
RAW_SUBDIR = BATCH_ROOT / "raw"
OUT_JSON = BATCH_ROOT / "audit_2006_2010.json"

YEARS = [2006, 2007, 2008, 2009, 2010]
MONTHS = list(range(1, 13))

# Baseline from the previously verified ERA5-Land batches (recorded by the
# earlier full audit, data/raw/era5_land_acquisition_audit.json) — reused
# for comparison here, NOT re-derived by re-scanning the old files.
BASELINE_GRID = {
    "lat_min": 18.9, "lat_max": 19.3, "lon_min": 72.7, "lon_max": 73.0,
    "lat_points": 5, "lon_points": 4, "resolution_deg": 0.1,
}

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

# Physically-plausible sanity bounds (flag-only, never auto-corrected).
PLAUSIBLE_RANGES = {
    "t2m": (250.0, 330.0),      # K, ~ -23C to 57C
    "d2m": (250.0, 320.0),      # K
    "sp": (60000.0, 106000.0),  # Pa
    "swvl1": (0.0, 1.0),
    "swvl2": (0.0, 1.0),
    "tp": (0.0, 0.5),           # m/hour, generous upper bound
    "u10": (-60.0, 60.0),       # m/s
    "v10": (-60.0, 60.0),
}


def header_info(path: Path) -> dict:
    info = {"readable": True, "error": None}
    try:
        ds = xr.open_dataset(path, decode_timedelta=False)
        try:
            info["variables"] = list(ds.data_vars)
            if "latitude" in ds.coords:
                lat = ds["latitude"].values
                info["lat"] = [float(x) for x in lat]
                info["lat_step"] = float(round(abs(lat[0] - lat[1]), 4)) if len(lat) > 1 else None
                info["lat_descending"] = bool(lat[0] > lat[-1]) if len(lat) > 1 else None
            if "longitude" in ds.coords:
                lon = ds["longitude"].values
                info["lon"] = [float(x) for x in lon]
                info["lon_step"] = float(round(abs(lon[1] - lon[0]), 4)) if len(lon) > 1 else None
            tcoord = "valid_time" if "valid_time" in ds.coords else ("time" if "time" in ds.coords else None)
            info["time_coord"] = tcoord
            if tcoord:
                t = pd.DatetimeIndex(ds[tcoord].values)
                info["time_start"] = t.min()
                info["time_end"] = t.max()
                info["n_timestamps"] = len(t)
                info["n_unique_timestamps"] = len(t.unique())
                info["n_duplicate_timestamps"] = len(t) - len(t.unique())
                info["is_monotonic"] = bool(t.is_monotonic_increasing)
                if len(t) > 1:
                    expected = pd.date_range(t.min(), t.max(), freq="h")
                    info["internal_hourly_gap_count"] = len(expected) - len(t.unique())
                else:
                    info["internal_hourly_gap_count"] = 0
            # value sanity + fill/NaN check, one var at a time (cheap: small AOI grid)
            value_checks = {}
            for v in info["variables"]:
                da = ds[v]
                arr = da.values
                n_nan = int(np.isnan(arr).sum())
                all_nan = bool(n_nan == arr.size)
                units = da.attrs.get("units")
                out_of_range = None
                if not all_nan and v in PLAUSIBLE_RANGES:
                    lo, hi = PLAUSIBLE_RANGES[v]
                    finite = arr[~np.isnan(arr)]
                    if finite.size:
                        out_of_range = bool(finite.min() < lo or finite.max() > hi)
                value_checks[v] = {
                    "units": units, "all_nan": all_nan,
                    "nan_fraction": round(n_nan / arr.size, 4) if arr.size else None,
                    "suspicious_out_of_plausible_range": out_of_range,
                }
            info["value_checks"] = value_checks
        finally:
            ds.close()
    except Exception as e:
        info["readable"] = False
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def main():
    print(f"Auditing NEW batch only: {BATCH_ROOT}")
    if not RAW_SUBDIR.exists():
        print(f"ERROR: {RAW_SUBDIR} does not exist.")
        return

    # ---- 0. confirm 2011 absence (report only, never fabricate) ----
    year_2011_present = (BATCH_ROOT.parent / "era5_land_2011").exists() or any(
        (RAW_SUBDIR / "2011").exists() for _ in [0]
    )
    # Scan for any stray ERA5-Land-named 2011 file only (e.g. "2011_01.nc" or
    # "era5_land_2011_01.nc"). Deliberately excludes other datasets that
    # happen to have "2011" in their name (e.g. RF25_ind2011_rfp25.nc is IMD
    # rainfall, not ERA5-Land — confirmed by the prior full audit) so this
    # check isn't a false positive on an unrelated file.
    stray_2011_files = sorted(
        str(p.as_posix()) for p in BATCH_ROOT.parent.rglob("*.nc")
        if p.stem in (f"2011_{m:02d}" for m in range(1, 13))
        or p.stem.startswith("era5_land_2011_")
    )

    # ---- 1. discover files (year/month/part), ignore .json/test dirs ----
    file_records = []
    for year in YEARS:
        year_dir = RAW_SUBDIR / str(year)
        if not year_dir.exists():
            continue
        for nc_path in sorted(year_dir.glob("*.nc")):
            stem = nc_path.stem
            parts = stem.split("_")
            claimed_year = int(parts[0])
            claimed_month = int(parts[1])
            claimed_part = parts[2] if len(parts) > 2 else None
            rec = {
                "path": str(nc_path.as_posix()),
                "claimed_year": claimed_year,
                "claimed_month": claimed_month,
                "claimed_part": claimed_part,
                "is_base_file": claimed_part is None,
            }
            rec.update(header_info(nc_path))
            sidecar = nc_path.with_suffix(".json")
            rec["json_sidecar"] = str(sidecar.as_posix()) if sidecar.exists() else None
            file_records.append(rec)

    n_files = len(file_records)
    base_files = [r for r in file_records if r["is_base_file"]]
    part_files = [r for r in file_records if not r["is_base_file"]]
    print(f"Found {n_files} .nc files ({len(base_files)} base month files, {len(part_files)} part/extra files)")

    # ---- 2. expected vs actual monthly coverage ----
    expected_files = len(YEARS) * 12
    by_ym_base = {(r["claimed_year"], r["claimed_month"]): r for r in base_files}
    coverage = {}
    missing_months = []
    for y in YEARS:
        coverage[y] = {}
        for m in MONTHS:
            present = (y, m) in by_ym_base
            coverage[y][m] = present
            if not present:
                missing_months.append(f"{y}-{m:02d}")

    # duplicate base files per (year,month) — shouldn't happen (glob keeps last, so check directly)
    dup_check = {}
    for y in YEARS:
        for m in MONTHS:
            matches = [r for r in base_files if r["claimed_year"] == y and r["claimed_month"] == m]
            if len(matches) > 1:
                dup_check[f"{y}-{m:02d}"] = [r["path"] for r in matches]

    # "extra" files: part files, or files whose folder year doesn't match the filename year
    extra_files = [r["path"] for r in file_records if not r["is_base_file"]]
    filename_folder_mismatches = [
        r["path"] for r in file_records
        if r["claimed_year"] != int(Path(r["path"]).parent.name)
    ]

    # ---- 3. filename vs internal-content period check + reuse era5.validate_month_file ----
    filename_content_mismatches = []
    reused_validation = {}
    for r in base_files:
        y, m = r["claimed_year"], r["claimed_month"]
        if r.get("time_start") is not None:
            ts_start, ts_end = r["time_start"], r["time_end"]
            claimed_start = pd.Timestamp(year=y, month=m, day=1)
            claimed_end_days = calendar.monthrange(y, m)[1]
            claimed_end = pd.Timestamp(year=y, month=m, day=claimed_end_days, hour=23)
            if ts_start != claimed_start or ts_end != claimed_end:
                filename_content_mismatches.append({
                    "path": r["path"], "claimed_period": f"{y}-{m:02d}",
                    "actual_first_timestamp": str(ts_start), "actual_last_timestamp": str(ts_end),
                })
        # reuse the real acquisition-time validator (units, dup/gap, bbox coverage, all-NaN, month match)
        result = era5.validate_month_file(Path(r["path"]), y, m)
        reused_validation[f"{y}-{m:02d}"] = result

    validation_failures = {k: v["reason"] for k, v in reused_validation.items() if not v["valid"]}

    # ---- 4. timestamp integrity (duplicates / internal gaps), from headers already collected ----
    duplicate_timestamp_files = [r["path"] for r in base_files if r.get("n_duplicate_timestamps", 0) > 0]
    internal_gap_files = [
        {"path": r["path"], "gap_count": r["internal_hourly_gap_count"]}
        for r in base_files if r.get("internal_hourly_gap_count", 0) > 0
    ]
    non_monotonic_files = [r["path"] for r in base_files if r.get("is_monotonic") is False]

    # ---- 5. cross-file / cross-month continuity (base files only, chronological) ----
    ordered = sorted(base_files, key=lambda r: (r["claimed_year"], r["claimed_month"]))
    cross_file_gaps = []
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev.get("time_end") is None or nxt.get("time_start") is None:
            continue
        expected_next_start = prev["time_end"] + pd.Timedelta(hours=1)
        if nxt["time_start"] != expected_next_start:
            cross_file_gaps.append({
                "from": prev["path"], "to": nxt["path"],
                "prev_last_timestamp": str(prev["time_end"]),
                "expected_next_first_timestamp": str(expected_next_start),
                "actual_next_first_timestamp": str(nxt["time_start"]),
            })
    chronological_ordering_pass = all(
        ordered[i]["time_start"] <= ordered[i + 1]["time_start"]
        for i in range(len(ordered) - 1)
        if ordered[i].get("time_start") is not None and ordered[i + 1].get("time_start") is not None
    )
    last_2010_ts = next((r["time_end"] for r in reversed(ordered) if r["claimed_year"] == 2010 and r["claimed_month"] == 12), None)

    # ---- 6. NetCDF structural / variable / spatial-grid consistency vs baseline ----
    variable_sets = {}
    grid_mismatches = []
    for r in base_files:
        vs = tuple(sorted(r.get("variables", [])))
        variable_sets.setdefault(vs, []).append(r["path"])
        if r.get("lat"):
            lat_min, lat_max = min(r["lat"]), max(r["lat"])
            lon_min, lon_max = min(r["lon"]), max(r["lon"])
            if not (
                abs(lat_min - BASELINE_GRID["lat_min"]) < 1e-6 and abs(lat_max - BASELINE_GRID["lat_max"]) < 1e-6
                and abs(lon_min - BASELINE_GRID["lon_min"]) < 1e-6 and abs(lon_max - BASELINE_GRID["lon_max"]) < 1e-6
                and len(r["lat"]) == BASELINE_GRID["lat_points"] and len(r["lon"]) == BASELINE_GRID["lon_points"]
            ):
                grid_mismatches.append(r["path"])

    unreadable_files = [{"path": r["path"], "error": r["error"]} for r in file_records if not r["readable"]]

    # variables actually present across all base files (canonical names)
    all_vars_seen = sorted({v for r in base_files for v in r.get("variables", [])})
    canon_seen = sorted(SHORT_TO_CANON.get(v, f"UNEXPECTED:{v}") for v in all_vars_seen)
    per_month_missing_vars = {
        f"{r['claimed_year']}-{r['claimed_month']:02d}": sorted(set(CANON_TO_SHORT) - {SHORT_TO_CANON.get(v) for v in r.get("variables", [])})
        for r in base_files
        if set(CANON_TO_SHORT) - {SHORT_TO_CANON.get(v) for v in r.get("variables", [])}
    }

    # ---- 7. value/data integrity anomalies ----
    value_anomalies = []
    for r in base_files:
        for var, chk in r.get("value_checks", {}).items():
            if chk["all_nan"] or chk["suspicious_out_of_plausible_range"]:
                value_anomalies.append({
                    "path": r["path"], "variable": var,
                    "all_nan": chk["all_nan"],
                    "suspicious_out_of_plausible_range": chk["suspicious_out_of_plausible_range"],
                    "units": chk["units"],
                })

    # ---- 8. JSON sidecars ----
    base_missing_sidecar = [r["path"] for r in base_files if r["json_sidecar"] is None]
    part_missing_sidecar = [r["path"] for r in part_files if r["json_sidecar"] is None]
    sidecar_mismatches = []
    for r in base_files:
        if r["json_sidecar"] is None:
            continue
        try:
            with open(r["json_sidecar"], "r", encoding="utf-8") as f:
                sc = json.load(f)
        except Exception as e:
            sidecar_mismatches.append({"path": r["json_sidecar"], "error": f"unreadable: {e}"})
            continue
        problems = []
        if sc.get("filename") and sc["filename"] != Path(r["path"]).name:
            problems.append(f"sidecar filename {sc.get('filename')!r} != actual {Path(r['path']).name!r}")
        req_period = sc.get("requested_date_range", {}).get("period")
        if req_period and req_period != f"{r['claimed_year']}-{r['claimed_month']:02d}":
            problems.append(f"sidecar period {req_period!r} != filename-implied {r['claimed_year']}-{r['claimed_month']:02d}")
        present = sc.get("variables_actually_present")
        if present:
            claimed_canon = set(present)
            actual_canon = {SHORT_TO_CANON.get(v) for v in r.get("variables", [])}
            if claimed_canon != actual_canon:
                problems.append(f"sidecar variables_actually_present {sorted(claimed_canon)} != actual nc contents {sorted(actual_canon)}")
        if problems:
            sidecar_mismatches.append({"path": r["json_sidecar"], "problems": problems})

    # ---- 9. pipeline discoverability (empirical, reusing the real discovery function) ----
    discovered = [str(p.as_posix()) for p in discover_raw_files(RAW_DIR)]
    new_batch_paths = {r["path"] for r in base_files}
    discovered_new_batch = sorted(new_batch_paths & set(discovered))
    pipeline_would_discover = len(discovered_new_batch) > 0

    # ---- assemble report ----
    n_present_months = sum(1 for y in YEARS for m in MONTHS if coverage[y][m])
    coverage_lines = {
        y: ("complete (12/12 months)" if all(coverage[y][m] for m in MONTHS)
            else f"partial — missing {[f'{y}-{m:02d}' for m in MONTHS if not coverage[y][m]]}")
        for y in YEARS
    }

    duplicate_files_found = {**dup_check}

    timestamp_integrity_pass = (
        not duplicate_timestamp_files and not internal_gap_files
        and not cross_file_gaps and chronological_ordering_pass
    )

    blockers = []
    if missing_months:
        blockers.append(f"{len(missing_months)} month(s) missing within 2006-2010: {missing_months}")
    if validation_failures:
        blockers.append(f"{len(validation_failures)} month(s) failed reused era5.validate_month_file(): {list(validation_failures.keys())}")
    if duplicate_timestamp_files:
        blockers.append(f"duplicate timestamps in: {duplicate_timestamp_files}")
    if internal_gap_files:
        blockers.append(f"internal hourly gaps in: {[g['path'] for g in internal_gap_files]}")
    if cross_file_gaps:
        blockers.append(f"{len(cross_file_gaps)} cross-file boundary gap(s)")
    if not chronological_ordering_pass:
        blockers.append("base files not chronologically ordered by internal timestamp")
    if grid_mismatches:
        blockers.append(f"{len(grid_mismatches)} file(s) have a spatial grid inconsistent with the verified baseline")
    if unreadable_files:
        blockers.append(f"{len(unreadable_files)} unreadable/corrupt file(s)")
    if per_month_missing_vars:
        blockers.append(f"{len(per_month_missing_vars)} month(s) missing one or more of the 8 tracked variables")
    if filename_content_mismatches:
        blockers.append(f"{len(filename_content_mismatches)} file(s) where internal time range disagrees with filename-claimed period")
    if not pipeline_would_discover:
        blockers.append(
            "existing preparation.pipelines.prepare_era5_land_humidity.discover_raw_files() does NOT "
            "find any file in this new batch — it globs 'era5_land_*.nc' directly under data/raw/era5_land_humidity/, "
            "non-recursively, but the new files live at era5_land_2006_2010/raw/<year>/<year>_<month>.nc "
            "(nested, different filename convention). This is a pre-existing structural gap shared with the "
            "already-verified batches, not something newly broken by this acquisition."
        )
    if dup_check:
        blockers.append(f"duplicate base files for the same year-month: {list(dup_check.keys())}")

    # Data-quality blockers vs. pipeline-wiring blocker are kept distinct:
    # the former would mean the acquisition itself is bad; the latter means
    # good data isn't yet reachable by discover_raw_files() — a pre-existing
    # gap shared with every already-verified batch, not something this new
    # acquisition introduced.
    data_quality_blockers = [b for b in blockers if not b.startswith("existing preparation")]
    pipeline_wiring_blocked = not pipeline_would_discover

    verdict = "BLOCKED" if blockers else "READY"
    data_is_clean = len(data_quality_blockers) == 0

    report = {
        "scope": "era5_land_humidity/era5_land_2006_2010 ONLY — previously verified batches not re-audited",
        "coverage": {
            "per_year": coverage_lines,
            "2011": "MISSING / NOT ACQUIRED" if not stray_2011_files else f"UNEXPECTED FILES FOUND: {stray_2011_files}",
            "months_present": n_present_months,
            "months_expected": expected_files,
            "missing_months": missing_months,
        },
        "file_counts": {
            "expected_base_files": expected_files,
            "found_base_files": len(base_files),
            "missing_base_files": expected_files - len(base_files),
            "extra_or_part_files": extra_files,
            "duplicate_base_files_same_month": dup_check,
            "filename_folder_location_mismatches": filename_folder_mismatches,
        },
        "timestamp_integrity": {
            "duplicate_timestamps_found_in": duplicate_timestamp_files,
            "internal_hourly_gaps": internal_gap_files,
            "cross_file_boundary_gaps": cross_file_gaps,
            "chronological_ordering_pass": chronological_ordering_pass,
            "last_verified_timestamp_2010": str(last_2010_ts) if last_2010_ts is not None else None,
            "continuity_expectation_stops_at": "2010-12-31T23:00:00 (2011 not acquired, per known gap)",
            "overall_pass": timestamp_integrity_pass,
        },
        "filename_vs_content": {
            "mismatches": filename_content_mismatches,
        },
        "reused_pipeline_validation": {
            "function": "ingestion.providers.era5_land_humidity.validate_month_file()",
            "results_by_month": reused_validation,
            "failures": validation_failures,
        },
        "structural_and_spatial": {
            "distinct_variable_sets_across_base_files": {str(k): v for k, v in variable_sets.items()},
            "variables_seen_canonical": canon_seen,
            "per_month_missing_expected_variables": per_month_missing_vars,
            "baseline_grid_reference": BASELINE_GRID,
            "files_with_grid_mismatch_vs_baseline": grid_mismatches,
            "grid_matches_previously_verified_baseline": len(grid_mismatches) == 0,
            "unreadable_files": unreadable_files,
        },
        "value_integrity": {
            "anomalies": value_anomalies,
        },
        "json_sidecars": {
            "base_files_missing_sidecar": base_missing_sidecar,
            "part_files_missing_sidecar": part_missing_sidecar,
            "sidecar_content_mismatches": sidecar_mismatches,
        },
        "pipeline_compatibility": {
            "discover_raw_files_would_find_new_batch": pipeline_would_discover,
            "new_batch_files_discovered": discovered_new_batch,
            "reason": (
                "discover_raw_files() globs 'era5_land_*.nc' directly under data/raw/era5_land_humidity/ "
                "(non-recursive); new batch files are nested under era5_land_2006_2010/raw/<year>/ with "
                "'<year>_<month>.nc' naming (no 'era5_land_' prefix) — not matched by that glob."
            ),
        },
        "blockers": blockers,
        "data_quality_blockers": data_quality_blockers,
        "pipeline_wiring_blocked": pipeline_wiring_blocked,
        "data_is_clean": data_is_clean,
        "verdict": verdict,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    # ---- terminal summary ----
    print("\n" + "=" * 70)
    print("ERA5-LAND 2006-2010 (NEW BATCH) — FOCUSED AUDIT")
    print("=" * 70)
    print("\nA. Coverage")
    for y in YEARS:
        print(f"  {y}: {coverage_lines[y]}")
    print(f"  2011: {report['coverage']['2011']}")
    print("\nB. File count")
    print(f"  Expected files: {expected_files}")
    print(f"  Found files: {len(base_files)} base (+{len(part_files)} part/extra)")
    print(f"  Missing files: {expected_files - len(base_files)}")
    print(f"  Extra/unexpected files: {extra_files if extra_files else 'none'}")
    print("\nC. Timestamp integrity")
    print(f"  Duplicate timestamps: {'YES' if duplicate_timestamp_files else 'NO'}")
    print(f"  Internal hourly gaps: {'YES' if internal_gap_files else 'NO'}")
    print(f"  Cross-file gaps: {'YES' if cross_file_gaps else 'NO'}")
    print(f"  Chronological ordering: {'PASS' if chronological_ordering_pass else 'FAIL'}")
    print("\nD. Spatial consistency")
    print(f"  Grid dimensions: {BASELINE_GRID['lat_points']}x{BASELINE_GRID['lon_points']}")
    print(f"  Resolution: {BASELINE_GRID['resolution_deg']} deg")
    print(f"  Matches previously verified ERA5-Land grid: {'YES' if not grid_mismatches else 'NO'}")
    print("\nE. Variable/data integrity")
    print(f"  Variables seen: {canon_seen}")
    print(f"  Months missing expected variables: {list(per_month_missing_vars.keys()) if per_month_missing_vars else 'none'}")
    print(f"  Value anomalies flagged: {len(value_anomalies)}")
    print("\nF. JSON sidecars")
    print(f"  Base files missing sidecar: {len(base_missing_sidecar)}")
    print(f"  Part files missing sidecar: {len(part_missing_sidecar)}")
    print(f"  Sidecar content mismatches: {len(sidecar_mismatches)}")
    print("\nG. Historical pipeline compatibility")
    print(f"  {'READY' if pipeline_would_discover else 'BLOCKED'} — discover_raw_files() "
          f"{'found' if pipeline_would_discover else 'did NOT find'} any new-batch file")
    print("\nData-quality blockers (acquisition itself):")
    for b in data_quality_blockers:
        print(f"  - {b}")
    if not data_quality_blockers:
        print("  (none)")
    print("\nPipeline-wiring blocker (discovery, not data quality):")
    print(f"  {'(none)' if not pipeline_wiring_blocked else blockers[-1] if blockers and blockers[-1].startswith('existing preparation') else 'discover_raw_files() does not find this batch'}")
    print(f"\nFull report: {OUT_JSON}")

    print("\n" + "=" * 70)
    if data_is_clean and not stray_2011_files:
        print("AUDIT PASSED WITH COVERAGE GAP — 2006-2010 is clean, but 2011 is not acquired.")
        if pipeline_wiring_blocked:
            print(
                "NOTE: data quality is clean, but discover_raw_files() will not currently find these "
                "files (pre-existing glob/path mismatch shared with all prior batches) — that must be "
                "resolved separately before this batch flows through the historical pipeline."
            )
    elif data_is_clean:
        print("AUDIT PASSED — 2006-2010 is clean and ready for historical processing.")
    else:
        print("AUDIT BLOCKED — issues must be resolved before historical processing.")


if __name__ == "__main__":
    main()
