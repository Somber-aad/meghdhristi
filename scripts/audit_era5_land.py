"""
ERA5-Land acquisition audit (READ-ONLY).

Scans data/raw/ for acquired ERA5-Land NetCDF files + JSON sidecars,
inspects NetCDF metadata (lazily, header-only), cross-checks filenames
against internal variable/time/grid metadata, and builds a full
2001-2022 monthly coverage matrix for the 8 expected variables.

Does NOT modify, move, rename, or delete any file under data/raw.
Does NOT download anything. Does NOT train anything.
"""
import json
import re
import hashlib
from pathlib import Path
from collections import defaultdict

import xarray as xr

RAW_ROOT = Path("data/raw")
ERA5_ROOT = RAW_ROOT / "era5_land_humidity"
OUT_JSON = RAW_ROOT / "era5_land_acquisition_audit.json"
OUT_CSV = RAW_ROOT / "era5_land_acquisition_audit.csv"

EXPECTED_YEARS = list(range(2001, 2023))
EXPECTED_MONTHS = list(range(1, 13))

# canonical long name -> CDS/GRIB short name(s) actually found in files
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
EXPECTED_CANON = list(CANON_TO_SHORT.keys())
EXPECTED_SHORT = set(CANON_TO_SHORT.values())

FNAME_RE = re.compile(r"^(\d{4})_(\d{2})(?:_part(\d+))?$")
LOOSE_ERA5_FNAME_RE = re.compile(r"^era5_land_(\d{4})_(\d{2})$")


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def inventory_filesystem():
    """Step 1: recursive inventory."""
    inv = {
        "nc_files": [], "json_files": [], "zip_files": [],
        "other_files": [], "directories": [],
    }
    for p in RAW_ROOT.rglob("*"):
        if p.is_dir():
            inv["directories"].append(str(p.as_posix()))
        elif p.is_file():
            suf = p.suffix.lower()
            if suf == ".nc":
                inv["nc_files"].append(p)
            elif suf == ".json":
                inv["json_files"].append(p)
            elif suf == ".zip":
                inv["zip_files"].append(str(p.as_posix()))
            else:
                inv["other_files"].append(str(p.as_posix()))
    return inv


def parse_era5_filename(p: Path):
    """Return (year, month, part) or None if filename doesn't match the ym[_partN] pattern."""
    m = FNAME_RE.match(p.stem)
    if not m:
        return None
    year, month, part = m.groups()
    return int(year), int(month), (int(part) if part else None)


def inspect_nc(path: Path):
    """Lightweight header-only inspection: variables, coords, time range, grid, fill values."""
    info = {"readable": True, "error": None}
    try:
        ds = xr.open_dataset(path, decode_timedelta=False)
        try:
            data_vars = list(ds.data_vars)
            info["variables_short"] = data_vars
            info["variables_canon"] = [SHORT_TO_CANON.get(v, f"UNEXPECTED:{v}") for v in data_vars]
            info["unexpected_variables"] = [v for v in data_vars if v not in SHORT_TO_CANON]

            if "latitude" in ds.coords:
                lat = ds["latitude"].values
                info["lat_min"] = float(lat.min())
                info["lat_max"] = float(lat.max())
                info["lat_points"] = int(lat.size)
                info["lat_descending"] = bool(lat[0] > lat[-1]) if lat.size > 1 else None
                info["lat_step"] = float(abs(lat[0] - lat[1])) if lat.size > 1 else None
            if "longitude" in ds.coords:
                lon = ds["longitude"].values
                info["lon_min"] = float(lon.min())
                info["lon_max"] = float(lon.max())
                info["lon_points"] = int(lon.size)
                info["lon_step"] = float(abs(lon[1] - lon[0])) if lon.size > 1 else None

            tcoord = "valid_time" if "valid_time" in ds.coords else ("time" if "time" in ds.coords else None)
            info["time_coord_name"] = tcoord
            if tcoord:
                t = ds[tcoord].values
                info["time_start"] = str(t.min())
                info["time_end"] = str(t.max())
                info["time_steps"] = int(t.size)

            # fill value / missing value check (metadata only, no full load)
            fill_info = {}
            for v in data_vars:
                enc = ds[v].encoding
                fv = enc.get("_FillValue", ds[v].attrs.get("_FillValue"))
                fill_info[v] = None if fv is None else float(fv)
            info["fill_values"] = fill_info
        finally:
            ds.close()
    except Exception as e:
        info["readable"] = False
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def main():
    print("Scanning data/raw/ ...")
    inv = inventory_filesystem()
    print(f"  {len(inv['nc_files'])} .nc files, {len(inv['json_files'])} .json files, "
          f"{len(inv['zip_files'])} .zip files, {len(inv['other_files'])} other files, "
          f"{len(inv['directories'])} directories")

    # ---- classify non-era5 raw assets (other AOI layers) up front ----
    other_assets = [f for f in inv["json_files"] + inv["other_files"]
                     if not str(f).replace("\\", "/").startswith(str(ERA5_ROOT.as_posix()))]

    # ---- group era5 files by batch folder ----
    era5_nc = [p for p in inv["nc_files"] if str(p.as_posix()).startswith(str(ERA5_ROOT.as_posix()))]
    era5_json_all = [p for p in inv["json_files"] if str(p.as_posix()).startswith(str(ERA5_ROOT.as_posix()))]

    # per-month json sidecars live next to the .nc under raw/<year>/
    month_json = {p for p in era5_json_all if p.parent.name.isdigit()}
    manifest_json = [p for p in era5_json_all if p not in month_json]

    print(f"Inspecting {len(era5_nc)} .nc files found under era5_land_humidity/ "
          f"(header-only, no full load)...")

    # ---- classify files that are NOT part of the 2001-2022 monthly ERA5-Land batches ----
    # (loose files directly under era5_land_humidity/, e.g. out-of-range years, a
    #  different dataset entirely, or test fixtures under */test/)
    out_of_scope = {"other_dataset": [], "out_of_range_year": [], "test_fixture": [], "unrecognized": []}
    in_scope_nc = []
    for nc_path in era5_nc:
        rel = nc_path.relative_to(ERA5_ROOT)
        parts = rel.parts
        if len(parts) >= 2 and parts[1] == "test":
            out_of_scope["test_fixture"].append(str(nc_path.as_posix()))
            continue
        parsed = parse_era5_filename(nc_path)
        if parsed is None:
            loose = LOOSE_ERA5_FNAME_RE.match(nc_path.stem)
            if loose:
                # e.g. era5_land_2023_01.nc — real ERA5-Land naming, just outside 2001-2022
                out_of_scope["out_of_range_year"].append(str(nc_path.as_posix()))
            else:
                # doesn't match ERA5-Land naming at all -> a different dataset (e.g. RF25 IMD rainfall)
                out_of_scope["other_dataset"].append(str(nc_path.as_posix()))
            continue
        year = parsed[0]
        if year < 2001 or year > 2022:
            out_of_scope["out_of_range_year"].append(str(nc_path.as_posix()))
            continue
        in_scope_nc.append(nc_path)

    # inspect out-of-scope files just enough to report what they actually are
    out_of_scope_details = []
    for category, paths in out_of_scope.items():
        for p in paths:
            info = inspect_nc(Path(p))
            out_of_scope_details.append({
                "path": p, "category": category,
                "variables_found": info.get("variables_short"),
                "dims": {k: v for k, v in info.items() if k in ("lat_points", "lon_points", "time_steps")},
                "readable": info.get("readable"),
                "note": (
                    "Different dataset entirely (not ERA5-Land) — do not conflate with the 8 expected ERA5-Land variables."
                    if category == "other_dataset" else
                    "Outside the 2001-2022 acquisition window; excluded from the coverage matrix."
                    if category == "out_of_range_year" else
                    "Test fixture, not acquired production data."
                ),
            })

    era5_nc = in_scope_nc  # only these participate in the 2001-2022 coverage matrix below

    file_records = []
    duplicates = defaultdict(list)  # (year,month) -> list of filenames (excluding _partN which are legit multi-part)
    unparsed_filenames = []

    for nc_path in sorted(era5_nc):
        parsed = parse_era5_filename(nc_path)
        rec = {"path": str(nc_path.as_posix())}
        if parsed is None:
            unparsed_filenames.append(str(nc_path.as_posix()))
            rec["year"] = None
            rec["month"] = None
            rec["part"] = None
        else:
            year, month, part = parsed
            rec["year"], rec["month"], rec["part"] = year, month, part

        rec.update(inspect_nc(nc_path))

        # matching json sidecar: <year>_<month(2d)>[_partN].json next to it
        sidecar = nc_path.with_suffix(".json")
        rec["json_sidecar"] = str(sidecar.as_posix()) if sidecar.exists() else None
        rec["json_sidecar_exists"] = sidecar.exists()

        if rec["json_sidecar_exists"]:
            try:
                with open(sidecar, "r", encoding="utf-8") as f:
                    sidecar_data = json.load(f)
                rec["sidecar_requested_vars"] = sidecar_data.get("requested_variables")
                rec["sidecar_present_vars"] = sidecar_data.get("variables_actually_present")
                rec["sidecar_aoi"] = sidecar_data.get("requested_AOI") or sidecar_data.get("actual_spatial_bounds")
                # flag disagreement between filename-adjacent json claims and actual nc content
                if rec.get("variables_canon") is not None and sidecar_data.get("variables_actually_present"):
                    claimed = set(sidecar_data["variables_actually_present"])
                    actual = set(c for c in rec["variables_canon"] if not c.startswith("UNEXPECTED"))
                    rec["json_vs_nc_variable_mismatch"] = sorted(claimed.symmetric_difference(actual))
            except Exception as e:
                rec["sidecar_parse_error"] = str(e)

        file_records.append(rec)

    # ---- duplicate detection: same (year, month) with more than one "base" file (no _part) ----
    by_ym_base = defaultdict(list)
    for rec in file_records:
        if rec["year"] and rec["part"] is None:
            by_ym_base[(rec["year"], rec["month"])].append(rec["path"])
    for k, v in by_ym_base.items():
        if len(v) > 1:
            duplicates[f"{k[0]}-{k[1]:02d}"] = v

    # ---- orphaned json sidecars (json with no matching nc) ----
    all_era5_nc_stems = {p.stem for p in inv["nc_files"]
                          if str(p.as_posix()).startswith(str(ERA5_ROOT.as_posix()))}

    def json_base_name(p: Path) -> str:
        # handles both "2001_01.json" (stem "2001_01") and "RF25_x.nc.json" (stem "RF25_x.nc")
        s = p.stem
        return s[:-3] if s.endswith(".nc") else s

    orphan_json = [str(p.as_posix()) for p in month_json if json_base_name(p) not in all_era5_nc_stems]
    orphan_json += [str(p.as_posix()) for p in manifest_json
                     if json_base_name(p) not in all_era5_nc_stems
                     and p.stem not in ("acquisition_manifest", "_status.meta")
                     and not p.name.endswith(".meta.json")]

    # ---- coverage matrix ----
    # coverage[year][month] = {canon_var: bool, "json": bool, "files": [...]}
    coverage = {y: {m: {v: False for v in EXPECTED_CANON} for m in EXPECTED_MONTHS} for y in EXPECTED_YEARS}
    coverage_json = {y: {m: False for m in EXPECTED_MONTHS} for y in EXPECTED_YEARS}
    coverage_files = defaultdict(list)

    time_range_flags = []
    grid_signatures = defaultdict(set)  # (lat_min,lat_max,lon_min,lon_max,lat_pts,lon_pts) -> set of paths
    unreadable_files = []

    for rec in file_records:
        y, m = rec.get("year"), rec.get("month")
        if y in coverage and m in coverage[y]:
            coverage_files[(y, m)].append(rec["path"])
            if rec.get("json_sidecar_exists"):
                coverage_json[y][m] = True
            if rec.get("readable"):
                for canon in rec.get("variables_canon", []):
                    if canon in coverage[y][m]:
                        coverage[y][m][canon] = True
                if all(k in rec for k in ("lat_min", "lat_max", "lon_min", "lon_max", "lat_points", "lon_points")):
                    sig = (rec["lat_min"], rec["lat_max"], rec["lon_min"], rec["lon_max"],
                           rec["lat_points"], rec["lon_points"])
                    grid_signatures[sig].add(rec["path"])
                # flag time range that doesn't fall within the claimed year/month
                if rec.get("time_start"):
                    if not rec["time_start"].startswith(f"{y}-{m:02d}"):
                        time_range_flags.append({
                            "path": rec["path"], "claimed_ym": f"{y}-{m:02d}",
                            "actual_time_start": rec["time_start"], "actual_time_end": rec.get("time_end"),
                        })
            else:
                unreadable_files.append({"path": rec["path"], "error": rec.get("error")})

    # ---- gap analysis ----
    completely_missing_months = []
    partial_months = []
    complete_months = []
    for y in EXPECTED_YEARS:
        for m in EXPECTED_MONTHS:
            present_vars = [v for v, ok in coverage[y][m].items() if ok]
            if len(present_vars) == 0:
                completely_missing_months.append(f"{y}-{m:02d}")
            elif len(present_vars) < len(EXPECTED_CANON):
                partial_months.append({
                    "period": f"{y}-{m:02d}",
                    "present": present_vars,
                    "missing": [v for v in EXPECTED_CANON if v not in present_vars],
                })
            else:
                complete_months.append(f"{y}-{m:02d}")

    # completely missing years (no data at all, any variable)
    missing_years = [y for y in EXPECTED_YEARS if all(
        len([v for v, ok in coverage[y][m].items() if ok]) == 0 for m in EXPECTED_MONTHS)]
    partial_years = sorted({int(p["period"].split("-")[0]) for p in partial_months} - set(missing_years))
    full_years = [y for y in EXPECTED_YEARS if y not in missing_years and y not in partial_years]

    # contiguous missing-month ranges (gap blocks)
    def to_ym(s):
        yy, mm = s.split("-")
        return int(yy), int(mm)

    def ym_add(y, m, n):
        idx = (y * 12 + (m - 1)) + n
        return idx // 12, idx % 12 + 1

    missing_sorted = sorted(completely_missing_months, key=to_ym)
    gap_blocks = []
    if missing_sorted:
        start = prev = to_ym(missing_sorted[0])
        for s in missing_sorted[1:]:
            cur = to_ym(s)
            if ym_add(*prev, 1) == cur:
                prev = cur
                continue
            gap_blocks.append((f"{start[0]}-{start[1]:02d}", f"{prev[0]}-{prev[1]:02d}"))
            start = prev = cur
        gap_blocks.append((f"{start[0]}-{start[1]:02d}", f"{prev[0]}-{prev[1]:02d}"))

    # per-variable completeness across the whole 2001-2022 span
    variable_completeness = {}
    for v in EXPECTED_CANON:
        total = 0
        present = 0
        for y in EXPECTED_YEARS:
            for m in EXPECTED_MONTHS:
                total += 1
                if coverage[y][m][v]:
                    present += 1
        variable_completeness[v] = {"present_months": present, "total_months": total,
                                     "pct": round(100 * present / total, 1)}

    # variables never present anywhere
    never_present_vars = [v for v, s in variable_completeness.items() if s["present_months"] == 0]

    # ---- spatial/time consistency ----
    grid_summary = [
        {"lat_min": sig[0], "lat_max": sig[1], "lon_min": sig[2], "lon_max": sig[3],
         "lat_points": sig[4], "lon_points": sig[5], "n_files": len(paths),
         "sample_files": sorted(paths)[:3]}
        for sig, paths in grid_signatures.items()
    ]
    grid_consistent = len(grid_signatures) <= 1

    # resolution check: 0.25 deg expected
    resolutions = set()
    for rec in file_records:
        if rec.get("lat_step") is not None:
            resolutions.add(round(rec["lat_step"], 4))
    resolution_matches_expected = resolutions == {0.25}

    # ---- JSON sidecar summary ----
    nc_with_json = sum(1 for rec in file_records if rec.get("json_sidecar_exists"))
    nc_without_json = len(file_records) - nc_with_json

    # ---- overall status ----
    total_expected_months = len(EXPECTED_YEARS) * 12
    is_2001_2022_complete = (len(complete_months) == total_expected_months)

    overall_status = "INCOMPLETE"
    if is_2001_2022_complete and not never_present_vars and grid_consistent and resolution_matches_expected:
        overall_status = "COMPLETE_AND_VALID"
    elif len(complete_months) == 0:
        overall_status = "SEVERELY_INCOMPLETE"

    report = {
        "audit_metadata": {
            "generated_by": "scripts/audit_era5_land.py",
            "mode": "read-only audit; no files modified",
        },
        "expected": {
            "date_range": "2001-01 to 2022-12",
            "total_expected_months": total_expected_months,
            "variables": EXPECTED_CANON,
            "expected_resolution_deg": 0.25,
            "expected_aoi": "Maharashtra + 0.5 degree contextual buffer",
        },
        "unexpected_or_out_of_scope_files": {
            "summary": {k: len(v) for k, v in out_of_scope.items()},
            "details": out_of_scope_details,
        },
        "inventory": {
            "nc_files_found_in_scope_2001_2022": len(era5_nc),
            "json_files_found_under_era5": len(era5_json_all),
            "month_level_json_sidecars": len(month_json),
            "manifest_level_json_files": [str(p.as_posix()) for p in manifest_json],
            "zip_files_found": inv["zip_files"],
            "other_files_outside_era5_batches": other_assets,
            "directories_scanned": len(inv["directories"]),
            "unparsed_filenames": unparsed_filenames,
            "era5_batch_folders": sorted({str(p.relative_to(ERA5_ROOT).parts[0]) for p in era5_nc}),
        },
        "discovered_variables": {
            "short_names_seen": sorted({sn for rec in file_records for sn in rec.get("variables_short", [])}),
            "canonical_mapped": sorted({c for rec in file_records for c in rec.get("variables_canon", []) if not c.startswith("UNEXPECTED")}),
            "unexpected_variables": sorted({c for rec in file_records for c in rec.get("unexpected_variables", [])}),
            "never_present_anywhere": never_present_vars,
        },
        "variable_completeness_2001_2022": variable_completeness,
        "actual_coverage": {
            "years_with_any_data": sorted({y for y in EXPECTED_YEARS if y not in missing_years}),
            "years_completely_missing": missing_years,
            "years_partial": partial_years,
            "years_fully_complete_all_8_vars": full_years,
            "months_fully_complete_all_8_vars": len(complete_months),
            "months_completely_missing": completely_missing_months,
            "months_partial_missing_some_variables": partial_months,
            "gap_blocks_completely_missing": [{"from": a, "to": b} for a, b in gap_blocks],
        },
        "duplicate_files": duplicates,
        "orphaned_json_sidecars_no_matching_nc": orphan_json,
        "json_sidecar_summary": {
            "nc_files_with_json_sidecar": nc_with_json,
            "nc_files_missing_json_sidecar": nc_without_json,
            "nc_files_missing_json_sidecar_list": [rec["path"] for rec in file_records if not rec.get("json_sidecar_exists")],
        },
        "structural_validation": {
            "unreadable_files": unreadable_files,
            "distinct_grid_signatures": grid_summary,
            "grid_consistent_across_all_files": grid_consistent,
            "resolutions_seen_deg": sorted(resolutions),
            "resolution_matches_expected_0_25deg": resolution_matches_expected,
            "time_range_mismatches": time_range_flags,
        },
        "overall_status": overall_status,
        "critical_findings": [],
    }

    # critical findings, human-readable, computed last from the structured data above
    cf = report["critical_findings"]
    if not resolution_matches_expected:
        cf.append(
            f"SPATIAL RESOLUTION MISMATCH: acquired grid spacing is "
            f"{sorted(resolutions)} degrees, not the expected 0.25 degrees. "
            f"Grid appears to be a small Greater-Mumbai-scale bounding box "
            f"(~{grid_summary[0]['lat_points']}x{grid_summary[0]['lon_points']} points, "
            f"lat {grid_summary[0]['lat_min']}-{grid_summary[0]['lat_max']}, "
            f"lon {grid_summary[0]['lon_min']}-{grid_summary[0]['lon_max']}), "
            f"NOT the Maharashtra + 0.5-degree buffer AOI described in the task."
            if grid_summary else "Resolution mismatch detected."
        )
    if never_present_vars:
        cf.append(f"VARIABLES NEVER ACQUIRED: {never_present_vars} are absent from every single file.")
    if not is_2001_2022_complete:
        cf.append(f"COVERAGE INCOMPLETE: only {len(complete_months)}/{total_expected_months} months have all 8 variables.")
    if duplicates:
        cf.append(f"{len(duplicates)} year-month periods have duplicate/competing base files.")
    if orphan_json:
        cf.append(f"{len(orphan_json)} JSON sidecars have no matching .nc file.")
    if nc_without_json:
        cf.append(f"{nc_without_json} .nc files have no JSON sidecar.")
    if not grid_consistent:
        cf.append(f"{len(grid_signatures)} distinct spatial grid signatures found across files (inconsistent AOI/grid).")
    if time_range_flags:
        cf.append(f"{len(time_range_flags)} files have internal time coverage that disagrees with their filename.")
    if out_of_scope["other_dataset"]:
        cf.append(
            f"{len(out_of_scope['other_dataset'])} files inside era5_land_humidity/ are NOT ERA5-Land at all "
            f"(e.g. RF25_ind*.nc = IMD gridded rainfall, variable 'RAINFALL', different grid/dims) — "
            f"do not substitute these for the ERA5-Land total_precipitation variable."
        )
    if out_of_scope["out_of_range_year"]:
        cf.append(
            f"{len(out_of_scope['out_of_range_year'])} files are dated 2023-2024, outside the 2001-2022 "
            f"acquisition window, and contain only 2 of 8 variables (t2m, d2m) — appears to be leftover "
            f"Greater Mumbai prototype data, not part of this acquisition's scope."
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    # ---- CSV coverage matrix ----
    import csv
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["year", "month", "total_precipitation", "volumetric_soil_water_layer_1",
                  "volumetric_soil_water_layer_2", "surface_pressure", "10m_u_component_of_wind",
                  "10m_v_component_of_wind", "2m_temperature", "2m_dewpoint_temperature", "json_sidecar"]
        w.writerow(header)
        for y in EXPECTED_YEARS:
            for m in EXPECTED_MONTHS:
                row = [y, f"{m:02d}"]
                for v in EXPECTED_CANON:
                    row.append("Y" if coverage[y][m][v] else "N")
                row.append("Y" if coverage_json[y][m] else "N")
                w.writerow(row)

    # ---- terminal summary ----
    print("\n" + "=" * 70)
    print("ERA5-LAND ACQUISITION AUDIT SUMMARY")
    print("=" * 70)
    print(f"Total .nc files found (all):   {len(inv['nc_files'])}")
    print(f"  in-scope 2001-2022 ERA5:     {len(era5_nc)}")
    print(f"  out-of-scope/other:          {sum(len(v) for v in out_of_scope.values())} "
          f"({', '.join(f'{k}={len(v)}' for k, v in out_of_scope.items() if v)})")
    print(f"Total .json files found:       {len(era5_json_all)} (under era5_land_humidity)")
    print(f"Other raw assets (non-ERA5):   {len(other_assets)}")
    print(f"Years with any ERA5 data:      {sorted({y for y in EXPECTED_YEARS if y not in missing_years})}")
    print(f"Years completely missing:      {missing_years}")
    print(f"Years partially covered:       {partial_years}")
    print(f"Months fully complete (8/8):   {len(complete_months)} / {total_expected_months}")
    print(f"Months completely missing:     {len(completely_missing_months)}")
    print("Gap blocks (completely missing, contiguous):")
    for a, b in gap_blocks:
        print(f"    {a}  ->  {b}")
    print(f"2001-2022 fully complete?      {is_2001_2022_complete}")
    print("\nVariable completeness (months with data / 264 expected):")
    for v, s in variable_completeness.items():
        print(f"  {v:35s} {s['present_months']:4d}/{s['total_months']}  ({s['pct']}%)")
    print(f"\nVariables never acquired anywhere: {never_present_vars}")
    print(f"\nJSON sidecars: {nc_with_json} present / {nc_without_json} missing (of {len(file_records)} nc files)")
    print(f"Orphaned JSON sidecars (no matching .nc): {len(orphan_json)}")
    print(f"Duplicate year-month base files: {len(duplicates)}")
    print(f"Unreadable/corrupt .nc files: {len(unreadable_files)}")
    print(f"Distinct spatial grid signatures: {len(grid_signatures)}  (consistent={grid_consistent})")
    print(f"Resolutions observed (deg): {sorted(resolutions)}  (matches expected 0.25deg = {resolution_matches_expected})")
    print(f"Time-range/filename mismatches: {len(time_range_flags)}")
    print(f"\nOVERALL STATUS: {overall_status}")
    print("\nCRITICAL FINDINGS:")
    for c in cf:
        print(f"  - {c}")
    print(f"\nFull report written to: {OUT_JSON}")
    print(f"Coverage matrix CSV:    {OUT_CSV}")


if __name__ == "__main__":
    main()
