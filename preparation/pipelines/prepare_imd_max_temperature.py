"""Processes the real IMD gridded daily MAXIMUM temperature (.GRD)
binary into a single daily AOI-representative time series for Greater
Mumbai.

This is explicitly MAXIMUM temperature (IMD's "Yearly Gridded Maximum
Temperature (1.0 x 1.0)" product) — never described as mean/average
temperature, and never conflated with ERA5-Land's 2m temperature
(kept fully separate and untouched at data/processed/timeseries/
temperature.csv). IMD MaxT is the MVP's primary temperature source;
ERA5-Land 2m temperature remains a secondary/reanalysis reference —
see docs/DATA_SOURCES.md.

Native resolution: 1.0deg (31x31 grid, 7.5-37.5N x 67.5-97.5E),
verified against IMD's official product page. The Greater Mumbai AOI
(~22km across) is far smaller than one 1deg (~111km) cell, so this
pipeline selects the SINGLE native grid cell with the greatest overlap
with the AOI polygon (reusing preparation.netcdf_clip.
cell_overlap_weights, the same overlap-based selection logic used for
ERA5-Land, just without blending multiple cells) rather than
interpolating or downscaling — that would fabricate spatial detail the
native 1deg data doesn't have. The selected cell covers a much larger
area than Mumbai itself; that is recorded explicitly in the output
metadata, not hidden.
"""
import calendar
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ingestion.metadata import write_metadata
from preparation.boundary import load_boundary
from preparation.imd_grd import read_grd
from preparation.netcdf_clip import cell_overlap_weights

RAW_DIR = Path("data/raw/era5_land_humidity")
RAW_PATH = RAW_DIR / "Maxtemp_MaxT_2024.GRD"
BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/timeseries")

YEAR = 2024
N_DAYS = 366  # 2024 is a leap year — verified from file size (see docs/DATA_SOURCES.md)
N_LAT, N_LON = 31, 31

# Discovery glob for yearly .GRD files, mirroring
# prepare_era5_land_humidity.RAW_FILENAME_GLOB. IMPORTANT ASYMMETRY: a
# NetCDF carries its own timestamps, so that pipeline never trusts a
# filename for a file's period. A .GRD is a headerless binary with NO
# embedded dates at all (see preparation/imd_grd.py), so for THIS source
# the year genuinely cannot be read from content — the filename is the
# only available claim. It is not blindly trusted: the filename-implied
# year determines an expected byte size (365 vs 366 days), and read_grd()
# refuses the file outright if the actual size disagrees. That catches a
# leap/non-leap mislabel, but cannot distinguish e.g. 2022 from 2023.
# This limitation is recorded in each run's output metadata rather than
# papered over.
RAW_FILENAME_GLOB = "Maxtemp_MaxT_*.GRD"
_YEAR_IN_FILENAME = re.compile(r"Maxtemp_MaxT_(\d{4})\.GRD$", re.IGNORECASE)


def days_in_year(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def discover_raw_files(raw_dir: Path = RAW_DIR) -> list:
    """Every candidate yearly IMD MaxT .GRD currently on disk, sorted by
    filename purely for stable output (chronological ordering is redone
    in `run_multi_year()` from each file's parsed year).
    """
    if not raw_dir.exists():
        return []
    return sorted(raw_dir.glob(RAW_FILENAME_GLOB))


def year_from_filename(raw_path: Path):
    """The year a .GRD filename claims, or None if it doesn't match the
    convention. See RAW_FILENAME_GLOB's note on why content cannot supply
    this for a headerless binary.
    """
    match = _YEAR_IN_FILENAME.search(Path(raw_path).name)
    return int(match.group(1)) if match else None
LAT_START, LAT_STEP = 7.5, 1.0   # ascending: 7.5N .. 37.5N
LON_START, LON_STEP = 67.5, 1.0  # ascending: 67.5E .. 97.5E
MISSING_VALUE = 99.9
DTYPE = "<f4"
VARIABLE = "maximum_temperature"
UNIT = "degC"

SOURCE_URL = "https://www.imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html"


def _load_year_series(raw_path: Path, year: int, n_days: int, boundary_path: Path) -> dict:
    """Validates and AOI-reduces one yearly .GRD. Returns either
    `{"status": "ok", "series": ..., "weights": ..., "cell": (lat, lon)}`
    or a `pending`/`blocked` status dict. Extracted so `run()` (single
    year) and `run_multi_year()` share ONE implementation of the
    spatial/selection methodology — it is unchanged from the original
    single-year `run()`, just parameterized by year.
    """
    if not raw_path.exists():
        return {"status": "pending", "reason": f"raw input not found: {raw_path}"}
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    expected_bytes = n_days * N_LAT * N_LON * np.dtype(DTYPE).itemsize
    actual_bytes = raw_path.stat().st_size
    if actual_bytes != expected_bytes:
        return {
            "status": "blocked",
            "reason": f"{raw_path.name}: size {actual_bytes} bytes does not match the verified "
                      f"{n_days}-day {N_LAT}x{N_LON} layout ({expected_bytes} bytes expected)",
        }

    arr = read_grd(raw_path, n_days, N_LAT, N_LON, MISSING_VALUE, DTYPE)

    lats = LAT_START + LAT_STEP * np.arange(N_LAT)
    lons = LON_START + LON_STEP * np.arange(N_LON)

    boundary = load_boundary(boundary_path)
    aoi_polygon = boundary.union_all()
    weights = cell_overlap_weights(lats, lons, aoi_polygon, LAT_STEP, LON_STEP)
    if not weights:
        return {"status": "blocked", "reason": "no IMD grid cell overlaps the Greater Mumbai AOI"}

    best_lat, best_lon = max(weights, key=weights.get)
    lat_idx = int(round((best_lat - LAT_START) / LAT_STEP))
    lon_idx = int(round((best_lon - LON_START) / LON_STEP))

    cell_series = arr[:, lat_idx, lon_idx]
    dates = pd.date_range(f"{year}-01-01", periods=n_days, freq="D")
    series = pd.Series(cell_series, index=dates, name=VARIABLE)

    missing_dates = series.index[series.isna()]
    if len(missing_dates) > 0:
        return {
            "status": "blocked",
            "reason": f"{len(missing_dates)} missing day(s) at the selected Greater Mumbai cell "
                      f"({best_lat}N, {best_lon}E) — not fabricated/filled, e.g. "
                      f"{[str(d.date()) for d in missing_dates[:5]]}",
        }

    return {"status": "ok", "series": series, "weights": weights, "cell": (best_lat, best_lon)}


def run(raw_path: Path = RAW_PATH, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR) -> dict:
    loaded = _load_year_series(raw_path, YEAR, N_DAYS, boundary_path)
    if loaded["status"] != "ok":
        return loaded

    series = loaded["series"]
    weights = loaded["weights"]
    best_lat, best_lon = loaded["cell"]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{VARIABLE}.csv"
    pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()}).to_csv(out_path, index=False)

    meta_path = Path(str(out_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": VARIABLE,
        "variable": VARIABLE,
        "variable_note": (
            "Daily MAXIMUM temperature (IMD MaxT) — NOT mean/average temperature, "
            "and NOT the same series as ERA5-Land 2m temperature "
            "(data/processed/timeseries/temperature.csv, kept separate/unmodified). "
            "IMD MaxT is the MVP's primary temperature source; ERA5-Land is a "
            "secondary/reanalysis reference."
        ),
        "unit_of_measure": UNIT,
        "source": "India Meteorological Department (IMD), Pune",
        "dataset": "Yearly Gridded Maximum Temperature (1.0 x 1.0) data Binary File",
        "provenance_url": SOURCE_URL,
        "raw_input_path": str(raw_path),
        "raw_source_filename": raw_path.name,
        "year": YEAR,
        "native_spatial_resolution_deg": LAT_STEP,
        "temporal_resolution": "daily",
        "grid_shape": [N_LAT, N_LON],
        "grid_bounds": {
            "lat_start": LAT_START, "lat_end": LAT_START + LAT_STEP * (N_LAT - 1),
            "lon_start": LON_START, "lon_end": LON_START + LON_STEP * (N_LON - 1),
        },
        "selected_grid_cell": {
            "lat": best_lat, "lon": best_lon,
            "aoi_overlap_fraction_of_cell": round(weights[(best_lat, best_lon)], 4),
            "note": "the AOI covers only a small fraction of this 1deg cell's area — the "
                    "value represents a much broader region than Mumbai city itself",
        },
        "selection_method": (
            "single native grid cell with greatest overlap with the Greater Mumbai AOI "
            "polygon (preparation.netcdf_clip.cell_overlap_weights) — no interpolation, "
            "no blending across cells, no downscaling to a finer grid"
        ),
        "missing_value_handling": (
            f"source sentinel {MISSING_VALUE} (IMD's documented UNDEF) converted to NaN on "
            "read; the run is blocked (nothing written) if the selected cell has any missing day"
        ),
        "transformations": [
            f"parsed .GRD as {N_DAYS} sequential {N_LAT}x{N_LON} little-endian float32 blocks "
            "(Fortran direct-access, no header/record markers)",
            f"converted missing sentinel {MISSING_VALUE} to NaN",
            "selected the single grid cell with greatest overlap with the Greater Mumbai AOI",
            "no spatial interpolation, no downscaling, no unit conversion (source already degC)",
        ],
        "boundary_path": str(boundary_path),
        "n_days": len(series),
        "date_range": [str(series.index.min().date()), str(series.index.max().date())],
    })

    return {
        "status": "prepared",
        "output": str(out_path),
        "metadata_path": str(meta_path),
        "n_days": len(series),
        "date_range": [str(series.index.min().date()), str(series.index.max().date())],
        "selected_grid_cell": {"lat": best_lat, "lon": best_lon},
    }


def run_multi_year(raw_paths: list = None, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR,
                    raw_dir: Path = RAW_DIR) -> dict:
    """Combines multiple yearly IMD MaxT .GRD files into one continuous
    daily series, mirroring `prepare_era5_land_humidity.run_multi_month()`.

    Each year is validated and AOI-reduced independently via the shared
    `_load_year_series()` (identical spatial methodology to `run()`), then
    ordered chronologically and checked for duplicate dates, absent
    calendar years, and day-level gaps across year boundaries — any of
    which blocks the whole run rather than writing a spliced series.
    Requires every year to resolve to the SAME AOI cell, since a
    different cell would silently change what the series represents.
    """
    raw_paths = list(raw_paths) if raw_paths else discover_raw_files(raw_dir)
    if not raw_paths:
        return {
            "status": "pending",
            "reason": f"no IMD MaxT raw files matching {RAW_FILENAME_GLOB!r} found in {raw_dir}",
        }
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    per_year = []
    for raw_path in raw_paths:
        raw_path = Path(raw_path)
        year = year_from_filename(raw_path)
        if year is None:
            return {
                "status": "blocked",
                "reason": f"{raw_path.name}: filename does not match the "
                          f"{RAW_FILENAME_GLOB!r} convention, so its year cannot be determined "
                          "(a .GRD carries no embedded dates — see this module's RAW_FILENAME_GLOB note)",
            }
        loaded = _load_year_series(raw_path, year, days_in_year(year), boundary_path)
        if loaded["status"] != "ok":
            return {**loaded, "reason": f"{raw_path.name}: {loaded.get('reason', '')}"}
        per_year.append((raw_path, year, loaded))

    per_year.sort(key=lambda item: item[1])

    years = [year for _, year, _ in per_year]
    if len(set(years)) != len(years):
        return {"status": "blocked", "reason": f"duplicate year(s) among raw files: {years}"}

    absent = [y for y in range(years[0], years[-1] + 1) if y not in set(years)]
    if absent:
        return {
            "status": "blocked",
            "reason": f"missing calendar year(s) within the acquired span {years[0]}..{years[-1]}: "
                      f"{absent} — not fabricated or interpolated; acquire and re-run",
            "years_covered": years,
            "years_missing": absent,
        }

    first_cell = per_year[0][2]["cell"]
    for raw_path, year, loaded in per_year[1:]:
        if loaded["cell"] != first_cell:
            return {
                "status": "blocked",
                "reason": f"{raw_path.name}: selected AOI cell {loaded['cell']} differs from "
                          f"{per_year[0][0].name}'s {first_cell} — years are not on a consistent grid",
            }

    series = pd.concat([loaded["series"] for _, _, loaded in per_year]).sort_index()

    dupes = series.index[series.index.duplicated()]
    if len(dupes) > 0:
        return {"status": "blocked", "reason": f"duplicate dates across combined years: {list(dupes[:3])}"}

    expected = pd.date_range(series.index.min(), series.index.max(), freq="D")
    if len(series) != len(expected):
        return {
            "status": "blocked",
            "reason": f"gap(s) in combined daily series: {len(series)} days present, {len(expected)} "
                      f"expected from {series.index.min().date()} to {series.index.max().date()}",
        }

    weights = per_year[0][2]["weights"]
    best_lat, best_lon = first_cell

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{VARIABLE}.csv"
    pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()}).to_csv(out_path, index=False)

    meta_path = Path(str(out_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": VARIABLE,
        "variable": VARIABLE,
        "variable_note": (
            "Daily MAXIMUM temperature (IMD MaxT) — NOT mean/average temperature, "
            "and NOT the same series as ERA5-Land 2m temperature "
            "(data/processed/timeseries/temperature.csv, kept separate/unmodified). "
            "IMD MaxT is the MVP's primary temperature source; ERA5-Land is a "
            "secondary/reanalysis reference."
        ),
        "unit_of_measure": UNIT,
        "source": "India Meteorological Department (IMD), Pune",
        "dataset": "Yearly Gridded Maximum Temperature (1.0 x 1.0) data Binary File",
        "provenance_url": SOURCE_URL,
        "raw_input_paths": [str(p) for p, _, _ in per_year],
        "source_years": years,
        "n_source_years": len(years),
        "year_provenance_note": (
            "Each file's year is taken from its FILENAME, not its content: a .GRD is a "
            "headerless binary with no embedded dates. The claim is cross-checked against "
            "file size (365 vs 366 days x 31 x 31 x 4 bytes), which would catch a leap/"
            "non-leap mislabel but cannot distinguish two same-length years. This is a real "
            "limitation of the source format, recorded rather than hidden — it differs from "
            "the ERA5-Land/RF25 NetCDF pipelines, which verify periods from file content."
        ),
        "native_spatial_resolution_deg": LAT_STEP,
        "temporal_resolution": "daily",
        "grid_shape": [N_LAT, N_LON],
        "grid_bounds": {
            "lat_start": LAT_START, "lat_end": LAT_START + LAT_STEP * (N_LAT - 1),
            "lon_start": LON_START, "lon_end": LON_START + LON_STEP * (N_LON - 1),
        },
        "selected_grid_cell": {
            "lat": best_lat, "lon": best_lon,
            "aoi_overlap_fraction_of_cell": round(weights[(best_lat, best_lon)], 4),
            "note": "the AOI covers only a small fraction of this 1deg cell's area — the "
                    "value represents a much broader region than Mumbai city itself",
        },
        "selection_method": (
            "single native grid cell with greatest overlap with the Greater Mumbai AOI "
            "polygon (preparation.netcdf_clip.cell_overlap_weights) — no interpolation, "
            "no blending across cells, no downscaling to a finer grid. Identical to the "
            "single-year path; verified to resolve to the same cell in every year combined."
        ),
        "missing_value_handling": (
            f"source sentinel {MISSING_VALUE} (IMD's documented UNDEF) converted to NaN on "
            "read; the run is blocked (nothing written) if the selected cell has any missing day"
        ),
        "combined_years_verification": (
            f"{len(per_year)} file(s) discovered, ordered chronologically, concatenated, and "
            "checked for duplicate dates, absent calendar years, a consistent AOI cell, and "
            "day-level gaps across year boundaries — none found"
        ),
        "transformations": [
            f"parsed each .GRD as sequential {N_LAT}x{N_LON} little-endian float32 daily blocks "
            "(Fortran direct-access, no header/record markers), 365 or 366 per year",
            f"converted missing sentinel {MISSING_VALUE} to NaN",
            "selected the single grid cell with greatest overlap with the Greater Mumbai AOI",
            "concatenated years chronologically; verified no duplicate/absent/gapped dates",
            "no spatial interpolation, no downscaling, no unit conversion (source already degC)",
        ],
        "boundary_path": str(boundary_path),
        "n_days": len(series),
        "date_range": [str(series.index.min().date()), str(series.index.max().date())],
    })

    return {
        "status": "prepared",
        "output": str(out_path),
        "metadata_path": str(meta_path),
        "n_days": len(series),
        "date_range": [str(series.index.min().date()), str(series.index.max().date())],
        "source_years": years,
        "selected_grid_cell": {"lat": best_lat, "lon": best_lon},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
