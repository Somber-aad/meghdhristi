"""Processes the real IMD RF25 0.25x0.25deg gridded daily rainfall NetCDF
(data/raw/era5_land_humidity/RF25_ind2024_rfp25.nc) into a single daily
AOI-level rainfall time series for Greater Mumbai.

This is IMD's "High Spatial Resolution (0.25x0.25 degree) Long Period
Daily Gridded Rainfall Data Set over India" (Pai et al. 2014) — the
MVP's primary rainfall source, and the variable the flood-risk pathway
actually depends on. Never conflated with humidity (ERA5-Land, derived
from temperature/dewpoint) or temperature (IMD MaxT).

Native resolution: 0.25deg (135x129 grid, 6.5-38.5N x 66.5-100.0E),
independently verified (byte/dimension arithmetic + official IMD
product page cross-check) before this pipeline was written. At this
resolution a 0.25deg cell (~27km) is comparable in size to the Greater
Mumbai AOI (~22km across) rather than far coarser (unlike IMD MaxT's
1deg cell), so — like ERA5-Land — this pipeline blends the multiple
native cells that overlap the AOI via an overlap-area-weighted mean
(preparation.netcdf_clip), rather than selecting one single dominant
cell. No finer grid is invented and no interpolation/downscaling is
performed.

The source NetCDF declares its own missing-value sentinel (-999.0) via
both `missing_value` and `_FillValue` variable attributes; xarray
decodes these to NaN automatically on open. Unlike ERA5-Land's ocean
mask (which legitimately varies in coverage and is renormalized per
timestep), a missing rainfall value at an AOI-overlapping cell would be
a genuine data-quality problem for this MVP's primary rainfall source,
so this pipeline blocks (writes nothing) if any AOI-overlapping cell
has any missing day, rather than silently renormalizing around it.
"""
from pathlib import Path

import pandas as pd
import xarray as xr

from ingestion.metadata import write_metadata
from preparation.boundary import load_boundary
from preparation.netcdf_clip import aoi_weighted_mean, cell_overlap_weights, cell_validity

RAW_DIR = Path("data/raw/era5_land_humidity")
RAW_PATH = RAW_DIR / "RF25_ind2024_rfp25.nc"
BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/timeseries")

# Discovery glob for yearly RF25 files, mirroring
# prepare_era5_land_humidity.RAW_FILENAME_GLOB. As there, filenames only
# LOCATE candidates — each file's actual period comes from its own TIME
# coordinate, never from its name (unlike IMD MaxT's headerless .GRD,
# which has no embedded dates at all).
RAW_FILENAME_GLOB = "RF25_ind*_rfp25.nc"

NATIVE_GRID_RESOLUTION_DEG = 0.25
DATA_VAR = "RAINFALL"
LAT_NAME, LON_NAME = "LATITUDE", "LONGITUDE"
VARIABLE = "rainfall"
UNIT = "mm"
MISSING_VALUE = -999.0

SOURCE_URL = "https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html"


def _load_year_series(raw_path: Path, boundary_path: Path) -> dict:
    """Validates and AOI-aggregates one yearly RF25 NetCDF. Returns either
    `{"status": "ok", "series": ..., "weights": ..., "validity": ...}` or a
    `pending`/`blocked` status dict. Extracted so `run()` (single year) and
    `run_multi_year()` share ONE implementation of the spatial methodology
    — unchanged from the original single-year `run()`.
    """
    if not raw_path.exists():
        return {"status": "pending", "reason": f"raw input not found: {raw_path}"}
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    ds = xr.open_dataset(raw_path)
    try:
        if DATA_VAR not in ds.data_vars:
            return {"status": "blocked", "reason": f"expected variable '{DATA_VAR}' not found in dataset"}
        units = ds[DATA_VAR].attrs.get("units")
        if units != UNIT:
            return {"status": "blocked", "reason": f"unexpected units for {DATA_VAR}: {units!r} (expected {UNIT!r})"}

        times = ds["TIME"].values
        if len(times) != len(set(times)):
            return {"status": "blocked", "reason": "duplicate timestamps in TIME"}

        lat, lon = ds[LAT_NAME].values, ds[LON_NAME].values
        if not ((-90 <= lat) & (lat <= 90)).all() or not ((-180 <= lon) & (lon <= 180)).all():
            return {"status": "blocked", "reason": "out-of-range latitude/longitude coordinates"}

        boundary = load_boundary(boundary_path)
        aoi_polygon = boundary.union_all()

        weights = cell_overlap_weights(lat, lon, aoi_polygon, NATIVE_GRID_RESOLUTION_DEG, NATIVE_GRID_RESOLUTION_DEG)
        if not weights:
            return {"status": "blocked", "reason": "no IMD RF25 grid cell overlaps the Greater Mumbai AOI"}

        validity = cell_validity(ds[DATA_VAR], weights, lat_name=LAT_NAME, lon_name=LON_NAME)
        incomplete = {cell: v for cell, v in validity.items() if v < 1.0}
        if incomplete:
            return {
                "status": "blocked",
                "reason": f"missing rainfall value(s) at AOI-overlapping cell(s) before aggregation "
                          f"(fraction of days with data): {incomplete}",
            }

        daily_mm = aoi_weighted_mean(ds[DATA_VAR], weights, lat_name=LAT_NAME, lon_name=LON_NAME)
        daily_mm.name = VARIABLE
    finally:
        ds.close()

    if daily_mm.isna().any():
        return {"status": "blocked", "reason": "derived rainfall series contains NaN after aggregation"}
    if (daily_mm < 0).any():
        return {"status": "blocked", "reason": "derived rainfall series contains negative value(s) — not physically valid"}

    dupes = daily_mm.index[daily_mm.index.duplicated()]
    if len(dupes) > 0:
        return {"status": "blocked", "reason": f"duplicate dates in aggregated rainfall series: {list(dupes[:3])}"}

    expected = pd.date_range(daily_mm.index.min(), daily_mm.index.max(), freq="D")
    if len(daily_mm) != len(expected):
        return {
            "status": "blocked",
            "reason": f"gap(s) in daily rainfall series: {len(daily_mm)} days present, "
                      f"{len(expected)} expected from {daily_mm.index.min().date()} to {daily_mm.index.max().date()}",
        }

    return {"status": "ok", "series": daily_mm, "weights": weights, "validity": validity}


def discover_raw_files(raw_dir: Path = RAW_DIR) -> list:
    """Every candidate yearly RF25 NetCDF currently on disk. Sorted by
    filename for stable output only — real chronological ordering is
    redone in `run_multi_year()` from each file's own TIME coordinate.
    """
    if not raw_dir.exists():
        return []
    return sorted(raw_dir.glob(RAW_FILENAME_GLOB))


def run(raw_path: Path = RAW_PATH, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR) -> dict:
    loaded = _load_year_series(raw_path, boundary_path)
    if loaded["status"] != "ok":
        return loaded

    daily_mm = loaded["series"]
    weights = loaded["weights"]
    validity = loaded["validity"]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{VARIABLE}.csv"
    _write_series_csv(daily_mm, out_path)

    meta_path = Path(str(out_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": VARIABLE,
        "variable": VARIABLE,
        "variable_note": (
            "Daily accumulated rainfall (IMD RF25 gridded product) — the MVP's primary "
            "rainfall source and intended primary ML forecasting target. Not mm/hour, "
            "not humidity, not derived from ERA5-Land."
        ),
        "unit_of_measure": UNIT,
        "source": "India Meteorological Department (IMD), Pune",
        "dataset": "High Spatial Resolution (0.25x0.25 degree) Long Period (1901-2024) Daily Gridded Rainfall Data Set over India (Pai et al. 2014)",
        "provenance_url": SOURCE_URL,
        "raw_input_path": str(raw_path),
        "raw_source_filename": raw_path.name,
        "native_spatial_resolution_deg": NATIVE_GRID_RESOLUTION_DEG,
        "temporal_resolution": "daily",
        "aoi_clip_method": (
            "overlap-area-weighted mean of native IMD RF25 0.25deg grid cells intersecting "
            "the Greater Mumbai boundary (preparation.netcdf_clip) — same blending approach "
            "used for ERA5-Land humidity/temperature; unlike IMD MaxT's single-cell selection, "
            "since 0.25deg cells are comparable in scale to the AOI rather than far coarser"
        ),
        "aoi_cells_considered": {
            f"{lat_v},{lon_v}": {
                "geometric_overlap_fraction": round(w, 4),
                "fraction_of_days_with_data": round(validity[(lat_v, lon_v)], 4),
            }
            for (lat_v, lon_v), w in weights.items()
        },
        "missing_value_handling": (
            f"source file declares missing_value/_FillValue={MISSING_VALUE} as NetCDF variable "
            "attributes; xarray decodes these to NaN automatically on open. Run is blocked "
            "(nothing written) if any AOI-overlapping cell has any missing day before aggregation."
        ),
        "transformations": [
            "opened RF25 NetCDF (RAINFALL variable, TIME/LATITUDE/LONGITUDE dims) via xarray",
            "verified units='mm', no duplicate/out-of-range coordinates",
            "identified native 0.25deg grid cells overlapping the Greater Mumbai AOI",
            "verified all overlapping cells have complete (no-missing-day) 2024 data",
            "computed overlap-area-weighted daily mean across those cells",
            "no unit conversion (source already mm), no interpolation, no downscaling",
        ],
        "boundary_path": str(boundary_path),
        "n_days": len(daily_mm),
        "date_range": [str(daily_mm.index.min().date()), str(daily_mm.index.max().date())],
    })

    return {
        "status": "prepared",
        "output": str(out_path),
        "metadata_path": str(meta_path),
        "n_days": len(daily_mm),
        "date_range": [str(daily_mm.index.min().date()), str(daily_mm.index.max().date())],
        "aoi_cells_used": len(weights),
    }


def run_multi_year(raw_paths: list = None, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR,
                    raw_dir: Path = RAW_DIR) -> dict:
    """Combines multiple yearly RF25 files into one continuous daily
    series, mirroring `prepare_era5_land_humidity.run_multi_month()`.

    Each year is validated and AOI-aggregated independently via the shared
    `_load_year_series()` (identical spatial methodology to `run()`), then
    ordered by each file's OWN first timestamp (never by filename), and
    the combined series is checked for duplicate dates, absent calendar
    years, and day-level gaps across year boundaries. Requires every year
    to resolve to the same set of AOI cells, since a differing cell set
    would silently change what the series represents.
    """
    raw_paths = list(raw_paths) if raw_paths else discover_raw_files(raw_dir)
    if not raw_paths:
        return {
            "status": "pending",
            "reason": f"no IMD RF25 raw files matching {RAW_FILENAME_GLOB!r} found in {raw_dir}",
        }
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    per_year = []
    for raw_path in raw_paths:
        raw_path = Path(raw_path)
        loaded = _load_year_series(raw_path, boundary_path)
        if loaded["status"] != "ok":
            return {**loaded, "reason": f"{raw_path.name}: {loaded.get('reason', '')}"}
        per_year.append((raw_path, loaded))

    # Order by each file's own verified first timestamp, not its filename.
    per_year.sort(key=lambda item: item[1]["series"].index.min())

    first_cells = set(per_year[0][1]["weights"].keys())
    for raw_path, loaded in per_year[1:]:
        if set(loaded["weights"].keys()) != first_cells:
            return {
                "status": "blocked",
                "reason": f"{raw_path.name}: AOI-overlapping grid cells differ from "
                          f"{per_year[0][0].name} — years are not on a consistent grid",
            }

    series = pd.concat([loaded["series"] for _, loaded in per_year]).sort_index()

    dupes = series.index[series.index.duplicated()]
    if len(dupes) > 0:
        return {
            "status": "blocked",
            "reason": f"duplicate dates across combined years (e.g. {list(dupes[:3])}) — "
                      "years overlap, refusing to silently pick one",
        }

    covered_years = sorted({int(y) for y in series.index.year.unique()})
    absent = [y for y in range(covered_years[0], covered_years[-1] + 1) if y not in set(covered_years)]
    if absent:
        return {
            "status": "blocked",
            "reason": f"missing calendar year(s) within the acquired span {covered_years[0]}.."
                      f"{covered_years[-1]}: {absent} — not fabricated or interpolated; acquire and re-run",
            "years_covered": covered_years,
            "years_missing": absent,
        }

    expected = pd.date_range(series.index.min(), series.index.max(), freq="D")
    if len(series) != len(expected):
        return {
            "status": "blocked",
            "reason": f"gap(s) in combined daily series: {len(series)} days present, {len(expected)} "
                      f"expected from {series.index.min().date()} to {series.index.max().date()} "
                      "(all calendar years present, so this is a within-year gap)",
        }

    weights = per_year[0][1]["weights"]
    validity = per_year[0][1]["validity"]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{VARIABLE}.csv"
    _write_series_csv(series, out_path)

    meta_path = Path(str(out_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": VARIABLE,
        "variable": VARIABLE,
        "variable_note": (
            "Daily accumulated rainfall (IMD RF25 gridded product) — the MVP's primary "
            "rainfall source and intended primary ML forecasting target. Not mm/hour, "
            "not humidity, not derived from ERA5-Land."
        ),
        "unit_of_measure": UNIT,
        "source": "India Meteorological Department (IMD), Pune",
        "dataset": "High Spatial Resolution (0.25x0.25 degree) Long Period Daily Gridded Rainfall Data Set over India (Pai et al. 2014)",
        "provenance_url": SOURCE_URL,
        "raw_input_paths": [str(p) for p, _ in per_year],
        "source_years": covered_years,
        "n_source_years": len(covered_years),
        "native_spatial_resolution_deg": NATIVE_GRID_RESOLUTION_DEG,
        "temporal_resolution": "daily",
        "aoi_clip_method": (
            "overlap-area-weighted mean of native IMD RF25 0.25deg grid cells intersecting "
            "the Greater Mumbai boundary (preparation.netcdf_clip) — identical to the "
            "single-year path; verified to resolve to the same cell set in every year combined"
        ),
        "aoi_cells_considered": {
            f"{lat_v},{lon_v}": {
                "geometric_overlap_fraction": round(w, 4),
                "fraction_of_days_with_data": round(validity[(lat_v, lon_v)], 4),
            }
            for (lat_v, lon_v), w in weights.items()
        },
        "missing_value_handling": (
            f"source file declares missing_value/_FillValue={MISSING_VALUE} as NetCDF variable "
            "attributes; xarray decodes these to NaN automatically on open. Run is blocked "
            "(nothing written) if any AOI-overlapping cell has any missing day in any year."
        ),
        "combined_years_verification": (
            f"{len(per_year)} file(s) discovered, ordered by each file's own verified first "
            "timestamp (not filename), concatenated, and checked for duplicate dates, absent "
            "calendar years, a consistent AOI cell set, and day-level gaps across year "
            "boundaries — none found"
        ),
        "transformations": [
            "opened each RF25 NetCDF (RAINFALL variable, TIME/LATITUDE/LONGITUDE dims) via xarray",
            "verified units='mm', no duplicate/out-of-range coordinates, per year",
            "identified native 0.25deg grid cells overlapping the Greater Mumbai AOI",
            "verified all overlapping cells have complete (no-missing-day) data in every year",
            "computed overlap-area-weighted daily mean across those cells",
            "concatenated years chronologically; verified no duplicate/absent/gapped dates",
            "no unit conversion (source already mm), no interpolation, no downscaling",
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
        "source_years": covered_years,
        "aoi_cells_used": len(weights),
    }


def _write_series_csv(series: pd.Series, path: Path) -> None:
    pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()}).to_csv(path, index=False)


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
