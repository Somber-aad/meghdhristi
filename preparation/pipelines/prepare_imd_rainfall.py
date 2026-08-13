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

RAW_PATH = Path("data/raw/era5_land_humidity/RF25_ind2024_rfp25.nc")
BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/timeseries")

NATIVE_GRID_RESOLUTION_DEG = 0.25
DATA_VAR = "RAINFALL"
LAT_NAME, LON_NAME = "LATITUDE", "LONGITUDE"
VARIABLE = "rainfall"
UNIT = "mm"
MISSING_VALUE = -999.0

SOURCE_URL = "https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html"


def run(raw_path: Path = RAW_PATH, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR) -> dict:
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


def _write_series_csv(series: pd.Series, path: Path) -> None:
    pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()}).to_csv(path, index=False)


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
