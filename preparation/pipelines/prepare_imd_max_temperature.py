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
from pathlib import Path

import numpy as np
import pandas as pd

from ingestion.metadata import write_metadata
from preparation.boundary import load_boundary
from preparation.imd_grd import read_grd
from preparation.netcdf_clip import cell_overlap_weights

RAW_PATH = Path("data/raw/era5_land_humidity/Maxtemp_MaxT_2024.GRD")
BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/timeseries")

YEAR = 2024
N_DAYS = 366  # 2024 is a leap year — verified from file size (see docs/DATA_SOURCES.md)
N_LAT, N_LON = 31, 31
LAT_START, LAT_STEP = 7.5, 1.0   # ascending: 7.5N .. 37.5N
LON_START, LON_STEP = 67.5, 1.0  # ascending: 67.5E .. 97.5E
MISSING_VALUE = 99.9
DTYPE = "<f4"
VARIABLE = "maximum_temperature"
UNIT = "degC"

SOURCE_URL = "https://www.imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html"


def run(raw_path: Path = RAW_PATH, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR) -> dict:
    if not raw_path.exists():
        return {"status": "pending", "reason": f"raw input not found: {raw_path}"}
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    expected_bytes = N_DAYS * N_LAT * N_LON * np.dtype(DTYPE).itemsize
    actual_bytes = raw_path.stat().st_size
    if actual_bytes != expected_bytes:
        return {
            "status": "blocked",
            "reason": f"{raw_path.name}: size {actual_bytes} bytes does not match the verified "
                      f"{N_DAYS}-day {N_LAT}x{N_LON} layout ({expected_bytes} bytes expected)",
        }

    arr = read_grd(raw_path, N_DAYS, N_LAT, N_LON, MISSING_VALUE, DTYPE)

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
    dates = pd.date_range(f"{YEAR}-01-01", periods=N_DAYS, freq="D")
    series = pd.Series(cell_series, index=dates, name=VARIABLE)

    missing_dates = series.index[series.isna()]
    if len(missing_dates) > 0:
        return {
            "status": "blocked",
            "reason": f"{len(missing_dates)} missing day(s) at the selected Greater Mumbai cell "
                      f"({best_lat}N, {best_lon}E) — not fabricated/filled, e.g. "
                      f"{[str(d.date()) for d in missing_dates[:5]]}",
        }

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


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
