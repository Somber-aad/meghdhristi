"""Orchestrates Greater Mumbai DEM preparation: raw SRTM GL1 -> AOI-clipped, validated GeoTIFF.

The raw file already covers only the Greater Mumbai bounding box (the
OpenTopography request itself is bbox-scoped — see
config/data_sources/opentopography_dem.yaml), so this pipeline's clip step
tightens that rectangular extent down to the actual dissolved AOI polygon,
via the existing generic preparation.raster_clip.clip_raster (unchanged,
reused as-is). No resampling, no CRS change, no invented values — native
30m resolution and EPSG:4326 are preserved throughout.
"""
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

from ingestion.metadata import write_metadata
from preparation.metadata import build_processed_record
from preparation.raster_clip import clip_raster

RAW_PATH = Path("data/raw/opentopography_dem/greater_mumbai_srtm_gl1.tif")
AOI_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/elevation")


def _validate_raster(path: Path) -> dict:
    with rasterio.open(path) as src:
        if src.count < 1:
            raise ValueError(f"{path} has no raster bands")
        arr = src.read(1)
        nodata = src.nodata
        data_mask = arr != nodata if nodata is not None else np.ones_like(arr, dtype=bool)
        data_values = arr[data_mask]

        if data_values.size == 0:
            raise ValueError(f"{path} has no valid (non-nodata) pixels")
        if not np.isfinite(data_values).all():
            raise ValueError(f"{path} contains non-finite values outside nodata")
        # Physically plausible bound for Greater Mumbai (near sea level to
        # the highest local hill, generously bracketed) - catches gross
        # corruption without pretending to be a general elevation range.
        if data_values.min() < -100 or data_values.max() > 1000:
            raise ValueError(
                f"{path} elevation values out of plausible Mumbai range: "
                f"[{data_values.min()}, {data_values.max()}]"
            )

        return {
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "bounds": list(src.bounds),
            "resolution": list(src.res),
            "nodata": nodata,
            "dtype": src.dtypes[0],
            "band_count": src.count,
            "valid_pixel_count": int(data_values.size),
            "total_pixel_count": int(arr.size),
            "elevation_min_m": float(data_values.min()),
            "elevation_max_m": float(data_values.max()),
            "all_finite": True,
        }


def run(raw_path: Path = RAW_PATH, aoi_path: Path = AOI_PATH, out_dir: Path = OUT_DIR) -> dict:
    if not raw_path.exists():
        return {"status": "pending", "reason": f"raw DEM not found: {raw_path}"}
    if not aoi_path.exists():
        return {"status": "blocked", "reason": f"AOI not found: {aoi_path}"}

    try:
        raw_validation = _validate_raster(raw_path)
    except Exception as exc:
        return {"status": "blocked", "reason": f"raw DEM failed validation: {exc}"}

    aoi = gpd.read_file(aoi_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "greater_mumbai_dem.tif"
    clip_raster(raw_path, aoi, out_path)

    try:
        clipped_validation = _validate_raster(out_path)
    except Exception as exc:
        return {"status": "blocked", "reason": f"clipped DEM failed validation: {exc}"}

    if clipped_validation["crs"] != raw_validation["crs"]:
        return {"status": "blocked", "reason": "clip changed CRS unexpectedly"}
    res_preserved = all(
        math.isclose(a, b, rel_tol=1e-9) for a, b in zip(clipped_validation["resolution"], raw_validation["resolution"])
    )
    if not res_preserved:
        return {"status": "blocked", "reason": "clip changed native resolution unexpectedly"}

    record = build_processed_record(
        dataset_id="elevation_dem",
        source_raw_path=raw_path,
        transformations=[
            f"opened and validated raw raster ({raw_validation['width']}x{raw_validation['height']}, "
            f"{raw_validation['crs']}, {raw_validation['resolution'][0]:.7f} deg/px native SRTM GL1 30m)",
            "clipped to the dissolved Greater Mumbai AOI polygon via rasterio.mask.mask "
            "(preparation.raster_clip.clip_raster) - no resampling, no CRS change",
            "re-opened and validated the clipped output (CRS/resolution preserved, "
            "all non-nodata pixels finite, elevation range plausible for Mumbai)",
        ],
        output_path=out_path,
        extra={
            "variable": "elevation_dem",
            "source_dataset": "SRTM GL1 (30m void-filled)",
            "provider": "OpenTopography",
            "raw_validation": raw_validation,
            "clipped_validation": clipped_validation,
        },
    )
    write_metadata(Path(str(out_path) + ".meta.json"), record)

    return {
        "status": "prepared",
        "output_path": str(out_path),
        "crs": clipped_validation["crs"],
        "width": clipped_validation["width"],
        "height": clipped_validation["height"],
        "bounds": clipped_validation["bounds"],
        "resolution": clipped_validation["resolution"],
        "nodata": clipped_validation["nodata"],
        "elevation_range_m": [clipped_validation["elevation_min_m"], clipped_validation["elevation_max_m"]],
    }
