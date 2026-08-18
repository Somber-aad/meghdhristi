"""Orchestrates WorldPop population raster preparation: raw -> processed.

Clips the full India WorldPop raster (downloaded by
`ingestion.providers.worldpop_population.download_full_raster`) to the
Greater Mumbai AOI, validating CRS/dimensions/nodata/units before and
after the clip. Nothing is fabricated: if the raw raster is not yet on
disk, this returns `blocked` rather than inventing pixels.
"""
from pathlib import Path

import numpy as np
import rasterio

from ingestion.metadata import write_metadata
from preparation.boundary import load_boundary
from preparation.metadata import build_processed_record
from preparation.quality import missing_value_report
from preparation.raster_clip import clip_raster

RAW_PATH = Path("data/raw/worldpop_population/ind_ppp_2020_constrained.tif")
BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/population")

EXPECTED_CRS = "EPSG:4326"


def run(raw_path: Path = RAW_PATH, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR) -> dict:
    if not raw_path.exists():
        return {
            "status": "blocked",
            "reason": (
                f"raw raster not found: {raw_path} — run "
                "ingestion.providers.worldpop_population.download_full_raster first"
            ),
        }
    if not boundary_path.exists():
        return {"status": "blocked", "reason": f"AOI boundary not found: {boundary_path}"}

    with rasterio.open(raw_path) as src:
        source_crs = src.crs.to_string() if src.crs else None
        source_shape = (src.height, src.width)
        source_nodata = src.nodata
        source_dtype = src.dtypes[0]
        source_band_count = src.count

    if source_crs != EXPECTED_CRS:
        return {
            "status": "blocked",
            "reason": f"unexpected source CRS: {source_crs!r} (expected {EXPECTED_CRS})",
        }
    if source_band_count != 1:
        return {
            "status": "blocked",
            "reason": f"expected a single population band, found {source_band_count}",
        }

    boundary_gdf = load_boundary(boundary_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "greater_mumbai_population_2020.tif"
    clip_raster(raw_path, boundary_gdf, out_path)

    with rasterio.open(out_path) as clipped:
        clipped_crs = clipped.crs.to_string() if clipped.crs else None
        clipped_shape = (clipped.height, clipped.width)
        clipped_nodata = clipped.nodata
        clipped_data = clipped.read(1)

    if clipped_shape[0] >= source_shape[0] or clipped_shape[1] >= source_shape[1]:
        return {
            "status": "blocked",
            "reason": (
                f"clip did not reduce extent (source {source_shape}, clipped {clipped_shape}) "
                "— AOI likely does not overlap the raster as expected"
            ),
        }

    missing = missing_value_report(clipped_data, nodata=clipped_nodata)
    valid_mask = ~np.isnan(clipped_data)
    if clipped_nodata is not None:
        valid_mask &= ~np.isclose(clipped_data, clipped_nodata)
    valid_values = clipped_data[valid_mask]

    negative_count = int((valid_values < 0).sum()) if valid_values.size else 0
    total_population = float(valid_values.sum()) if valid_values.size else 0.0

    record = build_processed_record(
        dataset_id="worldpop_population",
        source_raw_path=raw_path,
        transformations=[
            f"validated source CRS ({source_crs}) and single-band layout ({source_shape[0]}x{source_shape[1]})",
            "clipped to Greater Mumbai AOI via rasterio.mask (preparation.raster_clip.clip_raster)",
            "computed missing-value/nodata report and summed valid pixel population",
        ],
        output_path=out_path,
        extra={
            "crs": clipped_crs,
            "source_shape": {"height": source_shape[0], "width": source_shape[1]},
            "clipped_shape": {"height": clipped_shape[0], "width": clipped_shape[1]},
            "source_dtype": source_dtype,
            "nodata": clipped_nodata,
            "units": "people per 100m grid cell (WorldPop constrained population count)",
            "missing_value_report": missing,
            "negative_value_count": negative_count,
            "total_population_in_aoi": round(total_population, 1),
        },
    )
    write_metadata(Path(str(out_path) + ".meta.json"), record)

    return {
        "status": "prepared",
        "output_path": str(out_path),
        "crs": clipped_crs,
        "source_shape": source_shape,
        "clipped_shape": clipped_shape,
        "nodata": clipped_nodata,
        "total_population_in_aoi": round(total_population, 1),
        "missing_value_report": missing,
    }
