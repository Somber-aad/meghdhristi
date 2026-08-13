"""Orchestrates Greater Mumbai boundary preparation: raw -> processed.

The only Phase 1 dataset with real, complete raw content — everything
else (rainfall, temperature, humidity, DEM, soil moisture, population,
flood events) is still pending per docs/DATA_SOURCES.md and is not
processed here.
"""
from pathlib import Path

from ingestion.metadata import write_metadata
from preparation.boundary import (
    area_km2,
    bounding_box,
    dissolve_boundary,
    load_boundary,
    validate_geometries,
)
from preparation.metadata import build_processed_record

RAW_PATH = Path("data/raw/mumbai_boundary_osm/greater_mumbai_districts.geojson")
OUT_DIR = Path("data/processed/study_area")


def run(raw_path: Path = RAW_PATH, out_dir: Path = OUT_DIR) -> dict:
    if not raw_path.exists():
        return {"status": "pending", "reason": f"raw input not found: {raw_path}"}

    gdf = load_boundary(raw_path)
    invalid = validate_geometries(gdf)
    if invalid:
        return {"status": "blocked", "reason": f"invalid geometries: {invalid}"}

    dissolved = dissolve_boundary(gdf)
    bbox = bounding_box(dissolved)
    area = area_km2(dissolved)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "greater_mumbai_boundary.geojson"
    dissolved.to_file(out_path, driver="GeoJSON")

    record = build_processed_record(
        dataset_id="study_area_boundary",
        source_raw_path=raw_path,
        transformations=[
            f"loaded {len(gdf)} district polygon(s), CRS assumed EPSG:4326 per GeoJSON spec (RFC 7946)",
            "validated geometries (0 invalid found)",
            "dissolved into a single AOI polygon",
            "computed bounding box (EPSG:4326) and area (reprojected to EPSG:32643, UTM 43N, for the metric calc)",
        ],
        output_path=out_path,
        extra={
            "crs": "EPSG:4326",
            "bbox": bbox,
            "area_km2": round(area, 2),
            "source_feature_count": len(gdf),
        },
    )
    write_metadata(Path(str(out_path) + ".meta.json"), record)

    return {
        "status": "prepared",
        "output_path": str(out_path),
        "bbox": bbox,
        "area_km2": round(area, 2),
    }
