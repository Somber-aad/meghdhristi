"""Loads the canonical Greater Mumbai AOI produced in Phase 2
(preparation/pipelines/prepare_boundary.py) and wraps it as a Digital
Twin SpatialUnit. This is the one real, non-synthetic spatial unit the
twin currently has.
"""
import json
from pathlib import Path

from digital_twin.models import SpatialUnit

CANONICAL_BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
AOI_UNIT_ID = "greater_mumbai_aoi"


def load_aoi_spatial_unit(path: Path = CANONICAL_BOUNDARY_PATH) -> SpatialUnit:
    if not path.exists():
        raise FileNotFoundError(
            f"Canonical AOI not found at {path} — run "
            "`python -m preparation.cli study_area_boundary` first (Phase 2)."
        )

    with open(path, "r", encoding="utf-8") as f:
        geojson = json.load(f)
    geometry = geojson["features"][0]["geometry"]

    meta_path = Path(str(path) + ".meta.json")
    bbox, area_km2 = None, None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bbox = tuple(meta.get("bbox")) if meta.get("bbox") else None
        area_km2 = meta.get("area_km2")

    return SpatialUnit(
        unit_id=AOI_UNIT_ID,
        kind="aoi",
        geometry_geojson=json.dumps(geometry),
        crs="EPSG:4326",
        bbox=bbox,
        area_km2=area_km2,
    )
