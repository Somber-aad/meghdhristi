"""Lightweight, generic validation helpers shared by all providers.

Deliberately basic per Phase 1 scope — format/sanity checks only, no
cleaning, resampling, or feature engineering (that's Phase 2).
"""
import json
from pathlib import Path

from ingestion.exceptions import ValidationError

_TIFF_SIGNATURES = (b"II*\x00", b"II+\x00", b"MM\x00*", b"MM\x00+")


def validate_file_exists(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise ValidationError(f"File missing or empty: {path}")


def validate_geojson(path: Path) -> dict:
    validate_file_exists(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    geo_type = data.get("type")
    if geo_type not in ("FeatureCollection", "Feature", "Polygon", "MultiPolygon"):
        raise ValidationError(f"Unexpected GeoJSON type in {path}: {geo_type}")
    if geo_type == "FeatureCollection" and not data.get("features"):
        raise ValidationError(f"GeoJSON FeatureCollection has no features: {path}")
    return data


def validate_tiff_signature(head_bytes: bytes) -> None:
    if not any(head_bytes.startswith(sig) for sig in _TIFF_SIGNATURES):
        raise ValidationError(
            "Response does not start with a valid TIFF/GeoTIFF signature"
        )
