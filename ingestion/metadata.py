"""Writes a small JSON metadata sidecar next to each ingested artifact."""
import json
from datetime import datetime, timezone
from pathlib import Path


def build_record(source_id: str, cfg: dict, result: dict) -> dict:
    return {
        "source_id": source_id,
        "provider": cfg.get("provider"),
        "dataset": cfg.get("dataset_name"),
        "variables": cfg.get("variables"),
        "acquired_at": datetime.now(timezone.utc).isoformat(),
        "status": result.get("status"),
        "local_path": str(result["local_path"]) if result.get("local_path") else None,
        "geographic_coverage": cfg.get("geographic_coverage"),
        "spatial_resolution": cfg.get("spatial_resolution"),
        "temporal_resolution": cfg.get("temporal_resolution"),
        "format": cfg.get("format"),
        "crs": result.get("crs"),
        "details": result.get("details"),
    }


def write_metadata(meta_path: Path, record: dict) -> Path:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)
    return meta_path
