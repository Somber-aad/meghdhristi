"""Model artifact persistence.

Reuses ingestion.metadata.write_metadata for the JSON sidecar so the
project has one metadata-writing convention, not two.
"""
from datetime import datetime, timezone
from pathlib import Path

import xgboost as xgb

from ingestion.metadata import write_metadata

MODELS_DIR = Path("data/processed/models")


def save_model_artifact(booster: xgb.Booster, variable: str, metadata: dict, models_dir: Path = MODELS_DIR) -> dict:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "Z"
    run_dir = models_dir / variable / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "model.json"
    booster.save_model(str(model_path))

    meta_path = run_dir / "model.meta.json"
    write_metadata(meta_path, {"run_id": run_id, "model_path": str(model_path), **metadata})

    return {"run_id": run_id, "model_path": str(model_path), "metadata_path": str(meta_path)}
