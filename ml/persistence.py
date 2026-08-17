"""Model artifact persistence.

Reuses ingestion.metadata.write_metadata for the JSON sidecar so the
project has one metadata-writing convention, not two.
"""
from datetime import datetime, timezone
from pathlib import Path

import xgboost as xgb

from ingestion.metadata import write_metadata

MODELS_DIR = Path("data/processed/models")


def _new_run_dir(variable: str, models_dir: Path) -> tuple:
    """A fresh timestamped run directory. Each training run gets its own,
    so a new run can never overwrite an earlier experiment's artifact.
    """
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "Z"
    run_dir = models_dir / variable / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def save_model_artifact(booster: xgb.Booster, variable: str, metadata: dict, models_dir: Path = MODELS_DIR) -> dict:
    run_id, run_dir = _new_run_dir(variable, models_dir)

    model_path = run_dir / "model.json"
    booster.save_model(str(model_path))

    meta_path = run_dir / "model.meta.json"
    write_metadata(meta_path, {"run_id": run_id, "model_path": str(model_path), **metadata})

    return {"run_id": run_id, "model_path": str(model_path), "metadata_path": str(meta_path)}


def save_multi_model_artifact(boosters: dict, variable: str, metadata: dict,
                              models_dir: Path = MODELS_DIR) -> dict:
    """Persists a run made of SEVERAL boosters (e.g. Experiment 3's
    occurrence + amount stages) under one run directory and one metadata
    sidecar.

    Same run-directory and metadata convention as `save_model_artifact`
    — a multi-stage run is still one experiment with one set of metrics,
    and splitting it across run ids would make it look like two competing
    models. Each stage is written as `<stage>.json`, and `model_paths`
    maps stage name -> path so a reader never has to guess filenames.
    """
    if not boosters:
        raise ValueError("boosters must not be empty")

    run_id, run_dir = _new_run_dir(variable, models_dir)

    model_paths = {}
    for stage, booster in boosters.items():
        stage_path = run_dir / f"{stage}.json"
        booster.save_model(str(stage_path))
        model_paths[stage] = str(stage_path)

    meta_path = run_dir / "model.meta.json"
    write_metadata(meta_path, {"run_id": run_id, "model_paths": model_paths, **metadata})

    return {"run_id": run_id, "model_paths": model_paths, "metadata_path": str(meta_path)}
