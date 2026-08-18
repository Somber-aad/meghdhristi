"""Read-only dataset and model catalogue routes.

Both routes discover their content by scanning the project's existing
processed-data files, .meta.json sidecars, and persisted model artifact
directories — this is not a second metadata/provenance system, and
never invents a field a sidecar doesn't record (missing -> null, per
docs/CURRENT_STATE.md's integration-layer instructions).
"""
import json
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException

from ml.persistence import MODELS_DIR

from .rainfall import CURRENT_EXPERIMENT_ID
from .schemas import (
    DatasetCatalogEntry,
    DatasetCatalogResponse,
    ModelCatalogEntry,
    ModelCatalogResponse,
)

router = APIRouter()

TIMESERIES_ROOT = Path("data/processed/timeseries")


# ---------------------------------------------------------------------------
# Dataset catalogue
# ---------------------------------------------------------------------------

def _discover_dataset_csvs(root: Path = TIMESERIES_ROOT) -> list:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.csv"))


def _native_resolution_deg(meta: dict) -> Optional[float]:
    # Two different key names exist across real sidecars for the same
    # concept (native_spatial_resolution_deg vs native_grid_resolution_deg)
    # — normalized here rather than picking one and losing the other.
    # AOI-level multi-source tables (e.g. mumbai_climate_daily_2023_2024)
    # deliberately carry neither key: they are a single-AOI time series,
    # not a gridded product, and must not be described as having one.
    value = meta.get("native_spatial_resolution_deg")
    if value is None:
        value = meta.get("native_grid_resolution_deg")
    return value


def _build_dataset_entry(csv_path: Path) -> DatasetCatalogEntry:
    meta_path = Path(str(csv_path) + ".meta.json")
    meta: dict = {}
    metadata_error = None
    metadata_available = False
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            metadata_available = True
        except (json.JSONDecodeError, OSError) as exc:
            metadata_error = f"failed to parse {meta_path}: {exc}"

    row_count = None
    start_date = None
    end_date = None
    read_error = None
    try:
        df = pd.read_csv(csv_path)
        row_count = len(df)
        if "date" in df.columns and row_count > 0:
            dates = pd.to_datetime(df["date"], errors="coerce")
            if dates.notna().any():
                start_date = str(dates.min().date())
                end_date = str(dates.max().date())
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        read_error = f"failed to read {csv_path}: {exc}"

    if read_error:
        status = "error"
    elif row_count:
        status = "available"
    else:
        status = "empty"

    dataset_id = meta.get("dataset_id") or csv_path.stem
    processing_method = (
        meta.get("aoi_clip_method")
        or meta.get("selection_method")
        or meta.get("date_alignment_method")
    )

    return DatasetCatalogEntry(
        dataset_id=dataset_id,
        path=str(csv_path.as_posix()),
        variable=meta.get("variable"),
        variable_note=meta.get("variable_note"),
        source=meta.get("source"),
        status=status,
        start_date=start_date,
        end_date=end_date,
        row_count=row_count,
        unit_of_measure=meta.get("unit_of_measure"),
        native_resolution_deg=_native_resolution_deg(meta),
        processing_method=processing_method,
        provenance_url=meta.get("provenance_url"),
        provenance_dataset=meta.get("dataset"),
        metadata_path=str(meta_path.as_posix()) if meta_path.exists() else None,
        metadata_available=metadata_available,
        metadata_error=metadata_error or read_error,
    )


@router.get("/catalog/datasets", response_model=DatasetCatalogResponse)
def list_datasets():
    csv_paths = _discover_dataset_csvs()
    if not csv_paths:
        raise HTTPException(
            status_code=503,
            detail=f"No processed datasets found under {TIMESERIES_ROOT}.",
        )
    entries = [_build_dataset_entry(p) for p in csv_paths]
    return DatasetCatalogResponse(count=len(entries), datasets=entries)


# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

def _discover_model_runs(models_dir: Path = MODELS_DIR) -> list:
    if not models_dir.exists():
        return []
    runs = []
    for variable_dir in sorted(d for d in models_dir.iterdir() if d.is_dir()):
        for run_dir in sorted(d for d in variable_dir.iterdir() if d.is_dir()):
            runs.append((variable_dir.name, run_dir))
    return runs


def _artifact_files_exist(run_dir: Path, meta: dict) -> bool:
    if "model_paths" in meta:
        for rel_path in meta["model_paths"].values():
            if not (Path(rel_path).exists() or (run_dir / Path(rel_path).name).exists()):
                return False
        return bool(meta["model_paths"])
    if "model_path" in meta:
        return Path(meta["model_path"]).exists() or (run_dir / "model.json").exists()
    return (run_dir / "model.json").exists()


def _serving_run_id() -> Optional[str]:
    """The canonical serving-model determination, reused (not
    reimplemented) from `ml.inference.load_serving_model` — the latest
    run actually TAGGED as the designated experiment via its own
    model.meta.json, never whichever run happens to be newest on disk
    or score best on a metric. See backend/app/rainfall.py's
    `_load_current_model`, which resolves the same way.
    """
    from ml.inference import InferenceError, load_serving_model

    try:
        model = load_serving_model(experiment=CURRENT_EXPERIMENT_ID)
    except InferenceError:
        return None
    return model.run_id


def _build_model_entry(variable: str, run_dir: Path, serving_run_id: Optional[str]) -> ModelCatalogEntry:
    meta_path = run_dir / "model.meta.json"
    meta: dict = {}
    metadata_error = None
    if not meta_path.exists():
        metadata_error = f"no model.meta.json at {meta_path}"
    else:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            metadata_error = f"failed to parse {meta_path}: {exc}"

    run_id = meta.get("run_id", run_dir.name)
    artifact_status = "available" if not metadata_error and _artifact_files_exist(run_dir, meta) else "incomplete"

    test_metrics = meta.get("test_metrics") or {}
    naive_metrics = meta.get("naive_persistence_baseline_test_metrics") or {}

    return ModelCatalogEntry(
        run_id=run_id,
        variable=meta.get("variable", variable),
        experiment=meta.get("experiment"),
        artifact_status=artifact_status,
        model_type=meta.get("model_type"),
        train_date_range=meta.get("train_date_range"),
        val_date_range=meta.get("val_date_range"),
        test_date_range=meta.get("test_date_range"),
        n_train=meta.get("n_train"),
        n_val=meta.get("n_val"),
        n_test=meta.get("n_test"),
        feature_columns=meta.get("feature_columns"),
        test_mae=test_metrics.get("mae"),
        test_rmse=test_metrics.get("rmse"),
        naive_persistence_mae=naive_metrics.get("mae"),
        naive_persistence_rmse=naive_metrics.get("rmse"),
        occurrence_metrics=meta.get("test_occurrence_metrics"),
        is_serving_model=serving_run_id is not None and run_id == serving_run_id,
        source_timeseries=meta.get("source_timeseries"),
        metadata_path=str(meta_path.as_posix()),
        metadata_error=metadata_error,
    )


@router.get("/catalog/models", response_model=ModelCatalogResponse)
def list_models():
    run_dirs = _discover_model_runs()
    if not run_dirs:
        raise HTTPException(
            status_code=503,
            detail=f"No trained model artifacts found under {MODELS_DIR}.",
        )
    serving_run_id = _serving_run_id()
    entries = [_build_model_entry(variable, run_dir, serving_run_id) for variable, run_dir in run_dirs]
    return ModelCatalogResponse(count=len(entries), serving_run_id=serving_run_id, models=entries)
