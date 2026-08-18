"""Typed request/response models for the rainfall inference endpoints.

Mirrors what `ml/inference.py` actually returns — no field here is
invented ahead of the data that backs it. Kept separate from
`ml/inference.py`'s plain dicts deliberately: FastAPI uses these for
request validation and OpenAPI docs, while `ml/inference.py` stays a
plain-Python, framework-free module usable from the CLI or elsewhere.
"""
from typing import Optional, Union

from pydantic import BaseModel, Field


class TimeseriesPoint(BaseModel):
    date: str
    value: float


class TimeseriesResponse(BaseModel):
    variable: str
    unit_of_measure: Optional[str] = None
    source_timeseries: str
    from_date: str
    to_date: str
    count: int
    observations: list[TimeseriesPoint]


class RainfallPredictionResponse(BaseModel):
    prediction_mm: float
    unit: str
    forecast_date: str
    # Only present on the "current" prediction (GET /rainfall/prediction);
    # a scenario leg (POST /rainfall/scenario) uses a caller-supplied
    # window, not the model's own dataset tail, so these don't apply.
    last_observed_date: Optional[str] = None
    is_real_time: Optional[bool] = None
    model_run_id: str
    model_experiment: str
    model_type: str
    wet_probability: Optional[float] = None
    decision_threshold: Optional[float] = None
    feature_vector: dict[str, float]
    state_type: str


class SegmentMetrics(BaseModel):
    n: int
    mae: float
    rmse: float
    bias: Optional[float] = None
    mean_actual_mm: Optional[float] = None
    mean_predicted_mm: Optional[float] = None


class ModelMetricsSummary(BaseModel):
    run_id: str
    experiment: str
    test_metrics: dict
    test_segmented_metrics: Optional[dict] = None
    test_date_range: Optional[list[str]] = None
    n_train: Optional[int] = None
    n_val: Optional[int] = None
    n_test: Optional[int] = None


class RainfallMetricsResponse(BaseModel):
    primary: ModelMetricsSummary
    compare_to: Optional[ModelMetricsSummary] = None
    note: str


class FeatureImportanceResponse(BaseModel):
    model_run_id: str
    model_experiment: str
    importance_type: str
    stage1_occurrence: Optional[dict[str, float]] = None
    stage2_amount: Optional[dict[str, float]] = None
    features: Optional[dict[str, float]] = None


class ScenarioRequest(BaseModel):
    """Both windows are the model's own `lag_1..lag_7` inputs (mm,
    oldest-first) for the SAME forecast date — perturbing anything else
    is not a feature this model supports.
    """

    forecast_date: str = Field(..., description="ISO date being forecast (T+1)")
    baseline_observations: list[float] = Field(
        ..., min_length=7, max_length=7,
        description="7 most recent daily rainfall observations (mm), oldest first",
    )
    scenario_observations: list[float] = Field(
        ..., min_length=7, max_length=7,
        description="The perturbed version of baseline_observations to compare against",
    )


class ScenarioResponse(BaseModel):
    baseline: RainfallPredictionResponse
    scenario: RainfallPredictionResponse
    absolute_change_mm: float
    percent_change: Optional[float] = None
    model_run_id: str
    model_experiment: str
    is_causal: bool
    label: str


class DatasetCatalogEntry(BaseModel):
    """One discovered dataset. Fields a .meta.json sidecar doesn't record
    are left null rather than guessed — see backend/app/catalog.py.
    """

    dataset_id: str
    path: str
    variable: Optional[str] = None
    variable_note: Optional[str] = None
    source: Optional[str] = None
    status: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    row_count: Optional[int] = None
    unit_of_measure: Optional[str] = None
    # None for an AOI-level multi-source daily table (e.g.
    # mumbai_climate_daily_2023_2024) — it has no native grid resolution
    # of its own, only the per-source resolutions it was assembled from.
    native_resolution_deg: Optional[float] = None
    processing_method: Optional[str] = None
    provenance_url: Optional[str] = None
    provenance_dataset: Optional[str] = None
    metadata_path: Optional[str] = None
    metadata_available: bool
    metadata_error: Optional[str] = None


class DatasetCatalogResponse(BaseModel):
    count: int
    datasets: list[DatasetCatalogEntry]


class ModelCatalogEntry(BaseModel):
    """One discovered persisted model run/artifact. Never written by this
    catalogue — read-only discovery of what ml/persistence.py already
    saved. See backend/app/catalog.py.
    """

    run_id: str
    variable: str
    experiment: Optional[str] = None
    artifact_status: str
    model_type: Optional[str] = None
    train_date_range: Optional[list[str]] = None
    val_date_range: Optional[list[str]] = None
    test_date_range: Optional[list[str]] = None
    n_train: Optional[int] = None
    n_val: Optional[int] = None
    n_test: Optional[int] = None
    feature_columns: Optional[list[str]] = None
    test_mae: Optional[float] = None
    test_rmse: Optional[float] = None
    naive_persistence_mae: Optional[float] = None
    naive_persistence_rmse: Optional[float] = None
    occurrence_metrics: Optional[dict] = None
    is_serving_model: bool
    # A string for single-source experiments, or a dict of
    # {variable: path} for a multivariate experiment (e.g. Experiment 2)
    # trained on more than one source series -- reported as recorded,
    # never collapsed to a single guessed path.
    source_timeseries: Optional[Union[str, dict]] = None
    metadata_path: str
    metadata_error: Optional[str] = None


class ModelCatalogResponse(BaseModel):
    count: int
    # None if no persisted run currently qualifies as the designated
    # serving model (see backend/app/rainfall.py's CURRENT_EXPERIMENT_ID) —
    # never guessed from whichever metric looks best.
    serving_run_id: Optional[str] = None
    models: list[ModelCatalogEntry]


class TwinObservedSnapshot(BaseModel):
    state_type: str
    status: str
    value: Optional[float] = None
    unit_of_measure: Optional[str] = None
    timestamp: Optional[str] = None
    source: Optional[str] = None


class TwinPredictedSnapshot(BaseModel):
    state_type: str = "predicted"
    status: str
    value: float
    unit_of_measure: str
    timestamp: str
    source: str
    dataset: str
    processing_version: str
    model_run_id: str
    model_experiment: str
    is_real_time: bool
    last_observed_date: str
    source_observation_period: list[str]


class TwinPredictionResponse(BaseModel):
    unit_id: str
    variable: str
    # None if the Twin has no state record at all for this variable yet
    # (should not normally happen for an approved variable post-bootstrap,
    # but not assumed).
    observed: Optional[TwinObservedSnapshot] = None
    predicted: TwinPredictedSnapshot
    note: str
