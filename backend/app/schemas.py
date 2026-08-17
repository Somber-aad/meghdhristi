"""Typed request/response models for the rainfall inference endpoints.

Mirrors what `ml/inference.py` actually returns — no field here is
invented ahead of the data that backs it. Kept separate from
`ml/inference.py`'s plain dicts deliberately: FastAPI uses these for
request validation and OpenAPI docs, while `ml/inference.py` stays a
plain-Python, framework-free module usable from the CLI or elsewhere.
"""
from typing import Optional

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
