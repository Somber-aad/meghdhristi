"""Rainfall inference + observed-data routes.

Everything here is a thin HTTP wrapper: all real logic (model loading,
validation, prediction, scenario comparison) lives in `ml/inference.py`
and `ml/dataset.py`. This module never trains, never fabricates a value,
and never reads test/future observations beyond what `ml/inference.py`
itself reads from the model's own recorded source series.
"""
from datetime import date as date_cls
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from ml.dataset import FORECASTABLE_VARIABLES, load_variable_timeseries
from ml.exceptions import DataUnavailableError
from ml.inference import (
    CURRENT_SERVING_EXPERIMENT,
    InferenceError,
    load_model_by_run_id,
    load_serving_model,
    predict_latest,
    run_scenario,
)
from ml.persistence import MODELS_DIR

from .schemas import (
    FeatureImportanceResponse,
    ModelMetricsSummary,
    RainfallMetricsResponse,
    RainfallPredictionResponse,
    ScenarioRequest,
    ScenarioResponse,
    TimeseriesPoint,
    TimeseriesResponse,
)

router = APIRouter()

# Experiment 6 is the current prototype serving model (log1p Stage 2).
# Sourced from ml.inference.CURRENT_SERVING_EXPERIMENT (itself
# ml.pipeline.EXPERIMENT_6_ID) rather than redefined here, so there is
# exactly one place this project names its serving experiment.
CURRENT_EXPERIMENT_ID = CURRENT_SERVING_EXPERIMENT
# Experiment 5 is the nearest prior formulation — surfaced for comparison
# because Experiment 6 is NOT universally better (lower test MAE, higher
# test RMSE than Experiment 5; see docs/ML_BASELINE.md).
COMPARISON_EXPERIMENT_ID = "experiment_5_two_stage_historical"


def _load_current_model():
    """Loads the designated serving model — the latest persisted run
    that is actually TAGGED as Experiment 6, via `ml.inference.
    load_serving_model()`. Deliberately NOT "whichever run directory is
    lexicographically newest": an untagged/experimental/malformed run
    (e.g. a stray manual CLI rerun) must never silently become the
    model this API serves. See ml/inference.py's `load_serving_model`
    docstring for the full selection contract.
    """
    try:
        return load_serving_model(experiment=CURRENT_EXPERIMENT_ID)
    except InferenceError as exc:
        raise HTTPException(status_code=503, detail=f"No trained rainfall model available: {exc}") from exc


def _find_run_for_experiment(experiment_id: str, models_dir: Path = MODELS_DIR):
    """Finds the latest persisted run for a given experiment id, or None."""
    var_dir = models_dir / "rainfall"
    if not var_dir.exists():
        return None
    candidates = []
    for run_dir in sorted(d for d in var_dir.iterdir() if d.is_dir()):
        meta_path = run_dir / "model.meta.json"
        if not meta_path.exists():
            continue
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("experiment") == experiment_id:
            candidates.append(run_dir.name)
    if not candidates:
        return None
    return load_model_by_run_id(candidates[-1])


@router.get("/timeseries/{variable}", response_model=TimeseriesResponse)
def get_timeseries(
    variable: str,
    from_date: Optional[str] = Query(None, alias="from"),
    to_date: Optional[str] = Query(None, alias="to"),
):
    if variable not in FORECASTABLE_VARIABLES:
        raise HTTPException(
            status_code=404,
            detail=f"'{variable}' is not a supported observed-history variable; "
            f"supported: {sorted(FORECASTABLE_VARIABLES)}",
        )

    try:
        series = load_variable_timeseries(variable)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if from_date:
        try:
            series = series[series.index >= from_date]
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid 'from' date: {from_date}") from exc
    if to_date:
        try:
            series = series[series.index <= to_date]
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid 'to' date: {to_date}") from exc

    if len(series) == 0:
        raise HTTPException(status_code=404, detail="No observations in the requested date range.")

    observations = [
        TimeseriesPoint(date=str(idx.date()), value=float(val)) for idx, val in series.items()
    ]

    return TimeseriesResponse(
        variable=variable,
        unit_of_measure="mm" if variable == "rainfall" else None,
        source_timeseries=str(Path("data/processed/timeseries") / f"{variable}.csv"),
        from_date=observations[0].date,
        to_date=observations[-1].date,
        count=len(observations),
        observations=observations,
    )


@router.get("/rainfall/prediction", response_model=RainfallPredictionResponse)
def get_rainfall_prediction():
    model = _load_current_model()
    try:
        result = predict_latest(model)
    except InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@router.get("/rainfall/metrics", response_model=RainfallMetricsResponse)
def get_rainfall_metrics():
    model = _load_current_model()
    primary = ModelMetricsSummary(
        run_id=model.run_id,
        experiment=model.experiment,
        test_metrics=model.metadata.get("test_metrics", {}),
        test_segmented_metrics=model.metadata.get("test_segmented_metrics"),
        test_date_range=model.metadata.get("test_date_range"),
        n_train=model.metadata.get("n_train"),
        n_val=model.metadata.get("n_val"),
        n_test=model.metadata.get("n_test"),
    )

    compare_to = None
    comparison_model = _find_run_for_experiment(COMPARISON_EXPERIMENT_ID)
    if comparison_model is not None:
        compare_to = ModelMetricsSummary(
            run_id=comparison_model.run_id,
            experiment=comparison_model.experiment,
            test_metrics=comparison_model.metadata.get("test_metrics", {}),
            test_segmented_metrics=comparison_model.metadata.get("test_segmented_metrics"),
            test_date_range=comparison_model.metadata.get("test_date_range"),
            n_train=comparison_model.metadata.get("n_train"),
            n_val=comparison_model.metadata.get("n_val"),
            n_test=comparison_model.metadata.get("n_test"),
        )

    note = (
        f"{CURRENT_EXPERIMENT_ID} is the current serving model. It is NOT "
        "universally better than the prior formulation on every metric — on "
        "the recorded held-out test window it has lower MAE but higher RMSE "
        f"than {COMPARISON_EXPERIMENT_ID} (larger errors are penalised more "
        "under log1p-transformed heavy-rain amounts). See test_segmented_metrics "
        "on both for the per-regime breakdown."
    )

    return RainfallMetricsResponse(primary=primary, compare_to=compare_to, note=note)


@router.get("/rainfall/feature-importance", response_model=FeatureImportanceResponse)
def get_feature_importance(importance_type: str = Query("gain", pattern="^(weight|gain|cover)$")):
    model = _load_current_model()
    try:
        importance = model.get_feature_importance(importance_type=importance_type)
    except InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return FeatureImportanceResponse(
        model_run_id=importance["model_run_id"],
        model_experiment=importance["model_experiment"],
        importance_type=importance["importance_type"],
        stage1_occurrence=importance.get("stage1_occurrence"),
        stage2_amount=importance.get("stage2_amount"),
        features=importance.get("features"),
    )


@router.post("/rainfall/scenario", response_model=ScenarioResponse)
def post_rainfall_scenario(request: ScenarioRequest):
    model = _load_current_model()
    try:
        forecast_date = date_cls.fromisoformat(request.forecast_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid forecast_date: {request.forecast_date}") from exc

    try:
        result = run_scenario(
            model,
            baseline_observations=request.baseline_observations,
            scenario_observations=request.scenario_observations,
            forecast_date=forecast_date,
        )
    except InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return result
