"""XGBoost inference service — loads persisted model artifacts and produces
T+1 rainfall predictions WITHOUT retraining.

This module is the bridge between the ML experimentation (Experiments 1-6)
and the application layer (FastAPI backend, Digital Twin).  It loads the
trained model from disk, accepts recent rainfall observations, constructs
the exact feature vector the model expects, and returns a prediction in mm.

DESIGN RULES
------------
1. Never retrain.  The model is loaded from a persisted artifact.
2. Never read future/test observations to construct an inference request.
3. Deterministic: same inputs → same output.
4. No side effects: does not write to the Digital Twin or modify artifacts.
5. Validates inputs before prediction; rejects insufficient history.
"""
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from ml.persistence import MODELS_DIR
from ml.pipeline import EXPERIMENT_6_ID
from ml.two_stage import DECISION_THRESHOLD, combine_stages, expm1_inverse

# The designated serving experiment for the "current" rainfall model.
# Reuses ml.pipeline's own canonical experiment-id constant (the same
# one ml.pipeline.run_two_stage_log_amount() tags Experiment 6 runs
# with) rather than a second hardcoded string -- one name, one place.
CURRENT_SERVING_EXPERIMENT = EXPERIMENT_6_ID

# The feature columns expected by the trained model, in exact order.
# This must match what ml/features.py produces for the two-stage experiments.
FEATURE_COLUMNS = [
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6", "lag_7",
    "day_of_year", "month",
]

N_REQUIRED_LAGS = 7


class InferenceError(Exception):
    """Raised when inference cannot proceed due to invalid inputs or
    missing artifacts."""


class RainfallModel:
    """Loads and wraps a persisted two-stage XGBoost rainfall model for
    inference.

    Supports both single-stage (Experiments 1-2) and two-stage
    (Experiments 3, 5, 6) artifacts, but the prototype targets Experiment
    6 (the latest validated model).
    """

    def __init__(self, run_dir: Path):
        self._run_dir = Path(run_dir)
        self._metadata = self._load_metadata()
        self._is_two_stage = "model_paths" in self._metadata
        self._has_log_transform = self._metadata.get("stage2_target_transform") == "log1p"

        if self._is_two_stage:
            self._stage1 = self._load_booster("stage1_occurrence")
            self._stage2_key = "stage2_amount_log" if self._has_log_transform else "stage2_amount"
            self._stage2 = self._load_booster(self._stage2_key)
            self._booster = None  # two-stage has no single booster
        else:
            model_path = self._run_dir / "model.json"
            if not model_path.exists():
                raise InferenceError(
                    f"Single-stage model file not found at {model_path}"
                )
            self._booster = xgb.Booster()
            self._booster.load_model(str(model_path))
            self._stage1 = None
            self._stage2 = None

    def _load_metadata(self) -> dict:
        meta_path = self._run_dir / "model.meta.json"
        if not meta_path.exists():
            raise InferenceError(
                f"Model metadata not found at {meta_path}. "
                "Expected a model.meta.json sidecar from ml.persistence."
            )
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def _load_booster(self, stage_key: str) -> xgb.Booster:
        model_paths = self._metadata.get("model_paths", {})
        rel_path = model_paths.get(stage_key)
        if rel_path is None:
            raise InferenceError(
                f"Stage '{stage_key}' not found in model_paths: "
                f"{list(model_paths.keys())}"
            )
        # model_paths in metadata are relative to the project root;
        # try both the metadata path and the run directory path.
        abs_path = Path(rel_path)
        if not abs_path.exists():
            # Try resolving relative to run_dir's parent chain
            abs_path = self._run_dir / f"{stage_key}.json"
        if not abs_path.exists():
            raise InferenceError(
                f"Stage model file not found at {rel_path} or "
                f"{self._run_dir / f'{stage_key}.json'}"
            )
        booster = xgb.Booster()
        booster.load_model(str(abs_path))
        return booster

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    @property
    def run_id(self) -> str:
        return self._metadata.get("run_id", "unknown")

    @property
    def experiment(self) -> str:
        return self._metadata.get("experiment", "experiment_1_univariate_rainfall")

    @property
    def feature_columns(self) -> list:
        return list(self._metadata.get("feature_columns", FEATURE_COLUMNS))

    @property
    def is_two_stage(self) -> bool:
        return self._is_two_stage

    @property
    def unit_of_measure(self) -> str:
        return self._metadata.get("unit_of_measure", "mm")

    def predict_t_plus_1(
        self,
        recent_observations: list[float],
        forecast_date: date,
        decision_threshold: float = DECISION_THRESHOLD,
    ) -> dict:
        """Produces a T+1 rainfall prediction from recent daily observations.

        Args:
            recent_observations: The most recent N_REQUIRED_LAGS daily
                rainfall values in mm, ordered chronologically
                (oldest first, most recent last).  The last value is
                lag_1 (the observation on the day before forecast_date).
            forecast_date: The date being forecast (T+1).
            decision_threshold: Probability threshold for the wet/dry
                gate in two-stage models.

        Returns:
            dict with prediction value, metadata, and feature vector used.

        Raises:
            InferenceError: If inputs are invalid or insufficient.
        """
        self._validate_inputs(recent_observations, forecast_date)

        # Build the feature vector in the exact column order the model
        # expects. recent_observations is oldest-first; lag_1 is the
        # MOST RECENT (last element), lag_7 is the OLDEST (first element).
        lags = list(reversed(recent_observations[-N_REQUIRED_LAGS:]))
        day_of_year = forecast_date.timetuple().tm_yday
        month = forecast_date.month

        feature_values = lags + [day_of_year, month]
        feature_names = list(FEATURE_COLUMNS)

        # Create a DMatrix with the exact feature names the model was
        # trained with.
        X = np.array([feature_values], dtype="float64")
        dmat = xgb.DMatrix(X, feature_names=feature_names)

        if self._is_two_stage:
            wet_probability = float(self._stage1.predict(dmat)[0])
            raw_amount = float(self._stage2.predict(dmat)[0])

            if self._has_log_transform:
                amount_mm = float(expm1_inverse(np.array([raw_amount]))[0])
            else:
                amount_mm = raw_amount

            prediction_mm = float(combine_stages(
                np.array([wet_probability]),
                np.array([amount_mm]),
                decision_threshold=decision_threshold,
            )[0])

            return {
                "prediction_mm": round(prediction_mm, 4),
                "unit": self.unit_of_measure,
                "forecast_date": str(forecast_date),
                "model_run_id": self.run_id,
                "model_experiment": self.experiment,
                "model_type": "two_stage",
                "wet_probability": round(wet_probability, 4),
                "stage2_raw_amount": round(raw_amount, 4),
                "decision_threshold": decision_threshold,
                "stage2_transform": "log1p" if self._has_log_transform else "none",
                "feature_vector": dict(zip(feature_names, feature_values)),
                "state_type": "predicted",
            }
        else:
            prediction_mm = float(self._booster.predict(dmat)[0])
            return {
                "prediction_mm": round(prediction_mm, 4),
                "unit": self.unit_of_measure,
                "forecast_date": str(forecast_date),
                "model_run_id": self.run_id,
                "model_experiment": self.experiment,
                "model_type": "single_stage",
                "feature_vector": dict(zip(feature_names, feature_values)),
                "state_type": "predicted",
            }

    def get_feature_importance(self, importance_type: str = "weight") -> dict:
        """Returns feature importance scores from the loaded model.

        For two-stage models, returns importance for both stages separately.

        Args:
            importance_type: 'weight' (number of times a feature appears
                in trees), 'gain' (average gain), or 'cover' (average
                coverage).

        Returns:
            dict mapping feature names to importance scores, keyed by
            stage for two-stage models.
        """
        if importance_type not in ("weight", "gain", "cover"):
            raise InferenceError(
                f"importance_type must be 'weight', 'gain', or 'cover', "
                f"got '{importance_type}'"
            )

        if self._is_two_stage:
            return {
                "stage1_occurrence": self._stage1.get_score(importance_type=importance_type),
                "stage2_amount": self._stage2.get_score(importance_type=importance_type),
                "importance_type": importance_type,
                "model_run_id": self.run_id,
                "model_experiment": self.experiment,
            }
        else:
            return {
                "features": self._booster.get_score(importance_type=importance_type),
                "importance_type": importance_type,
                "model_run_id": self.run_id,
                "model_experiment": self.experiment,
            }

    def _validate_inputs(self, recent_observations: list, forecast_date) -> None:
        """Validates inference inputs before prediction."""
        if not isinstance(forecast_date, date):
            raise InferenceError(
                f"forecast_date must be a datetime.date, got {type(forecast_date).__name__}"
            )

        if recent_observations is None or len(recent_observations) < N_REQUIRED_LAGS:
            raise InferenceError(
                f"Need at least {N_REQUIRED_LAGS} recent daily rainfall "
                f"observations, got {len(recent_observations) if recent_observations else 0}. "
                f"The model uses lag_1..lag_{N_REQUIRED_LAGS} features."
            )

        for i, val in enumerate(recent_observations):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                raise InferenceError(
                    f"Observation at index {i} is null/NaN — all {N_REQUIRED_LAGS} "
                    "recent observations must be valid numbers."
                )
            try:
                float(val)
            except (TypeError, ValueError):
                raise InferenceError(
                    f"Observation at index {i} is not numeric: {val!r}"
                )
            if float(val) < 0:
                raise InferenceError(
                    f"Observation at index {i} is negative ({val}) — rainfall "
                    "in mm cannot be negative."
                )


def load_latest_model(models_dir: Path = MODELS_DIR, variable: str = "rainfall") -> RainfallModel:
    """Loads the most recent persisted model for the given variable.

    Scans the variable's model directory for timestamped run directories,
    picks the lexicographically latest (which is also chronologically
    latest due to the ISO-8601-like naming convention), and returns a
    RainfallModel.

    Args:
        models_dir: Root models directory (default: data/processed/models).
        variable: The variable name (default: 'rainfall').

    Returns:
        RainfallModel loaded from the latest run.

    Raises:
        InferenceError: If no model artifacts exist.
    """
    var_dir = models_dir / variable
    if not var_dir.exists():
        raise InferenceError(
            f"No model directory for variable '{variable}' at {var_dir}"
        )

    run_dirs = sorted(
        [d for d in var_dir.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )
    if not run_dirs:
        raise InferenceError(
            f"No model run directories found under {var_dir}"
        )

    latest = run_dirs[-1]
    return RainfallModel(latest)


def load_serving_model(
    models_dir: Path = MODELS_DIR,
    variable: str = "rainfall",
    experiment: str = CURRENT_SERVING_EXPERIMENT,
) -> RainfallModel:
    """Loads the model that is ACTUALLY designated to serve production
    inference for `variable` -- deliberately NOT the same thing as
    `load_latest_model()`.

    `load_latest_model()` is intentionally experiment-agnostic (it
    answers "what's the newest run on disk", useful for inspection /
    `compare-experiments` / debugging) and will happily return an
    unfinished, mistagged, or merely-newer experimental run. That is
    exactly the bug this function exists to avoid for anything that
    calls itself "the serving model": a run is only ever selected here
    if its OWN `model.meta.json` records `experiment == experiment`
    (the project's existing experiment-id convention, e.g.
    `ml.pipeline.EXPERIMENT_6_ID`) -- never by directory recency alone.

    Among the runs that DO carry the matching tag, the most recent one
    is used (so a genuine retrain of the designated experiment is
    picked up automatically) -- but an untagged or differently-tagged
    run, however new, is never a candidate.

    Runs with a missing or unparseable `model.meta.json` are silently
    skipped as candidates rather than raising: one malformed/incomplete
    run must never break resolution for every other run.

    Raises:
        InferenceError: if the variable's model directory doesn't exist,
            or no persisted run is tagged with `experiment`.
    """
    var_dir = models_dir / variable
    if not var_dir.exists():
        raise InferenceError(
            f"No model directory for variable '{variable}' at {var_dir}"
        )

    all_run_dirs = sorted((d for d in var_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
    if not all_run_dirs:
        raise InferenceError(f"No model run directories found under {var_dir}")

    matching = []
    for run_dir in all_run_dirs:
        meta_path = run_dir / "model.meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if meta.get("experiment") == experiment:
            matching.append(run_dir)

    if not matching:
        raise InferenceError(
            f"No persisted '{variable}' run is tagged as the designated serving "
            f"experiment '{experiment}'. {len(all_run_dirs)} run director"
            f"{'y' if len(all_run_dirs) == 1 else 'ies'} exist under {var_dir}, "
            f"but none carry a matching 'experiment' field in model.meta.json "
            f"(unknown/experimental runs are never auto-selected as serving models)."
        )

    return RainfallModel(matching[-1])


def load_model_by_run_id(
    run_id: str,
    models_dir: Path = MODELS_DIR,
    variable: str = "rainfall",
) -> RainfallModel:
    """Loads a specific model run by its run_id."""
    run_dir = models_dir / variable / run_id
    if not run_dir.exists():
        raise InferenceError(
            f"No model run directory for run_id '{run_id}' at {run_dir}"
        )
    return RainfallModel(run_dir)


def latest_source_observations(model: RainfallModel, n: int = N_REQUIRED_LAGS) -> dict:
    """Reads the last `n` daily observations from the model's OWN recorded
    training source series (never a different file, never a guess).

    This is how a "current" T+1 prediction is constructed for the
    prototype: the model's `source_timeseries` metadata field records
    exactly which prepared CSV it was trained on, and its last `n` rows
    are genuinely the most recent real observations available to this
    system.

    Explicitly NOT real-time: the returned `forecast_date` is one
    calendar day past wherever the historical dataset happens to end
    (2024-12-31 for the current Experiment 6 artifact). Nothing here
    reads a value dated later than the dataset's own last row.
    """
    source_path = model.metadata.get("source_timeseries")
    if not source_path:
        raise InferenceError(
            f"Model run {model.run_id} metadata has no 'source_timeseries' "
            "field; cannot determine which observations to use."
        )

    path = Path(source_path)
    if not path.exists():
        raise InferenceError(f"Recorded source time series not found at {path}")

    df = pd.read_csv(path)
    if "date" not in df.columns or "value" not in df.columns:
        raise InferenceError(
            f"{path} does not match the dataset contract (expected columns "
            f"'date','value', found {list(df.columns)})"
        )

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    if len(df) < n:
        raise InferenceError(f"Only {len(df)} observations in {path}; need at least {n}")

    tail = df.tail(n)
    last_observed_date = tail["date"].iloc[-1].date()
    forecast_date = last_observed_date + timedelta(days=1)

    return {
        "recent_observations": [float(v) for v in tail["value"].tolist()],
        "last_observed_date": last_observed_date,
        "forecast_date": forecast_date,
        "source_timeseries": str(path),
    }


def predict_latest(
    model: RainfallModel,
    decision_threshold: float = DECISION_THRESHOLD,
) -> dict:
    """Produces the "current" T+1 prediction: the day after the model's
    source series ends, using the last N_REQUIRED_LAGS real observations
    from that same series.

    This is a historical-data extrapolation, not a live/real-time
    forecast — `last_observed_date` in the result makes the dataset's
    actual recency explicit rather than implying freshness it doesn't
    have.
    """
    obs = latest_source_observations(model)
    result = model.predict_t_plus_1(
        obs["recent_observations"], obs["forecast_date"], decision_threshold
    )
    result["last_observed_date"] = str(obs["last_observed_date"])
    result["is_real_time"] = False
    return result


def run_scenario(
    model: RainfallModel,
    baseline_observations: list,
    scenario_observations: list,
    forecast_date: date,
    decision_threshold: float = DECISION_THRESHOLD,
) -> dict:
    """Inference-time What-If: runs the SAME persisted model on two
    different 7-day observation windows for the same forecast date and
    reports both predictions.

    This is model-based sensitivity analysis, not causal modelling: it
    shows how the trained model's output changes when its own supported
    inputs change, nothing more. Both windows go through the exact same
    validation as a normal prediction request (`predict_t_plus_1`), so
    insufficient history, NaNs, and negative values are rejected
    identically for baseline and scenario. Never retrains, never touches
    test/future data — both windows are supplied by the caller.
    """
    baseline = model.predict_t_plus_1(baseline_observations, forecast_date, decision_threshold)
    scenario = model.predict_t_plus_1(scenario_observations, forecast_date, decision_threshold)

    absolute_change_mm = round(scenario["prediction_mm"] - baseline["prediction_mm"], 4)
    if baseline["prediction_mm"] > 0:
        percent_change = round((absolute_change_mm / baseline["prediction_mm"]) * 100, 4)
    else:
        # Percentage change from a zero baseline is not mathematically
        # defined; reporting one would fabricate a number.
        percent_change = None

    return {
        "baseline": baseline,
        "scenario": scenario,
        "absolute_change_mm": absolute_change_mm,
        "percent_change": percent_change,
        "model_run_id": model.run_id,
        "model_experiment": model.experiment,
        "is_causal": False,
        "label": (
            "Model-based scenario: XGBoost inference-time sensitivity to "
            "supported input changes. Not a causal simulation and not a "
            "flood-hazard assessment."
        ),
    }
