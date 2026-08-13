"""Orchestrates the baseline ML pipeline end to end: load -> feature/
target framing -> chronological split -> train -> evaluate -> persist.

Mirrors preparation/pipelines/prepare_boundary.py's shape: `run()`
returns a status dict rather than raising when real data is missing, so
callers (CLI, tests, future automation) get an honest "blocked" result
instead of a crash — this pipeline must never fabricate data to reach a
"trained" status.

REAL-DATA TRAINING SAFETY
-------------------------
Training on the real project's prepared datasets and writing real model
artifacts is an EXPLICIT, opt-in action (`allow_real_data=True`, set
only by `python -m ml.cli train`). Every other caller — the test suite,
`report_status()`, `preparation/` pipelines — either passes its own
explicit synthetic `path`/`models_dir` or gets a `refused` status.

This exists because it already went wrong twice: a test asserting
"rainfall is blocked" called `run("rainfall")` with no arguments, and
once real rainfall data landed at the default path the assertion didn't
just fail — it silently TRAINED and PERSISTED a real XGBoost model into
data/processed/models/ as a side effect of `python -m unittest
discover`. Defaulting the paths to production made "forgot to override"
indistinguishable from "meant production." Now omitting them is an
error, not a silent default. See docs/DEVELOPMENT_LOG.md.
"""
from ml.dataset import FORECASTABLE_VARIABLES, load_variable_timeseries, timeseries_path
from ml.evaluate import naive_persistence_metrics, regression_metrics
from ml.exceptions import DataUnavailableError
from ml.features import N_LAGS_DEFAULT, build_supervised_frame
from ml.persistence import MODELS_DIR, save_model_artifact
from ml.rainfall_profile import assess_training_readiness, rainfall_distribution
from ml.split import chronological_split
from ml.train import predict, train_xgboost_baseline
from preparation.units import STANDARD_UNITS

TRAIN_FRAC = 0.7
VAL_FRAC = 0.15


def run(variable: str, n_lags: int = N_LAGS_DEFAULT, path=None, models_dir=None,
        allow_real_data: bool = False) -> dict:
    """Trains a baseline model for `variable`.

    `path` (input time series) and `models_dir` (artifact output) have NO
    production defaults. Either supply both explicitly — how tests point
    the pipeline at synthetic fixtures in a temp dir — or set
    `allow_real_data=True` to deliberately resolve them to the real
    project locations. Omitting them without that flag returns
    `{"status": "refused"}` and trains nothing, so an under-specified
    call can never quietly become a production training run.
    """
    if variable not in FORECASTABLE_VARIABLES:
        # Checked first: rejecting a variable name reads no data at all,
        # so it needs no real-data authorization.
        return {
            "status": "unsupported",
            "variable": variable,
            "reason": f"'{variable}' is not a supported forecasting target for this baseline; "
                      f"supported: {sorted(FORECASTABLE_VARIABLES)}",
        }

    if not allow_real_data and (path is None or models_dir is None):
        unspecified = [n for n, v in (("path", path), ("models_dir", models_dir)) if v is None]
        return {
            "status": "refused",
            "variable": variable,
            "reason": f"refusing to train: {', '.join(unspecified)} not specified, which would "
                      "resolve to the real project's data/artifacts. Pass explicit synthetic "
                      "path/models_dir (tests), or allow_real_data=True to deliberately train "
                      "on real project data (python -m ml.cli train).",
        }

    path = path if path is not None else timeseries_path(variable)
    models_dir = models_dir if models_dir is not None else MODELS_DIR

    try:
        series = load_variable_timeseries(variable, path=path)
    except DataUnavailableError as e:
        return {"status": "blocked", "variable": variable, "reason": str(e)}

    # Rainfall needs more than "enough rows": a chronologically-split
    # window can satisfy MIN_OBSERVATIONS while containing almost no
    # rain, in which case MAE/RMSE measure the ability to output zero
    # rather than any forecasting skill. Gate on real rain events per
    # split — see ml/rainfall_profile.py for why this is not the same
    # check as MIN_OBSERVATIONS (which is unchanged).
    if variable == "rainfall":
        readiness = assess_training_readiness(series, TRAIN_FRAC, VAL_FRAC)
        if not readiness["ready"]:
            return {
                "status": "blocked",
                "variable": variable,
                "reason": f"rainfall training window is not scientifically meaningful: {readiness['reason']}",
                "rainfall_readiness": readiness,
                "rainfall_distribution": rainfall_distribution(series),
            }

    try:
        frame, feature_columns = build_supervised_frame(series, n_lags=n_lags)
        train_df, val_df, test_df = chronological_split(frame, TRAIN_FRAC, VAL_FRAC)
    except DataUnavailableError as e:
        return {"status": "blocked", "variable": variable, "reason": str(e)}

    X_train, y_train = train_df[feature_columns], train_df["target"]
    X_val, y_val = val_df[feature_columns], val_df["target"]
    X_test, y_test = test_df[feature_columns], test_df["target"]

    booster = train_xgboost_baseline(X_train, y_train, feature_columns, X_val, y_val)
    y_pred = predict(booster, X_test, feature_columns)

    metrics = regression_metrics(y_test, y_pred)
    naive = naive_persistence_metrics(X_test["lag_1"], y_test)

    metadata = {
        "variable": variable,
        "task": f"next-day (T+1) forecast of {variable}",
        "unit_of_measure": STANDARD_UNITS.get(variable),
        "feature_columns": list(feature_columns),
        "n_lags": n_lags,
        "model_type": "xgboost native Booster (reg:squarederror)",
        "train_date_range": [str(train_df.index.min().date()), str(train_df.index.max().date())],
        "val_date_range": [str(val_df.index.min().date()), str(val_df.index.max().date())],
        "test_date_range": [str(test_df.index.min().date()), str(test_df.index.max().date())],
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "validation_method": "chronological split (train oldest -> val -> test most recent), no shuffling",
        "test_metrics": metrics,
        "naive_persistence_baseline_test_metrics": naive,
        "source_timeseries": str(path),
    }
    artifact = save_model_artifact(booster, variable, metadata, models_dir=models_dir)

    return {
        "status": "trained",
        "variable": variable,
        "test_metrics": metrics,
        "naive_persistence_baseline_test_metrics": naive,
        **artifact,
    }


def report_status(base_dir=None) -> dict:
    """Non-training status check across all candidate variables — what's
    ready to train vs. what's blocked and why. Used by the CLI and by
    docs to state the current honest state without guessing.

    Read-only by construction: it only ever calls
    `load_variable_timeseries`, never the training path. `base_dir`
    defaults to the real project's timeseries directory (that's the
    point of a status check) but is overridable so tests can report on a
    synthetic directory instead of depending on whichever real files
    happen to exist on disk.
    """
    result = {}
    for variable in FORECASTABLE_VARIABLES:
        try:
            series = load_variable_timeseries(
                variable,
                path=timeseries_path(variable, base_dir) if base_dir is not None else None,
            )
            result[variable] = {"status": "ready", "n_observations": len(series)}
        except DataUnavailableError as e:
            result[variable] = {"status": "blocked", "reason": str(e)}
    return result
