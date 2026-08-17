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
import json
from pathlib import Path

from ml.dataset import (
    FORECASTABLE_VARIABLES,
    TIMESERIES_DIR,
    align_daily_series,
    load_covariate_timeseries,
    load_variable_timeseries,
    timeseries_path,
)
from ml.evaluate import (
    naive_persistence_metrics,
    occurrence_metrics,
    regression_metrics,
    segmented_regression_metrics,
)
from ml.exceptions import DataUnavailableError
from ml.features import N_LAGS_DEFAULT, build_supervised_frame
from ml.multivariate_features import (
    COVARIATE_ORDER,
    TARGET_VARIABLE,
    build_multivariate_supervised_frame,
)
from ml.persistence import MODELS_DIR, save_model_artifact, save_multi_model_artifact
from ml.rainfall_profile import WET_DAY_THRESHOLD_MM, assess_training_readiness, rainfall_distribution
from ml.split import chronological_split
from ml.train import predict, train_xgboost_baseline
from ml.two_stage import (
    DECISION_THRESHOLD,
    MIN_STAGE2_TRAINING_ROWS,
    OCCURRENCE_TARGET,
    STAGE1_PARAMS,
    add_occurrence_target,
    combine_stages,
    expm1_inverse,
    log1p_transform,
    wet_rows,
)
from preparation.units import STANDARD_UNITS

TRAIN_FRAC = 0.7
VAL_FRAC = 0.15

# Experiment 1 predates the `experiment` metadata field, so its artifact
# does not carry one; readers treat a rainfall run without the field as
# Experiment 1 rather than back-editing the frozen sidecar.
EXPERIMENT_1_ID = "experiment_1_univariate_rainfall"
EXPERIMENT_2_ID = "experiment_2_multivariate_rainfall"
EXPERIMENT_3_ID = "experiment_3_two_stage_rainfall"
EXPERIMENT_5_ID = "experiment_5_two_stage_historical"
EXPERIMENT_6_ID = "experiment_6_log_amount_stage2"

# Experiment 1's persisted artifact — the frozen comparison point for
# Experiment 2. Referenced (read-only) so the reported deltas come from
# the artifact on disk instead of hand-copied numbers. Never written to.
EXPERIMENT_1_METADATA = MODELS_DIR / "rainfall" / "20260815T053427168308Z" / "model.meta.json"

# Experiment 3's persisted artifact — the frozen comparison point for
# Experiment 5. Referenced (read-only) for delta computation. Never written to.
EXPERIMENT_3_METADATA = MODELS_DIR / "rainfall" / "20260815T080649818412Z" / "model.meta.json"

# Experiment 5's persisted artifact — the frozen comparison point for
# Experiment 6. Referenced (read-only) for delta computation. Never written to.
EXPERIMENT_5_METADATA = MODELS_DIR / "rainfall" / "20260815T092948955466Z" / "model.meta.json"

# Expanded historical rainfall dataset path (Experiment 4 acquisition,
# 2001-2024, 8 766 daily observations, 0 gaps — see
# data/processed/timeseries/rainfall_historical/expanded_dataset_report.json).
HISTORICAL_RAINFALL_PATH = Path("data/processed/timeseries/rainfall_historical/rainfall.csv")

# Calendar-year boundaries for the Experiment 5 split. Each boundary is
# the LAST date of a split, inclusive. Train covers 2001-2018 (18 monsoon
# seasons), validation 2019-2021 (3 seasons), test 2022-2024 (3 seasons).
EXP5_TRAIN_END = "2018-12-31"
EXP5_VAL_END = "2021-12-31"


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


def run_multivariate(n_lags: int = N_LAGS_DEFAULT, timeseries_dir=None, models_dir=None,
                     covariates=COVARIATE_ORDER, baseline_metadata_path=None,
                     allow_real_data: bool = False) -> dict:
    """EXPERIMENT 2 — multivariate T+1 rainfall baseline.

    Identical to `run("rainfall")` (Experiment 1) in every respect except
    the feature set: same lag depth, same calendar features, same
    chronological split fractions, same XGBoost parameters, same
    evaluation, same persistence convention. The only change under test
    is the addition of maximum-temperature and relative-humidity lags, so
    any metric difference is attributable to those features.

    `run()` above is deliberately NOT modified or generalised: Experiment
    1 is the frozen comparison point, and the safest way to keep it
    reproducible is to leave its code path alone.

    Persists to a NEW run directory under `models_dir/rainfall/<run_id>`
    (the run_id is a UTC timestamp), so Experiment 1's artifact is never
    touched. The same REAL-DATA TRAINING SAFETY rule as `run()` applies:
    omitting `timeseries_dir`/`models_dir` without `allow_real_data=True`
    returns `{"status": "refused"}` and trains nothing.
    """
    if not allow_real_data and (timeseries_dir is None or models_dir is None):
        unspecified = [n for n, v in (("timeseries_dir", timeseries_dir),
                                      ("models_dir", models_dir)) if v is None]
        return {
            "status": "refused",
            "experiment": EXPERIMENT_2_ID,
            "reason": f"refusing to train: {', '.join(unspecified)} not specified, which would "
                      "resolve to the real project's data/artifacts. Pass explicit synthetic "
                      "timeseries_dir/models_dir (tests), or allow_real_data=True to "
                      "deliberately train on real project data "
                      "(python -m ml.cli train-multivariate).",
        }

    timeseries_dir = Path(timeseries_dir) if timeseries_dir is not None else TIMESERIES_DIR
    models_dir = models_dir if models_dir is not None else MODELS_DIR

    variables = [TARGET_VARIABLE] + list(covariates)
    try:
        series_by_name = {TARGET_VARIABLE: load_variable_timeseries(
            TARGET_VARIABLE, path=timeseries_path(TARGET_VARIABLE, timeseries_dir))}
        for covariate in covariates:
            series_by_name[covariate] = load_covariate_timeseries(
                covariate, path=timeseries_path(covariate, timeseries_dir))
        aligned = align_daily_series(series_by_name)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_2_ID, "reason": str(e)}

    # Same rainfall-meaningfulness gate as Experiment 1, applied to the
    # ALIGNED rainfall series (alignment can only shrink the window, so
    # the gate must be re-checked rather than assumed from Experiment 1).
    readiness = assess_training_readiness(aligned[TARGET_VARIABLE], TRAIN_FRAC, VAL_FRAC)
    if not readiness["ready"]:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_2_ID,
            "reason": f"rainfall training window is not scientifically meaningful: {readiness['reason']}",
            "rainfall_readiness": readiness,
            "rainfall_distribution": rainfall_distribution(aligned[TARGET_VARIABLE]),
        }

    try:
        frame, feature_columns = build_multivariate_supervised_frame(
            aligned, target_column=TARGET_VARIABLE, n_lags=n_lags)
        train_df, val_df, test_df = chronological_split(frame, TRAIN_FRAC, VAL_FRAC)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_2_ID, "reason": str(e)}

    X_train, y_train = train_df[feature_columns], train_df["target"]
    X_val, y_val = val_df[feature_columns], val_df["target"]
    X_test, y_test = test_df[feature_columns], test_df["target"]

    booster = train_xgboost_baseline(X_train, y_train, feature_columns, X_val, y_val)
    y_pred = predict(booster, X_test, feature_columns)

    metrics = regression_metrics(y_test, y_pred)
    naive = naive_persistence_metrics(X_test[f"{TARGET_VARIABLE}_lag_1"], y_test)

    metadata = {
        "experiment": EXPERIMENT_2_ID,
        "experiment_description": (
            "Experiment 2: does adding observed maximum-temperature and relative-humidity "
            "lags to the Experiment 1 rainfall-lag baseline improve next-day rainfall "
            "prediction? Only the feature set differs from Experiment 1; model, split "
            "policy, and evaluation are unchanged."
        ),
        "variable": TARGET_VARIABLE,
        "task": f"next-day (T+1) forecast of {TARGET_VARIABLE}",
        "unit_of_measure": STANDARD_UNITS.get(TARGET_VARIABLE),
        "input_variables": variables,
        "feature_columns": list(feature_columns),
        "n_lags": n_lags,
        "timing_contract": (
            "row is indexed by the forecast date T+1; target = rainfall(T+1); "
            "<var>_lag_k = <var>(T+1-k) for k=1..n_lags, so every feature comes from T "
            "or earlier. No covariate is read at its own forecast date; the only "
            "forward-looking value is the target itself."
        ),
        "model_type": "xgboost native Booster (reg:squarederror)",
        "aligned_date_range": [str(aligned.index.min().date()), str(aligned.index.max().date())],
        "n_aligned_observations": int(len(aligned)),
        "date_alignment_method": (
            "intersection of the three prepared daily series, required to be a gapless "
            "daily calendar (ml.dataset.align_daily_series); no fill/interpolation"
        ),
        "train_date_range": [str(train_df.index.min().date()), str(train_df.index.max().date())],
        "val_date_range": [str(val_df.index.min().date()), str(val_df.index.max().date())],
        "test_date_range": [str(test_df.index.min().date()), str(test_df.index.max().date())],
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "validation_method": "chronological split (train oldest -> val -> test most recent), no shuffling",
        "test_metrics": metrics,
        "naive_persistence_baseline_test_metrics": naive,
        "source_timeseries": {
            v: str(timeseries_path(v, timeseries_dir)) for v in variables
        },
    }

    comparison = compare_to_baseline(metrics, baseline_metadata_path)
    if comparison is not None:
        metadata["comparison_to_experiment_1"] = comparison

    artifact = save_model_artifact(booster, TARGET_VARIABLE, metadata, models_dir=models_dir)

    return {
        "status": "trained",
        "experiment": EXPERIMENT_2_ID,
        "variable": TARGET_VARIABLE,
        "feature_columns": list(feature_columns),
        "n_aligned_observations": int(len(aligned)),
        "test_date_range": metadata["test_date_range"],
        "test_metrics": metrics,
        "naive_persistence_baseline_test_metrics": naive,
        "comparison_to_experiment_1": comparison,
        **artifact,
    }


def run_two_stage(n_lags: int = N_LAGS_DEFAULT, path=None, models_dir=None,
                  wet_threshold: float = WET_DAY_THRESHOLD_MM,
                  decision_threshold: float = DECISION_THRESHOLD,
                  baseline_metadata_paths=None, allow_real_data: bool = False) -> dict:
    """EXPERIMENT 3 — two-stage (occurrence then amount) T+1 rainfall.

    Changes exactly ONE thing relative to Experiment 1: the formulation.
    Same rainfall series, same `ml.features.build_supervised_frame`
    framing, same lag depth, same chronological split fractions, same
    tree geometry and learning rate, same test window, no tuning. See
    ml/two_stage.py for the evidence that motivated it.

    Stage 1 (`binary:logistic`) predicts whether T+1 is wet; stage 2
    (`reg:squarederror`) predicts the amount and is fit on TRAIN-split
    wet days only. The combined forecast is exactly 0.0mm wherever stage
    1 says dry.

    `run()` and `run_multivariate()` are untouched — Experiments 1 and 2
    remain reproducible from their own unmodified code paths. Persists
    both stages under ONE new run directory; no existing artifact is
    written to. Same REAL-DATA TRAINING SAFETY rule as the others.
    """
    if not allow_real_data and (path is None or models_dir is None):
        unspecified = [n for n, v in (("path", path), ("models_dir", models_dir)) if v is None]
        return {
            "status": "refused",
            "experiment": EXPERIMENT_3_ID,
            "reason": f"refusing to train: {', '.join(unspecified)} not specified, which would "
                      "resolve to the real project's data/artifacts. Pass explicit synthetic "
                      "path/models_dir (tests), or allow_real_data=True to deliberately train "
                      "on real project data (python -m ml.cli train-two-stage).",
        }

    path = path if path is not None else timeseries_path(TARGET_VARIABLE)
    models_dir = models_dir if models_dir is not None else MODELS_DIR

    try:
        series = load_variable_timeseries(TARGET_VARIABLE, path=path)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_3_ID, "reason": str(e)}

    readiness = assess_training_readiness(series, TRAIN_FRAC, VAL_FRAC)
    if not readiness["ready"]:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_3_ID,
            "reason": f"rainfall training window is not scientifically meaningful: {readiness['reason']}",
            "rainfall_readiness": readiness,
            "rainfall_distribution": rainfall_distribution(series),
        }

    try:
        frame, feature_columns = build_supervised_frame(series, n_lags=n_lags)
        frame = add_occurrence_target(frame, wet_threshold=wet_threshold)
        train_df, val_df, test_df = chronological_split(frame, TRAIN_FRAC, VAL_FRAC)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_3_ID, "reason": str(e)}

    # Stage 2 sees only wet days, so it has a much smaller effective
    # training set than stage 1. Check it explicitly rather than
    # discovering afterwards that the amount model was fit on a handful
    # of rows.
    train_wet, val_wet = wet_rows(train_df, wet_threshold), wet_rows(val_df, wet_threshold)
    if len(train_wet) < MIN_STAGE2_TRAINING_ROWS:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_3_ID,
            "reason": f"stage 2 would be fit on {len(train_wet)} wet training day(s), below the "
                      f"{MIN_STAGE2_TRAINING_ROWS} needed for a meaningful amount model",
        }

    X_train, X_val, X_test = train_df[feature_columns], val_df[feature_columns], test_df[feature_columns]
    y_test = test_df["target"]

    # Stage 1 — occurrence. Same features, same tree geometry as
    # Experiment 1; only the objective differs.
    stage1 = train_xgboost_baseline(
        X_train, train_df[OCCURRENCE_TARGET], feature_columns,
        X_val, val_df[OCCURRENCE_TARGET], params=STAGE1_PARAMS,
    )

    # Stage 2 — amount given rain. Early stopping uses the wet subset of
    # the VALIDATION split, never the test split. If validation happens
    # to contain no wet days, stage 2 trains without early stopping
    # rather than borrowing rows from test.
    stage2 = train_xgboost_baseline(
        train_wet[feature_columns], train_wet["target"], feature_columns,
        val_wet[feature_columns] if len(val_wet) else None,
        val_wet["target"] if len(val_wet) else None,
    )

    wet_probability = predict(stage1, X_test, feature_columns)
    amount = predict(stage2, X_test, feature_columns)
    y_pred = combine_stages(wet_probability, amount, decision_threshold=decision_threshold)

    metrics = regression_metrics(y_test, y_pred)
    naive = naive_persistence_metrics(X_test["lag_1"], y_test)

    metadata = {
        "experiment": EXPERIMENT_3_ID,
        "experiment_description": (
            "Experiment 3: two-stage rainfall formulation (stage 1 predicts occurrence at T+1, "
            "stage 2 predicts amount given rain, combined forecast is exactly 0.0mm where stage "
            "1 says dry). Motivated by the Experiment 1/2 diagnosis that both regressors "
            "predicted measurable rain on 100% of test days (TN=0, FAR 0.700, CSI 0.300) while "
            "persistence achieved CSI 0.718. Only the formulation differs from Experiment 1: "
            "same series, features, lag depth, split, tree geometry, and test window."
        ),
        "variable": TARGET_VARIABLE,
        "task": f"next-day (T+1) forecast of {TARGET_VARIABLE}",
        "unit_of_measure": STANDARD_UNITS.get(TARGET_VARIABLE),
        "formulation": {
            "stage_1": "xgboost binary:logistic — P(rainfall(T+1) > wet_threshold)",
            "stage_2": ("xgboost reg:squarederror — E[rainfall(T+1) | wet], fit on TRAIN-split "
                        "wet days only; early stopping on the VALIDATION split's wet days"),
            "combine": (f"P(wet) > {decision_threshold} ? max(stage_2_amount, 0) : 0.0 — the "
                        "combined forecast can output exactly zero, which a single "
                        "squared-error regressor structurally cannot"),
            "decision_threshold": decision_threshold,
            "decision_threshold_note": (
                "the standard 0.5 probability boundary, fixed a priori. Not swept, not "
                "selected against the test window, and not tuned."
            ),
            "wet_threshold_mm": wet_threshold,
        },
        "feature_columns": list(feature_columns),
        "n_lags": n_lags,
        "hyperparameters_tuned": False,
        "timing_contract": (
            "identical to Experiment 1 (ml/features.py): row indexed by the forecast date, "
            "lag_k = rainfall(forecast_date - k) for k>=1, calendar features from the forecast "
            "date. The occurrence label is a function of the target alone, so it adds no "
            "information. Wet-day subsetting selects TRAINING rows by their own label; at "
            "prediction time the gate uses the PREDICTED probability only."
        ),
        "model_type": "two xgboost native Boosters (binary:logistic + reg:squarederror)",
        "train_date_range": [str(train_df.index.min().date()), str(train_df.index.max().date())],
        "val_date_range": [str(val_df.index.min().date()), str(val_df.index.max().date())],
        "test_date_range": [str(test_df.index.min().date()), str(test_df.index.max().date())],
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_train_wet_stage2": int(len(train_wet)),
        "n_val_wet_stage2": int(len(val_wet)),
        "validation_method": "chronological split (train oldest -> val -> test most recent), no shuffling",
        "test_metrics": metrics,
        "test_segmented_metrics": segmented_regression_metrics(y_test, y_pred, wet_threshold),
        "test_occurrence_metrics": occurrence_metrics(y_test, y_pred, wet_threshold),
        "naive_persistence_baseline_test_metrics": naive,
        "naive_persistence_baseline_occurrence_metrics": occurrence_metrics(
            y_test, X_test["lag_1"], wet_threshold),
        "source_timeseries": str(path),
    }

    comparisons = {}
    for label, reference in (baseline_metadata_paths or {}).items():
        comparison = compare_to_baseline(metrics, reference)
        if comparison is not None:
            comparisons[label] = comparison
    if comparisons:
        metadata["comparison_to_previous_experiments"] = comparisons

    artifact = save_multi_model_artifact(
        {"stage1_occurrence": stage1, "stage2_amount": stage2},
        TARGET_VARIABLE, metadata, models_dir=models_dir,
    )

    return {
        "status": "trained",
        "experiment": EXPERIMENT_3_ID,
        "variable": TARGET_VARIABLE,
        "test_date_range": metadata["test_date_range"],
        "test_metrics": metrics,
        "test_segmented_metrics": metadata["test_segmented_metrics"],
        "test_occurrence_metrics": metadata["test_occurrence_metrics"],
        "naive_persistence_baseline_test_metrics": naive,
        "comparison_to_previous_experiments": comparisons,
        **artifact,
    }


def _calendar_split(frame: "pd.DataFrame", train_end: str, val_end: str) -> tuple:
    """Splits a sorted DataFrame by INCLUSIVE date-string boundaries.

    Unlike `chronological_split`, this does not rely on row-count fractions
    — it slices on the DatetimeIndex directly, so the split boundaries fall
    exactly on the calendar year ends specified regardless of the total row
    count. This keeps train/val/test aligned with complete monsoon seasons
    rather than floating at whatever fraction of the series length happens
    to round to.

    All three returned partitions are non-empty; raises DataUnavailableError
    otherwise.
    """
    from ml.exceptions import DataUnavailableError
    train_df = frame.loc[:train_end]
    val_df = frame.loc[train_end:val_end].iloc[1:]  # exclude train_end row
    test_df = frame.loc[val_end:].iloc[1:]           # exclude val_end row
    if len(train_df) < 1 or len(val_df) < 1 or len(test_df) < 1:
        raise DataUnavailableError(
            f"calendar split with train_end={train_end!r}, val_end={val_end!r} "
            f"produced an empty partition (train={len(train_df)}, "
            f"val={len(val_df)}, test={len(test_df)})"
        )
    return train_df, val_df, test_df


def run_two_stage_historical(
    n_lags: int = N_LAGS_DEFAULT,
    path=None,
    models_dir=None,
    wet_threshold: float = WET_DAY_THRESHOLD_MM,
    decision_threshold: float = DECISION_THRESHOLD,
    baseline_metadata_paths=None,
    allow_real_data: bool = False,
) -> dict:
    """EXPERIMENT 5 — two-stage T+1 rainfall on expanded 2001-2024 history.

    Identical formulation to Experiment 3 (binary:logistic occurrence gate +
    reg:squarederror amount model fit on training wet days only). The ONLY
    change under test is the training data volume: 18 years of historical
    record (2001-2018 train) instead of the ~1.4 years used in Experiment 3.

    Split boundaries are CALENDAR-YEAR boundaries so every partition covers
    complete monsoon seasons:
        train       2001-01-08 .. 2018-12-31   (~6,566 rows after lag dropna)
        validation  2019-01-01 .. 2021-12-31   (1,096 rows)
        test        2022-01-01 .. 2024-12-31   (1,096 rows)

    Experiments 1-4 are never touched: this function writes a NEW timestamped
    run directory and is the only entry point that trains on the expanded
    historical series. The same REAL-DATA TRAINING SAFETY rule applies:
    omitting `path`/`models_dir` without `allow_real_data=True` returns
    `{"status": "refused"}` and trains nothing.
    """
    if not allow_real_data and (path is None or models_dir is None):
        unspecified = [n for n, v in (("path", path), ("models_dir", models_dir)) if v is None]
        return {
            "status": "refused",
            "experiment": EXPERIMENT_5_ID,
            "reason": (
                f"refusing to train: {', '.join(unspecified)} not specified, which would "
                "resolve to the real project's data/artifacts. Pass explicit synthetic "
                "path/models_dir (tests), or allow_real_data=True to deliberately train "
                "on real project data (python -m ml.cli train-two-stage-historical)."
            ),
        }

    path = path if path is not None else HISTORICAL_RAINFALL_PATH
    models_dir = models_dir if models_dir is not None else MODELS_DIR

    try:
        series = load_variable_timeseries(TARGET_VARIABLE, path=path)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_5_ID, "reason": str(e)}

    # Readiness check uses the calendar-split fractions that most closely
    # mirror the actual 2001-2024 proportions so the check is meaningful.
    # The historical series covers multiple full monsoon seasons across all
    # three windows; this is a sanity guard, not expected to block.
    readiness = assess_training_readiness(series, TRAIN_FRAC, VAL_FRAC)
    if not readiness["ready"]:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_5_ID,
            "reason": (
                f"rainfall training window is not scientifically meaningful: "
                f"{readiness['reason']}"
            ),
            "rainfall_readiness": readiness,
            "rainfall_distribution": rainfall_distribution(series),
        }

    try:
        frame, feature_columns = build_supervised_frame(series, n_lags=n_lags)
        frame = add_occurrence_target(frame, wet_threshold=wet_threshold)
        train_df, val_df, test_df = _calendar_split(frame, EXP5_TRAIN_END, EXP5_VAL_END)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_5_ID, "reason": str(e)}

    train_wet = wet_rows(train_df, wet_threshold)
    val_wet = wet_rows(val_df, wet_threshold)
    if len(train_wet) < MIN_STAGE2_TRAINING_ROWS:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_5_ID,
            "reason": (
                f"stage 2 would be fit on {len(train_wet)} wet training day(s), below the "
                f"{MIN_STAGE2_TRAINING_ROWS} needed for a meaningful amount model"
            ),
        }

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    # Stage 1 — occurrence classifier (identical objective/params to Exp 3).
    stage1 = train_xgboost_baseline(
        X_train, train_df[OCCURRENCE_TARGET], feature_columns,
        X_val, val_df[OCCURRENCE_TARGET], params=STAGE1_PARAMS,
    )

    # Stage 2 — amount given rain; early stopping on validation wet days.
    stage2 = train_xgboost_baseline(
        train_wet[feature_columns], train_wet["target"], feature_columns,
        val_wet[feature_columns] if len(val_wet) else None,
        val_wet["target"] if len(val_wet) else None,
    )

    wet_probability = predict(stage1, X_test, feature_columns)
    amount = predict(stage2, X_test, feature_columns)
    y_pred = combine_stages(wet_probability, amount, decision_threshold=decision_threshold)

    metrics = regression_metrics(y_test, y_pred)
    naive = naive_persistence_metrics(X_test["lag_1"], y_test)

    metadata = {
        "experiment": EXPERIMENT_5_ID,
        "experiment_description": (
            "Experiment 5: two-stage rainfall formulation (Experiment 3's stage 1 + stage 2) "
            "retrained on the expanded 2001-2024 historical rainfall record. The formulation, "
            "features, hyperparameters, and decision threshold are identical to Experiment 3; "
            "the only change under test is the training-data volume (18 years vs. ~1.4 years). "
            "Split boundaries are calendar-year ends so every partition covers complete monsoon "
            "seasons: train 2001-2018, validation 2019-2021, test 2022-2024."
        ),
        "variable": TARGET_VARIABLE,
        "task": f"next-day (T+1) forecast of {TARGET_VARIABLE}",
        "unit_of_measure": STANDARD_UNITS.get(TARGET_VARIABLE),
        "formulation": {
            "stage_1": "xgboost binary:logistic — P(rainfall(T+1) > wet_threshold)",
            "stage_2": (
                "xgboost reg:squarederror — E[rainfall(T+1) | wet], fit on TRAIN-split "
                "wet days only; early stopping on the VALIDATION split's wet days"
            ),
            "combine": (
                f"P(wet) > {decision_threshold} ? max(stage_2_amount, 0) : 0.0 — the "
                "combined forecast can output exactly zero, which a single "
                "squared-error regressor structurally cannot"
            ),
            "decision_threshold": decision_threshold,
            "decision_threshold_note": (
                "the standard 0.5 probability boundary, fixed a priori. Not swept, not "
                "selected against the test window, and not tuned."
            ),
            "wet_threshold_mm": wet_threshold,
        },
        "feature_columns": list(feature_columns),
        "n_lags": n_lags,
        "hyperparameters_tuned": False,
        "timing_contract": (
            "identical to Experiments 1 and 3 (ml/features.py): row indexed by the forecast "
            "date, lag_k = rainfall(forecast_date - k) for k>=1, calendar features from the "
            "forecast date. Only the training data volume differs from Experiment 3."
        ),
        "model_type": "two xgboost native Boosters (binary:logistic + reg:squarederror)",
        "split_method": "calendar-year boundary split (train_end=2018-12-31, val_end=2021-12-31)",
        "train_date_range": [str(train_df.index.min().date()), str(train_df.index.max().date())],
        "val_date_range": [str(val_df.index.min().date()), str(val_df.index.max().date())],
        "test_date_range": [str(test_df.index.min().date()), str(test_df.index.max().date())],
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_train_wet_stage2": int(len(train_wet)),
        "n_val_wet_stage2": int(len(val_wet)),
        "validation_method": "calendar-year chronological split (train oldest -> val -> test most recent), no shuffling",
        "test_metrics": metrics,
        "test_segmented_metrics": segmented_regression_metrics(y_test, y_pred, wet_threshold),
        "test_occurrence_metrics": occurrence_metrics(y_test, y_pred, wet_threshold),
        "naive_persistence_baseline_test_metrics": naive,
        "naive_persistence_baseline_occurrence_metrics": occurrence_metrics(
            y_test, X_test["lag_1"], wet_threshold
        ),
        "source_timeseries": str(path),
    }

    comparisons = {}
    for label, reference in (baseline_metadata_paths or {}).items():
        comparison = compare_to_baseline(metrics, reference)
        if comparison is not None:
            comparisons[label] = comparison
    if comparisons:
        metadata["comparison_to_previous_experiments"] = comparisons

    artifact = save_multi_model_artifact(
        {"stage1_occurrence": stage1, "stage2_amount": stage2},
        TARGET_VARIABLE, metadata, models_dir=models_dir,
    )

    return {
        "status": "trained",
        "experiment": EXPERIMENT_5_ID,
        "variable": TARGET_VARIABLE,
        "test_date_range": metadata["test_date_range"],
        "test_metrics": metrics,
        "test_segmented_metrics": metadata["test_segmented_metrics"],
        "test_occurrence_metrics": metadata["test_occurrence_metrics"],
        "naive_persistence_baseline_test_metrics": naive,
        "comparison_to_previous_experiments": comparisons,
        **artifact,
    }


def _very_heavy_segment_metrics(y_test, y_pred, very_heavy_threshold_mm: float = 20.0) -> dict:
    """MAE, RMSE, and bias for the >=very_heavy_threshold_mm subset.

    Exists because evaluate.py's segmented_regression_metrics only defines a
    single heavy threshold (10 mm). Experiment 6 additionally reports >=20 mm.
    This helper is private to pipeline.py and computes only what is needed for
    that extra reporting field; it does not change evaluate.py's contract.
    """
    import numpy as _np
    y_true = _np.asarray(y_test, dtype="float64")
    y_pred_arr = _np.asarray(y_pred, dtype="float64")
    mask = y_true >= very_heavy_threshold_mm
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "threshold_mm": very_heavy_threshold_mm,
                "note": "no observations at or above this threshold"}
    errors = y_pred_arr[mask] - y_true[mask]
    return {
        "n": n,
        "threshold_mm": very_heavy_threshold_mm,
        "mae": round(float(_np.mean(_np.abs(errors))), 4),
        "rmse": round(float(_np.sqrt(_np.mean(errors ** 2))), 4),
        "bias": round(float(_np.mean(errors)), 4),
        "mean_actual_mm": round(float(_np.mean(y_true[mask])), 4),
        "mean_predicted_mm": round(float(_np.mean(y_pred_arr[mask])), 4),
    }


def run_two_stage_log_amount(
    n_lags: int = N_LAGS_DEFAULT,
    path=None,
    models_dir=None,
    wet_threshold: float = WET_DAY_THRESHOLD_MM,
    decision_threshold: float = DECISION_THRESHOLD,
    baseline_metadata_paths=None,
    allow_real_data: bool = False,
) -> dict:
    """EXPERIMENT 6 — two-stage T+1 rainfall with log1p Stage 2 target.

    Identical to Experiment 5 in every respect except Stage 2's target
    representation:

        Exp 5 Stage 2 trains on:   rainfall_mm (raw)
        Exp 6 Stage 2 trains on:   log1p(rainfall_mm)
        Exp 6 Stage 2 predicts:    log-mm; back-transformed via expm1()
                                   before combine_stages(), so the final
                                   forecast is always in mm.

    Stage 1 (binary:logistic occurrence classifier) is completely unchanged.
    Dataset, split, features, hyperparameters, thresholds, and XGBoost params
    are identical to Experiment 5. The ONLY change under test is the Stage 2
    target representation.

    Same REAL-DATA TRAINING SAFETY rule: omitting path/models_dir without
    allow_real_data=True returns {"status": "refused"} and trains nothing.
    """
    if not allow_real_data and (path is None or models_dir is None):
        unspecified = [n for n, v in (("path", path), ("models_dir", models_dir)) if v is None]
        return {
            "status": "refused",
            "experiment": EXPERIMENT_6_ID,
            "reason": (
                f"refusing to train: {', '.join(unspecified)} not specified, which would "
                "resolve to the real project's data/artifacts. Pass explicit synthetic "
                "path/models_dir (tests), or allow_real_data=True to deliberately train "
                "on real project data (python -m ml.cli train-two-stage-log-amount)."
            ),
        }

    path = path if path is not None else HISTORICAL_RAINFALL_PATH
    models_dir = models_dir if models_dir is not None else MODELS_DIR

    try:
        series = load_variable_timeseries(TARGET_VARIABLE, path=path)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_6_ID, "reason": str(e)}

    readiness = assess_training_readiness(series, TRAIN_FRAC, VAL_FRAC)
    if not readiness["ready"]:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_6_ID,
            "reason": (
                f"rainfall training window is not scientifically meaningful: "
                f"{readiness['reason']}"
            ),
            "rainfall_readiness": readiness,
            "rainfall_distribution": rainfall_distribution(series),
        }

    try:
        frame, feature_columns = build_supervised_frame(series, n_lags=n_lags)
        frame = add_occurrence_target(frame, wet_threshold=wet_threshold)
        train_df, val_df, test_df = _calendar_split(frame, EXP5_TRAIN_END, EXP5_VAL_END)
    except DataUnavailableError as e:
        return {"status": "blocked", "experiment": EXPERIMENT_6_ID, "reason": str(e)}

    train_wet = wet_rows(train_df, wet_threshold)
    val_wet = wet_rows(val_df, wet_threshold)
    if len(train_wet) < MIN_STAGE2_TRAINING_ROWS:
        return {
            "status": "blocked",
            "experiment": EXPERIMENT_6_ID,
            "reason": (
                f"stage 2 would be fit on {len(train_wet)} wet training day(s), below the "
                f"{MIN_STAGE2_TRAINING_ROWS} needed for a meaningful amount model"
            ),
        }

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    # Stage 1 — occurrence classifier. Identical to Experiment 5: same
    # features, same binary:logistic objective, same params. Completely
    # unaffected by the Stage 2 target transformation.
    stage1 = train_xgboost_baseline(
        X_train, train_df[OCCURRENCE_TARGET], feature_columns,
        X_val, val_df[OCCURRENCE_TARGET], params=STAGE1_PARAMS,
    )

    # Stage 2 — amount given rain, trained on LOG1P-TRANSFORMED targets.
    # Early stopping uses the log-transformed validation wet-day targets.
    # Features are in raw mm (unchanged from Experiment 5).
    stage2_train_target = log1p_transform(train_wet["target"].to_numpy())
    stage2_val_target = log1p_transform(val_wet["target"].to_numpy()) if len(val_wet) else None
    stage2 = train_xgboost_baseline(
        train_wet[feature_columns], stage2_train_target, feature_columns,
        val_wet[feature_columns] if len(val_wet) else None,
        stage2_val_target,
    )

    wet_probability = predict(stage1, X_test, feature_columns)
    # Stage 2 predicts in log-mm; back-transform to mm before combine_stages.
    log_amount = predict(stage2, X_test, feature_columns)
    amount_mm = expm1_inverse(log_amount)
    y_pred = combine_stages(wet_probability, amount_mm, decision_threshold=decision_threshold)

    metrics = regression_metrics(y_test, y_pred)
    naive = naive_persistence_metrics(X_test["lag_1"], y_test)
    segmented = segmented_regression_metrics(y_test, y_pred, wet_threshold)
    occurrence = occurrence_metrics(y_test, y_pred, wet_threshold)
    very_heavy = _very_heavy_segment_metrics(y_test, y_pred, very_heavy_threshold_mm=20.0)

    metadata = {
        "experiment": EXPERIMENT_6_ID,
        "experiment_description": (
            "Experiment 6: two-stage rainfall formulation with log1p-transformed Stage 2 target. "
            "Identical to Experiment 5 in dataset (2001-2024), split (train 2001-2018, val 2019-2021, "
            "test 2022-2024), features (lag_1..7 + day_of_year + month), Stage 1 (binary:logistic), "
            "hyperparameters, and thresholds. The ONLY change: Stage 2 regressor is trained on "
            "log1p(rainfall_mm) and predictions are back-transformed via expm1() before "
            "combine_stages(), so the final forecast is in mm."
        ),
        "variable": TARGET_VARIABLE,
        "task": f"next-day (T+1) forecast of {TARGET_VARIABLE}",
        "unit_of_measure": STANDARD_UNITS.get(TARGET_VARIABLE),
        "stage2_target_transform": "log1p",
        "stage2_inverse_transform": "expm1",
        "formulation": {
            "stage_1": "xgboost binary:logistic — P(rainfall(T+1) > wet_threshold) [unchanged from Exp 5]",
            "stage_2": (
                "xgboost reg:squarederror on log1p(rainfall_mm) — fit on TRAIN-split wet days only; "
                "predictions back-transformed via expm1() before combine_stages()"
            ),
            "combine": (
                f"P(wet) > {decision_threshold} ? max(expm1(stage_2_log_amount), 0) : 0.0"
            ),
            "decision_threshold": decision_threshold,
            "decision_threshold_note": (
                "the standard 0.5 probability boundary, fixed a priori. Not swept, not "
                "selected against the test window, and not tuned."
            ),
            "wet_threshold_mm": wet_threshold,
        },
        "feature_columns": list(feature_columns),
        "n_lags": n_lags,
        "hyperparameters_tuned": False,
        "timing_contract": (
            "identical to Experiments 1, 3, and 5 (ml/features.py): row indexed by the forecast "
            "date, lag_k = rainfall(forecast_date - k) for k>=1, calendar features from the forecast "
            "date. Transformation is applied ONLY to the Stage 2 target, never to features."
        ),
        "model_type": "two xgboost native Boosters (binary:logistic + reg:squarederror on log1p targets)",
        "split_method": "calendar-year boundary split (train_end=2018-12-31, val_end=2021-12-31)",
        "train_date_range": [str(train_df.index.min().date()), str(train_df.index.max().date())],
        "val_date_range": [str(val_df.index.min().date()), str(val_df.index.max().date())],
        "test_date_range": [str(test_df.index.min().date()), str(test_df.index.max().date())],
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_train_wet_stage2": int(len(train_wet)),
        "n_val_wet_stage2": int(len(val_wet)),
        "validation_method": "calendar-year chronological split (train oldest -> val -> test most recent), no shuffling",
        "test_metrics": metrics,
        "test_segmented_metrics": segmented,
        "test_very_heavy_metrics": very_heavy,
        "test_occurrence_metrics": occurrence,
        "naive_persistence_baseline_test_metrics": naive,
        "naive_persistence_baseline_occurrence_metrics": occurrence_metrics(
            y_test, X_test["lag_1"], wet_threshold
        ),
        "source_timeseries": str(path),
    }

    comparisons = {}
    for label, reference in (baseline_metadata_paths or {}).items():
        comparison = compare_to_baseline(metrics, reference)
        if comparison is not None:
            comparisons[label] = comparison
    if comparisons:
        metadata["comparison_to_previous_experiments"] = comparisons

    artifact = save_multi_model_artifact(
        {"stage1_occurrence": stage1, "stage2_amount_log": stage2},
        TARGET_VARIABLE, metadata, models_dir=models_dir,
    )

    return {
        "status": "trained",
        "experiment": EXPERIMENT_6_ID,
        "variable": TARGET_VARIABLE,
        "test_date_range": metadata["test_date_range"],
        "test_metrics": metrics,
        "test_segmented_metrics": segmented,
        "test_very_heavy_metrics": very_heavy,
        "test_occurrence_metrics": occurrence,
        "naive_persistence_baseline_test_metrics": naive,
        "comparison_to_previous_experiments": comparisons,
        **artifact,
    }


def compare_to_baseline(metrics: dict, baseline_metadata_path=None) -> dict:
    """Deltas against a previously persisted run's metadata sidecar.

    Reads the reference metrics from the artifact on disk rather than
    taking hand-copied numbers, so the comparison cannot drift from what
    was actually persisted. Returns None when no reference is given or
    the file is unreadable — a missing comparison is reported as absent,
    never guessed.

    Negative delta = lower error = the new run is better on that metric.
    """
    if baseline_metadata_path is None:
        return None
    baseline_metadata_path = Path(baseline_metadata_path)
    if not baseline_metadata_path.exists():
        return {"status": "unavailable", "reason": f"{baseline_metadata_path} does not exist"}

    try:
        reference = json.loads(baseline_metadata_path.read_text(encoding="utf-8"))
        reference_metrics = reference["test_metrics"]
    except (ValueError, KeyError, OSError) as e:
        return {"status": "unavailable", "reason": f"could not read test_metrics: {e}"}

    deltas = {
        m: round(metrics[m] - reference_metrics[m], 4)
        for m in ("mae", "rmse") if m in metrics and m in reference_metrics
    }
    return {
        "status": "compared",
        "baseline_run_id": reference.get("run_id"),
        "baseline_metadata_path": str(baseline_metadata_path),
        "baseline_test_metrics": reference_metrics,
        "delta_vs_baseline": deltas,
        "delta_convention": "this run minus baseline; negative = lower error = improvement",
        "same_test_window": reference.get("test_date_range"),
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
