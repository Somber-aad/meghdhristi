"""Read-only cross-experiment comparison.

Regenerates each persisted run's TEST-window predictions from its own
saved booster(s) and its own recorded feature contract, then scores every
run the same way — aggregate MAE/RMSE, errors segmented by rainfall
regime, and occurrence (rain / no rain) verification.

Nothing here trains, tunes, or writes a model artifact. It exists
because aggregate MAE/RMSE alone could not explain why Experiments 1 and
2 both lost to naive persistence; the segmented and occurrence views
answered that in one run, and the answer needs to be reproducible rather
than quoted from a one-off script.

Runs are identified by the `experiment` field in their metadata sidecar,
which determines how the feature frame is rebuilt. A run whose framing
this module doesn't recognise is reported as such — never scored with a
guessed feature contract.
"""
import json
from pathlib import Path

import xgboost as xgb

from ml.dataset import (
    TIMESERIES_DIR,
    align_daily_series,
    load_covariate_timeseries,
    load_variable_timeseries,
    timeseries_path,
)
from ml.evaluate import occurrence_metrics, regression_metrics, segmented_regression_metrics
from ml.features import build_supervised_frame
from ml.multivariate_features import COVARIATE_ORDER, TARGET_VARIABLE, build_multivariate_supervised_frame
from ml.persistence import MODELS_DIR
from ml.pipeline import (
    EXPERIMENT_1_ID,
    EXPERIMENT_2_ID,
    EXPERIMENT_3_ID,
    EXPERIMENT_5_ID,
    EXPERIMENT_6_ID,
    TRAIN_FRAC,
    VAL_FRAC,
)
from ml.rainfall_profile import WET_DAY_THRESHOLD_MM
from ml.split import chronological_split
from ml.train import predict
from ml.two_stage import DECISION_THRESHOLD, combine_stages, expm1_inverse

# The lag-1 rainfall column, whose value IS the naive persistence
# forecast. Named differently by the two framings; resolved explicitly
# rather than by feature position, so a reordered feature contract can
# never silently turn some other column into "the baseline".
NAIVE_PERSISTENCE_COLUMNS = ("lag_1", f"{TARGET_VARIABLE}_lag_1")


def _naive_column(test_df) -> str:
    for column in NAIVE_PERSISTENCE_COLUMNS:
        if column in test_df.columns:
            return column
    raise KeyError(
        f"no lag-1 rainfall column found (looked for {list(NAIVE_PERSISTENCE_COLUMNS)}); "
        "cannot compute the naive persistence baseline"
    )


def _load_booster(path) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def _univariate_test_frame(n_lags, timeseries_dir):
    series = load_variable_timeseries(TARGET_VARIABLE, path=timeseries_path(TARGET_VARIABLE, timeseries_dir))
    frame, feature_columns = build_supervised_frame(series, n_lags=n_lags)
    return chronological_split(frame, TRAIN_FRAC, VAL_FRAC)[2], feature_columns


def _multivariate_test_frame(n_lags, timeseries_dir):
    aligned = align_daily_series({
        TARGET_VARIABLE: load_variable_timeseries(
            TARGET_VARIABLE, path=timeseries_path(TARGET_VARIABLE, timeseries_dir)),
        **{c: load_covariate_timeseries(c, path=timeseries_path(c, timeseries_dir))
           for c in COVARIATE_ORDER},
    })
    frame, feature_columns = build_multivariate_supervised_frame(aligned, n_lags=n_lags)
    return chronological_split(frame, TRAIN_FRAC, VAL_FRAC)[2], feature_columns


def _historical_test_frame(n_lags, source_path, test_date_range):
    """Reconstructs the Experiment 5 test frame from its stored date range.

    Experiment 5 uses calendar-year boundaries rather than row-count
    fractions, so the test window cannot be recovered by applying
    TRAIN_FRAC/VAL_FRAC to the expanded historical series (doing so
    would produce a different, incorrect split). Instead, the recorded
    test_date_range is used to slice the supervised frame directly.
    """
    from pathlib import Path
    path = Path(source_path)
    series = load_variable_timeseries(TARGET_VARIABLE, path=path)
    frame, feature_columns = build_supervised_frame(series, n_lags=n_lags)
    start, end = test_date_range
    test_df = frame.loc[start:end]
    return test_df, feature_columns


def test_predictions(run_dir, timeseries_dir=TIMESERIES_DIR) -> dict:
    """Rebuilds one persisted run's test-window predictions.

    The feature frame is rebuilt from the SOURCE SERIES using the framing
    the run recorded, then the run's own saved booster(s) are applied —
    so this reproduces what the run actually scored rather than trusting
    the metrics it wrote down. (The reproduced aggregate metrics are
    compared against the recorded ones by `compare_runs`, which surfaces
    any mismatch instead of silently preferring one.)
    """
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "model.meta.json").read_text(encoding="utf-8"))
    experiment = metadata.get("experiment", EXPERIMENT_1_ID)
    n_lags = metadata.get("n_lags", 7)

    if experiment in (EXPERIMENT_5_ID, EXPERIMENT_6_ID):
        # Both experiments use calendar-year boundaries stored in metadata.
        source_path = metadata.get("source_timeseries")
        recorded_range = metadata.get("test_date_range")
        if not source_path or not recorded_range:
            raise ValueError(
                f"Experiment 5/6 metadata at {run_dir} is missing "
                "'source_timeseries' or 'test_date_range' needed to reconstruct "
                "the test frame."
            )
        test_df, feature_columns = _historical_test_frame(n_lags, source_path, recorded_range)
    elif experiment == EXPERIMENT_2_ID:
        test_df, feature_columns = _multivariate_test_frame(n_lags, timeseries_dir)
    else:
        test_df, feature_columns = _univariate_test_frame(n_lags, timeseries_dir)

    if experiment in (EXPERIMENT_3_ID, EXPERIMENT_5_ID, EXPERIMENT_6_ID):
        paths = metadata["model_paths"]
        threshold = metadata.get("formulation", {}).get("decision_threshold", DECISION_THRESHOLD)
        wet_probability = predict(_load_booster(paths["stage1_occurrence"]),
                                  test_df[feature_columns], feature_columns)
        # For Experiment 6, Stage 2 was trained on log1p targets; predictions
        # must be back-transformed via expm1() before combine_stages().
        stage2_key = "stage2_amount_log" if experiment == EXPERIMENT_6_ID else "stage2_amount"
        log_amount = predict(_load_booster(paths[stage2_key]),
                             test_df[feature_columns], feature_columns)
        if experiment == EXPERIMENT_6_ID:
            amount = expm1_inverse(log_amount)
        else:
            amount = log_amount
        y_pred = combine_stages(wet_probability, amount, decision_threshold=threshold)
    else:
        y_pred = predict(_load_booster(metadata["model_path"]),
                         test_df[feature_columns], feature_columns)

    return {
        "experiment": experiment,
        "run_id": metadata.get("run_id", run_dir.name),
        "index": test_df.index,
        "y_true": test_df["target"].to_numpy(),
        "y_pred": y_pred,
        "naive": test_df[_naive_column(test_df)].to_numpy(),
        "recorded_test_metrics": metadata.get("test_metrics"),
        "recorded_test_date_range": metadata.get("test_date_range"),
        "n_features": len(feature_columns),
    }


def score(y_true, y_pred, wet_threshold: float = WET_DAY_THRESHOLD_MM) -> dict:
    return {
        "aggregate": regression_metrics(y_true, y_pred),
        "segmented": segmented_regression_metrics(y_true, y_pred, wet_threshold),
        "occurrence": occurrence_metrics(y_true, y_pred, wet_threshold),
    }


def compare_runs(run_dirs, models_dir=MODELS_DIR, timeseries_dir=TIMESERIES_DIR,
                 wet_threshold: float = WET_DAY_THRESHOLD_MM) -> dict:
    """Scores several persisted runs plus the naive persistence baseline
    on the same test window, the same way.

    `run_dirs` may be run ids (resolved under `models_dir/rainfall/`) or
    paths. Refuses to compare runs that were scored on DIFFERENT test
    windows: metrics from different windows are not comparable, and
    quietly tabulating them side by side would be the easiest possible
    way to report a false improvement.

    Two window checks, because they catch different mistakes. Every run
    is REGENERATED against one shared source series, so their rebuilt
    windows agree by construction — that check only catches differing lag
    depths. The one that matters compares each run's RECORDED
    test_date_range: a run originally trained on a different or shorter
    series carries a different window in its metadata, and regenerating
    it here would silently score it on data it never saw.
    """
    resolved = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        if not run_dir.exists():
            run_dir = Path(models_dir) / TARGET_VARIABLE / str(run_dir)
        if not run_dir.exists():
            return {"status": "unavailable", "reason": f"run directory not found: {run_dir}"}
        resolved.append(run_dir)

    runs = [test_predictions(run_dir, timeseries_dir=timeseries_dir) for run_dir in resolved]

    recorded_windows = {tuple(r["recorded_test_date_range"]) for r in runs
                        if r["recorded_test_date_range"]}
    if len(recorded_windows) > 1:
        return {
            "status": "not_comparable",
            "reason": "runs recorded different test windows at training time, so they were not "
                      "scored on the same observations and their metrics cannot be compared "
                      f"directly: {sorted(recorded_windows)}",
        }

    rebuilt_windows = {(str(r["index"].min().date()), str(r["index"].max().date()), len(r["index"]))
                       for r in runs}
    if len(rebuilt_windows) > 1:
        return {
            "status": "not_comparable",
            "reason": "runs regenerate to different test windows (differing lag depth or "
                      f"framing); their metrics cannot be compared directly: {sorted(rebuilt_windows)}",
        }

    reference = runs[0]
    y_true = reference["y_true"]

    report = {
        "status": "compared",
        "test_window": {
            "start": str(reference["index"].min().date()),
            "end": str(reference["index"].max().date()),
            "n": int(len(y_true)),
            "n_wet_days": int((y_true > wet_threshold).sum()),
            "n_dry_days": int((y_true <= wet_threshold).sum()),
            "max_mm": round(float(y_true.max()), 4),
        },
        "wet_threshold_mm": wet_threshold,
        "runs": {},
        "naive_persistence": score(y_true, reference["naive"], wet_threshold),
    }

    for run in runs:
        reproduced = regression_metrics(y_true, run["y_pred"])
        recorded = run["recorded_test_metrics"]
        report["runs"][run["experiment"]] = {
            "run_id": run["run_id"],
            "n_features": run["n_features"],
            **score(y_true, run["y_pred"], wet_threshold),
            "recorded_test_metrics": recorded,
            "reproduces_recorded_metrics": (
                None if recorded is None
                else bool(reproduced["mae"] == recorded["mae"] and reproduced["rmse"] == recorded["rmse"])
            ),
        }

    return report


def default_run_dirs(models_dir=MODELS_DIR) -> list:
    """Every persisted rainfall run, oldest first — run ids are UTC
    timestamps, so lexicographic order is chronological.
    """
    rainfall_dir = Path(models_dir) / TARGET_VARIABLE
    if not rainfall_dir.exists():
        return []
    return sorted(d for d in rainfall_dir.iterdir() if (d / "model.meta.json").exists())
