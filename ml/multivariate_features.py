"""Multivariate lag framing for the T+1 rainfall forecast (Experiment 2).

`ml/features.py` is left UNTOUCHED: it is the single-variable framing that
Experiment 1 (the reported rainfall baseline, run 20260815T053427168308Z)
was trained with, and Experiment 1 is a frozen point of comparison. This
module is the additive multivariate counterpart — the SAME framing, same
lag depth, same calendar features, same row set — extended with lags of
observed covariates (maximum temperature, relative humidity).

TIMING CONTRACT
---------------
A row is indexed by the date being forecast. Writing that date as T+1
(so "T" is the last fully observed day, matching the wording of the
experiment brief):

    row index      = T+1
    target         = rainfall(T+1)
    <var>_lag_k    = <var>(T+1-k)   for k = 1..n_lags

so `<var>_lag_1` is the observation on T itself, and `<var>_lag_7` is
T-6. Every feature is therefore drawn from T or earlier — the target is
the only value from T+1, and no covariate is ever read at its own
forecast date. Calendar features (day_of_year, month) derive from the
forecast date, which is legitimate: which day of the year we are
predicting is known in advance and reveals nothing about rainfall.

This is exactly `ml/features.py`'s row convention, which is why the two
experiments produce an identical index and identical targets and are
directly comparable observation-for-observation.
"""
import pandas as pd

from ml.exceptions import DataUnavailableError
from ml.features import N_LAGS_DEFAULT

# Column-name prefix per input series. `maximum_temperature_*` keeps the
# full source name rather than shortening to `temperature_*`: the project
# rule (docs/DECISIONS.md) is that IMD MaxT must never be described as
# mean/average temperature, and there is a separate, unrelated
# `temperature` series (ERA5-Land 2m) in the same directory.
TARGET_VARIABLE = "rainfall"
COVARIATE_ORDER = ("maximum_temperature", "humidity")


def build_multivariate_supervised_frame(frame: pd.DataFrame, target_column: str = TARGET_VARIABLE,
                                        n_lags: int = N_LAGS_DEFAULT) -> tuple:
    """Reframes an aligned multi-variable daily frame into
    (supervised_frame, feature_columns).

    `frame` must be indexed by date (one row per calendar day, gapless —
    produced by `ml.dataset.align_daily_series`) with one column per
    variable. Lag columns are named `<variable>_lag_<k>` and are ordered
    variable-major, target variable first, so the feature contract is
    explicit and stable across runs rather than dependent on dict
    ordering.

    Only `.shift(k)` with k >= 1 is used; nothing in this function reads
    forward in time except the target, which IS the row's own value at
    the forecast date.
    """
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("frame must have a DatetimeIndex")
    if target_column not in frame.columns:
        raise ValueError(f"target column {target_column!r} not in frame columns {list(frame.columns)}")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("frame must be sorted chronologically before lagging")

    # Target variable first, then the remaining columns in frame order —
    # a deterministic, inspectable ordering.
    variables = [target_column] + [c for c in frame.columns if c != target_column]

    out = pd.DataFrame({"target": frame[target_column]})
    for variable in variables:
        for lag in range(1, n_lags + 1):
            out[f"{variable}_lag_{lag}"] = frame[variable].shift(lag)
    out["day_of_year"] = out.index.dayofyear
    out["month"] = out.index.month

    out = out.dropna()
    if out.empty:
        raise DataUnavailableError(
            f"aligned frame has {len(frame)} observations, not enough to form "
            f"{n_lags} lag(s) plus at least one complete training row"
        )

    feature_columns = [
        f"{variable}_lag_{lag}" for variable in variables for lag in range(1, n_lags + 1)
    ] + ["day_of_year", "month"]
    return out, feature_columns
