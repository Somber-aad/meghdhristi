"""Feature/target framing for the XGBoost baseline: lag features plus
calendar features, reframed as supervised learning for a T+1 (next-day)
forecast of the same variable.

Generic and source-agnostic — works on any clean daily pd.Series,
real or synthetic (see ml/tests/ for the synthetic proof).
"""
import pandas as pd

from ml.exceptions import DataUnavailableError

N_LAGS_DEFAULT = 7


def build_supervised_frame(series: pd.Series, n_lags: int = N_LAGS_DEFAULT) -> tuple:
    """Reframes a daily series into (frame, feature_columns).

    `frame["target"]` at date t is `series[t]`. `frame["lag_k"]` at date
    t is `series[t-k]` — the forecast is made using only information
    available strictly before t, so lag_1 is the most recent known
    value. Calendar features (day_of_year, month) are derived from the
    target date itself, which is legitimate (the forecast date is always
    known in advance) and not a leak of the target value.

    Returns (frame, feature_columns) so callers have an explicit,
    inspectable feature/target contract rather than implicit column
    ordering.
    """
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")

    frame = pd.DataFrame({"target": series})
    for lag in range(1, n_lags + 1):
        frame[f"lag_{lag}"] = series.shift(lag)
    frame["day_of_year"] = frame.index.dayofyear
    frame["month"] = frame.index.month

    frame = frame.dropna()
    if frame.empty:
        raise DataUnavailableError(
            f"series has {len(series)} observations, not enough to form "
            f"{n_lags} lag(s) plus at least one complete training row"
        )

    feature_columns = [f"lag_{lag}" for lag in range(1, n_lags + 1)] + ["day_of_year", "month"]
    return frame, feature_columns
