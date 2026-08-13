"""Generic temporal alignment helpers.

Now exercised against real data: `align_to_daily` aggregates real
ERA5-Land hourly t2m/d2m to daily (see prepare_era5_land_humidity.py),
and rainfall/maximum_temperature arrive daily already. Still validated
with synthetic fixtures in tests/ — real project data is never read by
the test suite.

MVP target temporal resolution: DAILY, matching IMD's daily gridded
rainfall/temperature products (the project's primary intended sources —
see docs/DATA_SOURCES.md). Reasoning: rainfall/temperature are the
approved variables with the best-documented free daily products; finer
sources (ERA5-Land, hourly) aggregate down to daily; coarser sources
(MOSDAC SWI, 3-day composite) hold constant across the gap via forward-
fill rather than being interpolated. This is provisional pending
inspection of real files once IMD access or ERA5-Land credentials exist.
"""
import pandas as pd


def align_to_daily(series: pd.Series, method: str = "mean") -> pd.Series:
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")
    resampler = series.resample("D")
    if method == "mean":
        return resampler.mean()
    if method == "sum":
        return resampler.sum()
    if method == "ffill":
        return resampler.ffill()
    raise ValueError(f"Unsupported method: {method}")


def contiguous_periods(dates) -> list:
    """Collapse daily dates into contiguous `[start, end]` ISO ranges.

    Used to report which dates a variable holds that did NOT survive the
    common-date intersection. Listing them individually would be
    unreadable at multi-year scale (thousands of rows) and easy to skim
    past — the point is that discarded coverage stays visible, so it is
    summarized rather than truncated or dropped.
    """
    ordered = sorted(pd.DatetimeIndex(dates).unique())
    if not len(ordered):
        return []

    periods, start, previous = [], ordered[0], ordered[0]
    for current in ordered[1:]:
        if (current - previous).days > 1:
            periods.append([str(start.date()), str(previous.date())])
            start = current
        previous = current
    periods.append([str(start.date()), str(previous.date())])
    return periods
