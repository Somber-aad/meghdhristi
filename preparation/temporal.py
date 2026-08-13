"""Generic temporal alignment helper.

No currently-available real Phase 1 dataset has a time dimension (the
only real raw data is the static Mumbai boundary), so this is validated
with a synthetic fixture in tests/. Kept ready for rainfall/temperature/
humidity/soil-moisture once their raw data actually exists.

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
