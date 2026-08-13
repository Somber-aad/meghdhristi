"""TEST-FIXTURE UTILITIES ONLY — never imported outside ml/tests/.

Generates a synthetic daily series purely to exercise the baseline ML
pipeline's mechanics (feature framing, chronological split, XGBoost
training/eval, persistence) end to end. This is NOT real climate data
and must never be mistaken for it — see docs/DECISIONS.md's prohibition
on fabricating production training data. Mirrors the labeling
convention used by digital_twin/testing.py's synthetic grid.
"""
import numpy as np
import pandas as pd

TEST_FIXTURE_VARIABLE = "TEST_FIXTURE_synthetic_variable"


def make_synthetic_daily_series(n_days: int = 200, start: str = "2020-01-01", seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_days, freq="D")
    seasonal = 10 + 5 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
    noise = rng.normal(0, 1.0, n_days)
    values = seasonal + noise
    return pd.Series(values, index=idx, name=TEST_FIXTURE_VARIABLE)


def write_synthetic_csv(path, n_days: int = 200, start: str = "2020-01-01", seed: int = 42) -> pd.Series:
    """Writes a synthetic series to `path` in the ml/dataset.py contract
    shape (columns: date, value) — for tests that need to exercise
    load_variable_timeseries() against a real file on disk.
    """
    series = make_synthetic_daily_series(n_days, start, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()}).to_csv(path, index=False)
    return series
