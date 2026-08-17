"""Baseline-ML dataset contract.

Defines the ONE input shape the ml/ pipeline accepts: a prepared daily
time series per variable, produced by a future `preparation/` pipeline
(none exists yet for any time-varying variable — see
docs/DATA_SOURCES.md). This module never acquires, downloads, or
fabricates that input; it only loads and validates it if present.

Contract, per variable:
  data/processed/timeseries/<variable>.csv
    columns: date (ISO 8601, one row per calendar day, no gaps),
             value (float, standard unit per preparation/units.py)

Only variables that are (a) approved (digital_twin.models.
APPROVED_VARIABLES) and (b) genuinely time-varying at daily resolution
are valid forecasting targets for this baseline. elevation_dem and
population are static rasters, not daily series. flood_events_extent is
a sparse event label, not a continuous daily series — a legitimate
target for the future hazard-labeling phase, not this baseline.
"""
from pathlib import Path

import pandas as pd

from ml.exceptions import DataUnavailableError
from preparation.quality import detect_duplicate_timestamps, missing_value_report

FORECASTABLE_VARIABLES = ("rainfall", "temperature", "humidity", "soil_moisture")

# Variables that are valid *predictors* but not forecasting targets of
# this baseline. maximum_temperature is a real prepared daily series
# (IMD MaxT — see data/processed/timeseries/maximum_temperature.csv.meta.json)
# but is deliberately absent from FORECASTABLE_VARIABLES: nothing in the
# project forecasts it, and adding it there would silently widen what
# `report_status()` and `python -m ml.cli train` accept as a target.
COVARIATE_VARIABLES = ("rainfall", "temperature", "maximum_temperature", "humidity", "soil_moisture")

TIMESERIES_DIR = Path("data/processed/timeseries")

# Below this many daily observations there isn't enough history to form
# lag features AND hold out a meaningful chronological validation/test
# split (see ml/split.py). Deliberately conservative for a first baseline.
MIN_OBSERVATIONS = 60


def timeseries_path(variable: str, base_dir: Path = TIMESERIES_DIR) -> Path:
    return base_dir / f"{variable}.csv"


def load_variable_timeseries(variable: str, path: Path = None) -> pd.Series:
    """Loads and validates a prepared daily time series for `variable`.

    Raises DataUnavailableError (never fabricates or silently repairs
    data) if the file doesn't exist, is malformed, has duplicate dates,
    contains missing values, or is too short to train on.
    """
    if variable not in FORECASTABLE_VARIABLES:
        raise ValueError(
            f"'{variable}' is not a supported forecasting variable; "
            f"supported: {sorted(FORECASTABLE_VARIABLES)}"
        )
    return _load_validated_series(variable, path)


def load_covariate_timeseries(variable: str, path: Path = None) -> pd.Series:
    """Loads a prepared daily series to be used as a PREDICTOR.

    Same file contract and same validation as `load_variable_timeseries`
    (one shared implementation — `_load_validated_series`); the only
    difference is the accepted variable set, which additionally allows
    variables the project never forecasts but does observe, e.g.
    maximum_temperature.
    """
    if variable not in COVARIATE_VARIABLES:
        raise ValueError(
            f"'{variable}' is not a supported covariate variable; "
            f"supported: {sorted(COVARIATE_VARIABLES)}"
        )
    return _load_validated_series(variable, path)


def _load_validated_series(variable: str, path: Path = None) -> pd.Series:
    """Shared loader/validator behind both public entry points. Never
    fabricates or silently repairs data: any contract violation raises
    DataUnavailableError.
    """
    path = path or timeseries_path(variable)
    if not path.exists():
        raise DataUnavailableError(
            f"No prepared daily time series for '{variable}' at {path}. "
            "Phase 2 preparation has not produced this file yet — see "
            "docs/DATA_SOURCES.md for the acquisition blocker."
        )

    df = pd.read_csv(path)
    if "date" not in df.columns or "value" not in df.columns:
        raise DataUnavailableError(
            f"{path} does not match the dataset contract (expected "
            f"columns 'date','value', found {list(df.columns)})"
        )

    dupes = detect_duplicate_timestamps(df["date"].tolist())
    if dupes:
        raise DataUnavailableError(
            f"{path} has duplicate dates ({dupes[:5]}...) — not safe to "
            "train on without a defined deduplication rule upstream."
        )

    missing = missing_value_report(df["value"].to_numpy())
    if missing["missing_cells"] > 0:
        raise DataUnavailableError(
            f"{path} has {missing['missing_cells']} missing value(s) "
            f"({missing['missing_pct']}%) — gap-filling is a preparation-"
            "stage decision, not made here."
        )

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    series = pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(df["date"]), name=variable)

    if len(series) < MIN_OBSERVATIONS:
        raise DataUnavailableError(
            f"{path} has only {len(series)} observations; need at least "
            f"{MIN_OBSERVATIONS} for lag features plus a chronological "
            "train/val/test split."
        )

    return series


def align_daily_series(series_by_name: dict) -> pd.DataFrame:
    """Aligns several already-validated daily series onto ONE shared
    calendar, or refuses.

    Alignment is by INTERSECTION of dates, so a multivariate row can only
    exist where every variable was actually observed. The intersection is
    then required to be a gapless daily calendar: a lag/shift is
    positional, so a hole in the middle would silently mis-date every lag
    that crosses it (the same reasoning as ml/feature_matrix.py's
    gapless-calendar check).

    Returns a DataFrame indexed by date with one column per input name,
    in the caller's key order. Raises DataUnavailableError rather than
    filling, interpolating, or dropping anything silently.
    """
    if not series_by_name:
        raise ValueError("series_by_name must not be empty")

    for name, series in series_by_name.items():
        if not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError(f"series '{name}' must have a DatetimeIndex")

    indexes = [pd.DatetimeIndex(s.index) for s in series_by_name.values()]
    common = indexes[0]
    for index in indexes[1:]:
        common = common.intersection(index)
    common = common.sort_values()

    if len(common) == 0:
        ranges = {n: (str(s.index.min().date()), str(s.index.max().date()))
                  for n, s in series_by_name.items()}
        raise DataUnavailableError(
            f"no overlapping dates across {sorted(series_by_name)}; per-variable "
            f"date ranges: {ranges}"
        )

    expected = pd.date_range(common[0], common[-1], freq="D")
    if len(common) != len(expected):
        gaps = expected.difference(common)
        raise DataUnavailableError(
            f"the dates common to {sorted(series_by_name)} are not a gapless daily "
            f"calendar: {len(common)} of {len(expected)} days present between "
            f"{common[0].date()} and {common[-1].date()}; first missing "
            f"{[str(d.date()) for d in gaps[:5]]} — a positional lag would silently "
            "cross the gap and mis-date every feature"
        )

    frame = pd.DataFrame({name: series.reindex(common) for name, series in series_by_name.items()})
    frame.index.name = "date"

    if frame.isna().any().any():
        raise DataUnavailableError(
            "aligned frame contains missing values after intersection — "
            "gap-filling is a preparation-stage decision, not made here."
        )

    if len(frame) < MIN_OBSERVATIONS:
        raise DataUnavailableError(
            f"only {len(frame)} dates are common to {sorted(series_by_name)}; need at "
            f"least {MIN_OBSERVATIONS} for lag features plus a chronological split."
        )

    return frame
