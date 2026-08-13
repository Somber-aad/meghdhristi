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
