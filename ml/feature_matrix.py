"""Multi-variable feature matrix for the next-day (T+1) rainfall baseline.

Distinct from `ml/features.py`, which is left UNTOUCHED: that module is the
single-variable lag framing already wired into `ml/pipeline.py`'s training
path, and the first rainfall baseline specification in docs/ML_BASELINE.md
is written against it. This module is a separate, additive artifact builder
for the 2023-2024 multi-source dataset (rainfall + maximum temperature +
humidity), producing a CSV for inspection before any training decision. It
is never called by `ml.pipeline.run()`.

TIMING CONTRACT (the whole point of this module)
------------------------------------------------
For a feature row dated T:

    FEATURES(T)  ->  target_rainfall_t1 = rainfall(T + 1)

Every feature may use only information available at or before T. T itself
IS allowed: when forecasting T+1, day T is complete and observed. The
target is the ONLY value deliberately taken from T+1.

Consequences enforced here:
- lags use `.shift(k)` with k >= 1 (strictly backward)
- rolling windows are TRAILING and right-aligned (pandas default), ending
  at and including T -- never centered, never forward-looking
- calendar features derive from T (the row's own date), never from T+1;
  the forecast date's calendar position is known in advance, but this
  module keeps the convention that the ROW is dated T so features and
  target are unambiguous
- the target is the only `.shift(-1)` in the file

Verified by `ml/tests/test_feature_matrix.py`'s leakage regression test,
which perturbs a future value and asserts every earlier feature row is
byte-identical.
"""
import calendar as _calendar
from pathlib import Path

import numpy as np
import pandas as pd

from ml.exceptions import DataUnavailableError

TIMESERIES_DIR = Path("data/processed/timeseries")
DEFAULT_INPUT = TIMESERIES_DIR / "mumbai_climate_daily_2023_2024.csv"
DEFAULT_OUTPUT = TIMESERIES_DIR / "mumbai_climate_daily_2023_2024_features.csv"

# Source columns in the unified daily dataset.
RAINFALL_COL = "rainfall_mm"
TEMPERATURE_COL = "maximum_temperature_c"
HUMIDITY_COL = "relative_humidity_pct"
SOURCE_COLUMNS = (RAINFALL_COL, TEMPERATURE_COL, HUMIDITY_COL)

LAGS = (1, 2, 3, 7)
ROLLING_WINDOWS = (3, 7)
MAX_LOOKBACK = max(max(LAGS), max(ROLLING_WINDOWS))  # 7 days of history required

TARGET_COL = "target_rainfall_t1"

# Feature-name prefix per source column. NOTE ON `temperature_*`: these
# features derive from `maximum_temperature_c` -- IMD's daily MAXIMUM
# temperature -- NOT from a daily mean and NOT from ERA5-Land's 2m
# temperature series (data/processed/timeseries/temperature.csv, which is
# a separate, unmodified dataset). The project rule that MaxT must never
# be *described* as mean/average temperature (docs/DECISIONS.md) is
# preserved by stating the provenance here and in the output metadata;
# the short prefix is a column-naming shorthand, not a claim about what
# the variable measures.
LAG_PREFIXES = {
    RAINFALL_COL: "rainfall",
    TEMPERATURE_COL: "temperature",
    HUMIDITY_COL: "humidity",
}


def days_in_year(year: int) -> int:
    return 366 if _calendar.isleap(year) else 365


def feature_columns() -> list:
    """The deterministic feature-column order (excludes `date` and the
    target). Declared as data rather than derived from the frame, so the
    contract is inspectable and stable across runs.
    """
    columns = list(SOURCE_COLUMNS)
    for source in SOURCE_COLUMNS:
        prefix = LAG_PREFIXES[source]
        columns += [f"{prefix}_lag_{lag}" for lag in LAGS]
    columns += [f"rainfall_rolling_sum_{w}" for w in ROLLING_WINDOWS]
    columns += [f"rainfall_rolling_mean_{w}" for w in ROLLING_WINDOWS]
    columns += ["month", "day_of_year", "sin_day_of_year", "cos_day_of_year"]
    return columns


def all_columns() -> list:
    return ["date"] + feature_columns() + [TARGET_COL]


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Builds the full feature matrix from a daily unified dataset.

    `df` must have a `date` column plus the three source columns, one row
    per calendar day, chronologically sortable. Returns a frame with ALL
    input dates preserved (structural nulls included) -- separating
    structural from genuine nulls is `classify_rows()`'s job, so this
    function never silently drops a row.
    """
    for column in ("date",) + SOURCE_COLUMNS:
        if column not in df.columns:
            raise DataUnavailableError(f"input is missing required column {column!r}")

    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])

    if frame["date"].duplicated().any():
        dupes = frame.loc[frame["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d").tolist()
        raise DataUnavailableError(f"input has duplicate dates: {dupes[:5]}")

    # Chronological ordering is a precondition for every shift/rolling
    # below. Sorting here (rather than assuming) makes the guarantee
    # explicit; a reordered input can otherwise silently produce lags
    # that reach forward in time.
    frame = frame.sort_values("date").reset_index(drop=True)

    expected = pd.date_range(frame["date"].iloc[0], frame["date"].iloc[-1], freq="D")
    if len(frame) != len(expected):
        raise DataUnavailableError(
            f"input is not a gapless daily calendar: {len(frame)} rows present, "
            f"{len(expected)} expected from {frame['date'].iloc[0].date()} to "
            f"{frame['date'].iloc[-1].date()} — a positional shift() would silently "
            "cross the gap and mis-date every lag"
        )

    out = pd.DataFrame({"date": frame["date"]})
    for column in SOURCE_COLUMNS:
        out[column] = frame[column].to_numpy()

    # (A/B/C) Lags — strictly backward, k >= 1.
    for source in SOURCE_COLUMNS:
        prefix = LAG_PREFIXES[source]
        for lag in LAGS:
            out[f"{prefix}_lag_{lag}"] = frame[source].shift(lag)

    # (D) Rolling — TRAILING windows ending at and including T. pandas'
    # `.rolling(w)` is right-aligned by default (window covers T-w+1..T);
    # `center=True` would leak future values and is never used.
    # min_periods=w so a partially-filled warm-up window is NaN rather
    # than a quietly-shorter sum/mean.
    for window in ROLLING_WINDOWS:
        rolling = frame[RAINFALL_COL].rolling(window=window, min_periods=window)
        out[f"rainfall_rolling_sum_{window}"] = rolling.sum()
        out[f"rainfall_rolling_mean_{window}"] = rolling.mean()

    # (E) Calendar features — derived from T (the row's own date).
    day_of_year = out["date"].dt.dayofyear
    out["month"] = out["date"].dt.month.astype("int64")
    out["day_of_year"] = day_of_year.astype("int64")

    # Cyclical encoding. The annual period is the row's OWN year length
    # (365 or 366) rather than a fixed constant: the dataset genuinely
    # spans a leap year (2024), and a fixed 365 period would map
    # 2024-12-31 (day 366) onto exactly the same phase as day 1, folding
    # two calendar-distinct days together. Using the real year length
    # makes the cycle close correctly in both leap and non-leap years.
    # No prior project convention existed for cyclical encoding
    # (ml/features.py uses raw day_of_year/month only) — this establishes
    # one, with the reasoning recorded rather than assumed.
    period = out["date"].dt.year.map(days_in_year).astype("float64")
    angle = 2.0 * np.pi * day_of_year.astype("float64") / period
    out["sin_day_of_year"] = np.sin(angle)
    out["cos_day_of_year"] = np.cos(angle)

    # (F) Target — the ONLY forward-looking value in this module.
    out[TARGET_COL] = frame[RAINFALL_COL].shift(-1)

    return out[all_columns()]


def classify_rows(matrix: pd.DataFrame) -> dict:
    """Separates the two kinds of null rows (Part 8).

    STRUCTURAL nulls are an arithmetic consequence of the framing itself:
    the first `MAX_LOOKBACK` rows cannot have a 7-day lag/window, and the
    final row has no T+1 to be the target. They are expected, removable,
    and fully accounted for.

    GENUINE source-data nulls come from a missing observation in the
    underlying climate data. They are NOT removable silently — they are
    reported by date and variable so the gap stays visible and can be
    re-acquired.

    Returns index arrays plus a per-date report.
    """
    n = len(matrix)
    if n == 0:
        return {"structural_index": [], "genuine_gap_index": [], "usable_index": [],
                "genuine_gaps": {}, "n_structural": 0, "n_genuine_gap": 0, "n_usable": 0}

    positions = np.arange(n)

    # Structural: insufficient history, or no T+1 available.
    warmup = positions < MAX_LOOKBACK
    final_row = positions == (n - 1)
    structural = warmup | final_row

    # Genuine: a source observation this row depends on is missing.
    # A row at T depends on the source values at T-MAX_LOOKBACK..T, plus
    # rainfall at T+1 for the target.
    source_missing = matrix[list(SOURCE_COLUMNS)].isna().any(axis=1).to_numpy()
    depends_on_missing = np.zeros(n, dtype=bool)
    for offset in range(0, MAX_LOOKBACK + 1):
        shifted = np.zeros(n, dtype=bool)
        if offset == 0:
            shifted = source_missing
        else:
            shifted[offset:] = source_missing[:-offset]
        depends_on_missing |= shifted

    target_missing = matrix[TARGET_COL].isna().to_numpy()
    genuine = (depends_on_missing | target_missing) & ~structural

    usable = ~structural & ~genuine

    genuine_gaps = {}
    for position in positions[genuine]:
        date = matrix["date"].iloc[position]
        # Which source dates in this row's dependency window are missing.
        window_start = max(0, position - MAX_LOOKBACK)
        window = matrix.iloc[window_start:position + 1]
        missing_here = {}
        for column in SOURCE_COLUMNS:
            bad_dates = window.loc[window[column].isna(), "date"]
            if len(bad_dates):
                missing_here[column] = [d.strftime("%Y-%m-%d") for d in bad_dates]
        if target_missing[position]:
            missing_here[TARGET_COL] = ["rainfall at T+1 is missing"]
        genuine_gaps[date.strftime("%Y-%m-%d")] = missing_here

    return {
        "structural_index": positions[structural].tolist(),
        "genuine_gap_index": positions[genuine].tolist(),
        "usable_index": positions[usable].tolist(),
        "genuine_gaps": genuine_gaps,
        "n_structural": int(structural.sum()),
        "n_genuine_gap": int(genuine.sum()),
        "n_usable": int(usable.sum()),
    }


def supervised_matrix(matrix: pd.DataFrame) -> tuple:
    """The final supervised matrix: structural nulls removed (accounted
    for), genuine-gap rows removed but REPORTED. Returns (frame, report).
    """
    classification = classify_rows(matrix)
    usable = matrix.iloc[classification["usable_index"]].reset_index(drop=True)
    return usable, classification


def run(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> dict:
    """Builds and writes the feature matrix. Read-only with respect to
    every other project artifact: it reads one prepared CSV and writes
    one features CSV plus its metadata sidecar. Trains nothing, and
    writes nothing under data/processed/models/.
    """
    from ingestion.metadata import write_metadata

    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.exists():
        return {"status": "pending", "reason": f"unified dataset not found: {input_path}"}

    df = pd.read_csv(input_path)
    try:
        matrix = build_feature_matrix(df)
    except DataUnavailableError as exc:
        return {"status": "blocked", "reason": str(exc)}

    usable, classification = supervised_matrix(matrix)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = usable.copy()
    written["date"] = written["date"].dt.strftime("%Y-%m-%d")
    written.to_csv(output_path, index=False)

    meta_path = Path(str(output_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": "mumbai_climate_daily_2023_2024_features",
        "purpose": (
            "Supervised feature matrix for a next-day (T+1) rainfall baseline over the "
            "real 2023-2024 Greater Mumbai daily dataset. Built for inspection; NOT wired "
            "into ml.pipeline.run(), and no model has been trained from it."
        ),
        "timing_contract": {
            "row_date": "T — the last day whose observations are known",
            "features": "may use T and earlier only (T-1 .. T-7)",
            "target": f"{TARGET_COL} = rainfall(T+1) — the only value taken from the future",
        },
        "source_dataset": str(input_path),
        "rows_before_null_handling": int(len(matrix)),
        "rows_after_structural_null_removal": int(len(usable)),
        "structural_nulls": {
            "n_rows_removed": classification["n_structural"],
            "reason": (
                f"first {MAX_LOOKBACK} row(s) cannot form a {MAX_LOOKBACK}-day lag/rolling "
                "window, and the final row has no T+1 observation to serve as its target — "
                "an arithmetic consequence of the framing, not missing data"
            ),
        },
        "genuine_source_gaps": {
            "n_rows_excluded": classification["n_genuine_gap"],
            "dates": classification["genuine_gaps"],
            "handling": (
                "excluded from the supervised matrix and reported here by date and variable; "
                "never interpolated, forward-filled, or back-filled"
            ),
        },
        "feature_groups": {
            "current_day_observations": list(SOURCE_COLUMNS),
            "lags": [f"{LAG_PREFIXES[s]}_lag_{k}" for s in SOURCE_COLUMNS for k in LAGS],
            "rainfall_rolling": (
                [f"rainfall_rolling_sum_{w}" for w in ROLLING_WINDOWS]
                + [f"rainfall_rolling_mean_{w}" for w in ROLLING_WINDOWS]
            ),
            "calendar": ["month", "day_of_year", "sin_day_of_year", "cos_day_of_year"],
        },
        "rolling_window_convention": (
            "TRAILING / right-aligned, ending at and including T (pandas default); "
            "min_periods == window so warm-up windows are NaN rather than short. "
            "center=True is never used — it would leak future values."
        ),
        "cyclical_encoding_convention": (
            "sin/cos of 2*pi*day_of_year/period, where period is the row's own year length "
            "(365, or 366 in a leap year). A fixed 365 would map 2024-12-31 (day 366) onto "
            "the same phase as day 1. No prior project convention existed; this establishes one."
        ),
        "temperature_provenance_note": (
            "temperature_lag_* features derive from maximum_temperature_c — IMD's daily "
            "MAXIMUM temperature — NOT a daily mean and NOT ERA5-Land's 2m temperature "
            "series (data/processed/timeseries/temperature.csv, separate and unmodified). "
            "The short column prefix is naming shorthand, not a claim about the measurement."
        ),
        "leakage_controls": (
            "all lags use shift(k>=1); rolling windows are trailing; calendar features derive "
            "from the row's own date T; the target is the only shift(-1). Enforced by a "
            "regression test that perturbs a future value and asserts every earlier feature "
            "row is byte-identical (ml/tests/test_feature_matrix.py)."
        ),
        "column_order": all_columns(),
        "n_features": len(feature_columns()),
        "date_range": [
            written["date"].iloc[0] if len(written) else None,
            written["date"].iloc[-1] if len(written) else None,
        ],
    })

    return {
        "status": "prepared",
        "output": str(output_path),
        "metadata_path": str(meta_path),
        "rows_before_null_handling": int(len(matrix)),
        "rows_after_structural_null_removal": int(len(usable)),
        "n_structural_rows_removed": classification["n_structural"],
        "n_genuine_gap_rows_excluded": classification["n_genuine_gap"],
        "genuine_gaps": classification["genuine_gaps"],
        "date_range": [
            written["date"].iloc[0] if len(written) else None,
            written["date"].iloc[-1] if len(written) else None,
        ],
        "n_features": len(feature_columns()),
        "columns": all_columns(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
