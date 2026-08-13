"""Assembles a common multi-source daily feature table for Greater
Mumbai from the independently-processed rainfall/maximum_temperature/
humidity time series.

This is NOT a spatial grid. Each source variable already collapsed its
own native grid (IMD RF25 0.25deg for rainfall, IMD MaxT 1deg for
maximum_temperature, ERA5-Land 0.1deg for humidity) down to a single
Greater Mumbai AOI-representative daily value, independently, using
each grid's own resolution (preparation/pipelines/prepare_imd_rainfall.py,
prepare_imd_max_temperature.py, prepare_era5_land_humidity.py). This
module only aligns those three already-scalar daily series on a common
DATE index — it performs no further spatial processing and invents no
shared spatial grid.

The common ML dataset is an AOI-level daily time series assembled from
independently processed source grids. Native source resolutions are
preserved and no artificial spatial downscaling is performed.

Because humidity currently only covers January-March 2024 (ERA5-Land
acquisition is incomplete for the rest of the year, per docs/
DATA_SOURCES.md) while rainfall and maximum_temperature both cover the
full real 2024 year, the common (inner-join) date range is currently
bounded by humidity's coverage. This module does not fabricate,
forward-fill, or otherwise extend any series to broaden that overlap —
it only reports the dates genuinely present in all three sources.
"""
from pathlib import Path

import pandas as pd

from ingestion.metadata import write_metadata
from preparation.quality import detect_duplicate_timestamps
from preparation.temporal import contiguous_periods

TIMESERIES_DIR = Path("data/processed/timeseries")
OUT_DIR = Path("data/processed/timeseries")
OUTPUT_NAME = "mumbai_climate_daily_2024_q1.csv"

# column name -> (source variable, source csv path)
SOURCES = {
    "rainfall_mm": ("rainfall", TIMESERIES_DIR / "rainfall.csv"),
    "maximum_temperature_c": ("maximum_temperature", TIMESERIES_DIR / "maximum_temperature.csv"),
    "relative_humidity_pct": ("humidity", TIMESERIES_DIR / "humidity.csv"),
}


def _load_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    if "date" not in df.columns or "value" not in df.columns:
        raise ValueError(f"{path} does not match the dataset contract (expected 'date','value')")
    dupes = detect_duplicate_timestamps(df["date"].tolist())
    if dupes:
        raise ValueError(f"{path} has duplicate dates: {dupes[:5]}")
    df["date"] = pd.to_datetime(df["date"])
    return pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(df["date"]))


def run(out_dir: Path = OUT_DIR) -> dict:
    missing = [str(path) for _, path in SOURCES.values() if not path.exists()]
    if missing:
        return {"status": "pending", "reason": f"missing source file(s): {missing}"}

    try:
        series = {col: _load_series(path) for col, (_, path) in SOURCES.items()}
    except ValueError as exc:
        return {"status": "blocked", "reason": str(exc)}

    common_dates = set(next(iter(series.values())).index)
    for s in series.values():
        common_dates &= set(s.index)
    common_dates = sorted(common_dates)

    # What each variable contributes and what the intersection costs it.
    # A variable with far wider coverage than the common period is not an
    # error, but discarding months of real data must never be silent —
    # it is the signal for which variable to acquire next.
    coverage = {}
    for col, s in series.items():
        excluded = sorted(set(s.index) - set(common_dates))
        coverage[col] = {
            "own_date_range": [str(min(s.index).date()), str(max(s.index).date())],
            "own_n_days": len(s),
            "n_days_excluded_by_intersection": len(excluded),
            "periods_excluded_by_intersection": contiguous_periods(excluded),
        }

    # Every blocked result carries the coverage report: knowing which
    # variable held what is exactly the context needed to act on the
    # failure.
    def blocked(reason: str) -> dict:
        return {"status": "blocked", "reason": reason, "coverage_by_variable": coverage}

    if not common_dates:
        return blocked("no overlapping dates across rainfall/maximum_temperature/humidity")

    limiting = min(coverage, key=lambda c: coverage[c]["own_n_days"])

    df = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in common_dates]})
    for col, s in series.items():
        df[col] = [s.loc[d] for d in common_dates]

    if df["date"].duplicated().any():
        return blocked("duplicate dates in assembled common dataset")

    expected_n = (common_dates[-1] - common_dates[0]).days + 1
    if len(common_dates) != expected_n:
        return blocked(
            f"gap in common date range: {len(common_dates)} dates present, "
            f"{expected_n} expected from {common_dates[0].date()} to {common_dates[-1].date()}"
        )

    if df.isna().any().any():
        return blocked("NaN value(s) present in assembled common dataset")

    if (df["rainfall_mm"] < 0).any():
        return blocked("negative rainfall value(s) in assembled common dataset")

    if not df["relative_humidity_pct"].between(0, 100).all():
        return blocked("humidity value(s) outside the physical [0, 100]% range")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    df.to_csv(out_path, index=False)

    meta_path = Path(str(out_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": "mumbai_climate_daily_2024_q1",
        "columns": {
            "date": "ISO 8601 calendar date, one row per day, no gaps/duplicates",
            "rainfall_mm": "daily accumulated rainfall, mm (IMD RF25, 0.25deg native, AOI overlap-weighted mean of 4 cells)",
            "maximum_temperature_c": "daily maximum temperature, degC (IMD MaxT, 1.0deg native, single AOI-overlapping cell)",
            "relative_humidity_pct": "daily mean relative humidity, % (ERA5-Land, 0.1deg native, AOI overlap-weighted mean, derived from t2m/d2m)",
        },
        "assembly_note": (
            "The common ML dataset is an AOI-level daily time series assembled from "
            "independently processed source grids. Native source resolutions are "
            "preserved and no artificial spatial downscaling is performed."
        ),
        "source_native_resolutions_deg": {
            "rainfall": 0.25,
            "maximum_temperature": 1.0,
            "relative_humidity": 0.1,
        },
        "source_files": {col: str(path) for col, (_, path) in SOURCES.items()},
        "date_alignment_method": (
            "inner join (intersection) of the dates present in all three already-processed "
            "daily series; no forward-fill, interpolation, or fabrication of missing dates"
        ),
        "limiting_variable": limiting,
        "limiting_variable_note": (
            f"'{limiting}' has the fewest days of the three, so it currently bounds the common "
            "period. Computed from the data, not hardcoded — acquiring more of this variable is "
            "what widens the common ML dataset."
        ),
        "coverage_by_variable": coverage,
        "n_rows": len(df),
        "date_range": [str(common_dates[0].date()), str(common_dates[-1].date())],
        "value_ranges": {
            "rainfall_mm": [float(df["rainfall_mm"].min()), float(df["rainfall_mm"].max())],
            "maximum_temperature_c": [float(df["maximum_temperature_c"].min()), float(df["maximum_temperature_c"].max())],
            "relative_humidity_pct": [float(df["relative_humidity_pct"].min()), float(df["relative_humidity_pct"].max())],
        },
    })

    return {
        "status": "prepared",
        "output": str(out_path),
        "metadata_path": str(meta_path),
        "n_rows": len(df),
        "date_range": [str(common_dates[0].date()), str(common_dates[-1].date())],
        "limiting_variable": limiting,
        "coverage_by_variable": coverage,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
