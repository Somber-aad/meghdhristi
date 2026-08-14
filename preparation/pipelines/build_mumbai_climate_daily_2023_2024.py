"""Assembles the 2023-2024 common daily climate dataset for Greater Mumbai.

Same three already-AOI-collapsed sources as build_mumbai_climate_daily.py
(rainfall / maximum_temperature / relative humidity), and the same
"no further spatial processing, no invented shared grid" principle — but
with a deliberately DIFFERENT date-alignment rule.

`build_mumbai_climate_daily.py` (the Q1-2024 builder) inner-joins the
three series, which was right when humidity covered only 91 days: the
intersection was the honest common period. For the 2023-2024 ML dataset
the requirement is inverted — the expected calendar is known in advance
(2023-01-01 .. 2024-12-31, 731 days), and the dataset must show whether
each source actually covers it. So this module REINDEXES onto that
explicit calendar rather than intersecting: a date a source is missing
becomes a visible NaN instead of a silently dropped row.

That distinction matters for the ML step downstream: a row silently
absent from an inner join is indistinguishable from a date that never
existed, whereas a NaN is a reportable, auditable gap. Nothing here
fabricates, forward-fills, back-fills, or interpolates a missing value.
"""
from pathlib import Path

import pandas as pd

from ingestion.metadata import write_metadata
from preparation.quality import detect_duplicate_timestamps
from preparation.temporal import contiguous_periods

TIMESERIES_DIR = Path("data/processed/timeseries")
OUT_DIR = Path("data/processed/timeseries")
OUTPUT_NAME = "mumbai_climate_daily_2023_2024.csv"

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

# column name -> (source variable, source csv path)
SOURCES = {
    "rainfall_mm": ("rainfall", TIMESERIES_DIR / "rainfall.csv"),
    "maximum_temperature_c": ("maximum_temperature", TIMESERIES_DIR / "maximum_temperature.csv"),
    "relative_humidity_pct": ("humidity", TIMESERIES_DIR / "humidity.csv"),
}

COLUMN_ORDER = ["date", "rainfall_mm", "maximum_temperature_c", "relative_humidity_pct"]


def expected_calendar(start: str = START_DATE, end: str = END_DATE) -> pd.DatetimeIndex:
    """The explicit expected daily calendar. Built from the requested
    range itself (leap-year aware via pandas), never inferred from
    whatever the sources happen to contain — the point is to compare the
    sources AGAINST this, not to derive it from them.
    """
    return pd.date_range(start, end, freq="D")


def _load_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    if "date" not in df.columns or "value" not in df.columns:
        raise ValueError(f"{path} does not match the dataset contract (expected 'date','value')")
    dupes = detect_duplicate_timestamps(df["date"].tolist())
    if dupes:
        raise ValueError(f"{path} has duplicate dates: {dupes[:5]}")
    df["date"] = pd.to_datetime(df["date"])
    return pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(df["date"]))


def run(out_dir: Path = OUT_DIR, start: str = START_DATE, end: str = END_DATE,
        sources: dict = None) -> dict:
    sources = sources or SOURCES

    missing_files = [str(path) for _, path in sources.values() if not path.exists()]
    if missing_files:
        return {"status": "pending", "reason": f"missing source file(s): {missing_files}"}

    try:
        series = {col: _load_series(path) for col, (_, path) in sources.items()}
    except ValueError as exc:
        return {"status": "blocked", "reason": str(exc)}

    calendar = expected_calendar(start, end)

    # PART 3 — verify the expected calendar itself before joining anything.
    if calendar[0] != pd.Timestamp(start) or calendar[-1] != pd.Timestamp(end):
        return {"status": "blocked", "reason": f"constructed calendar does not span {start}..{end}"}
    if calendar.duplicated().any():
        return {"status": "blocked", "reason": "constructed calendar contains duplicate dates"}

    # Reindex onto the expected calendar: dates a source lacks become NaN
    # and stay visible; dates a source has OUTSIDE the range are reported
    # as excluded rather than silently discarded.
    df = pd.DataFrame({"date": calendar.strftime("%Y-%m-%d")})
    coverage = {}
    for col, s in series.items():
        s = s.sort_index()
        reindexed = s.reindex(calendar)
        df[col] = reindexed.to_numpy()

        own_dates = set(s.index)
        outside = sorted(own_dates - set(calendar))
        missing_in_range = [d for d in calendar if d not in own_dates]
        coverage[col] = {
            "own_date_range": [str(min(s.index).date()), str(max(s.index).date())],
            "own_n_days": int(len(s)),
            "n_days_present_in_expected_calendar": int(len(calendar) - len(missing_in_range)),
            "n_days_missing_from_expected_calendar": int(len(missing_in_range)),
            "periods_missing_from_expected_calendar": contiguous_periods(missing_in_range),
            "n_days_outside_expected_calendar": int(len(outside)),
            "periods_outside_expected_calendar": contiguous_periods(outside),
        }

    df = df[COLUMN_ORDER]

    # Structural integrity of the assembled table.
    if df["date"].duplicated().any():
        return {"status": "blocked", "reason": "duplicate dates in assembled dataset", "coverage_by_variable": coverage}
    if len(df) != len(calendar):
        return {"status": "blocked", "reason": f"assembled {len(df)} rows, expected {len(calendar)}",
                "coverage_by_variable": coverage}

    # Physical-plausibility checks apply only to values that EXIST — a NaN
    # is a reported gap, not a range violation.
    rain = df["rainfall_mm"].dropna()
    hum = df["relative_humidity_pct"].dropna()
    if (rain < 0).any():
        return {"status": "blocked", "reason": "negative rainfall value(s) in assembled dataset",
                "coverage_by_variable": coverage}
    if not hum.between(0, 100).all():
        return {"status": "blocked", "reason": "humidity value(s) outside the physical [0, 100]% range",
                "coverage_by_variable": coverage}

    missing_counts = {col: int(df[col].isna().sum()) for col in COLUMN_ORDER if col != "date"}
    incomplete_mask = df[[c for c in COLUMN_ORDER if c != "date"]].isna().any(axis=1)
    incomplete_dates = df.loc[incomplete_mask, "date"].tolist()

    # Which variables are missing on each incomplete date — the actionable
    # form of "there is a gap", so a reader knows what to re-acquire.
    missing_detail = {}
    for date in incomplete_dates:
        row = df.loc[df["date"] == date].iloc[0]
        missing_detail[date] = sorted(c for c in COLUMN_ORDER if c != "date" and pd.isna(row[c]))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    df.to_csv(out_path, index=False)

    stats = {}
    for col in COLUMN_ORDER:
        if col == "date":
            continue
        values = df[col].dropna()
        stats[col] = {
            "rows": int(len(df)),
            "present": int(len(values)),
            "missing": int(df[col].isna().sum()),
            "min": float(values.min()) if len(values) else None,
            "max": float(values.max()) if len(values) else None,
            "mean": float(values.mean()) if len(values) else None,
        }

    meta_path = Path(str(out_path) + ".meta.json")
    write_metadata(meta_path, {
        "dataset_id": "mumbai_climate_daily_2023_2024",
        "columns": {
            "date": "ISO 8601 calendar date, one row per day of the expected calendar, no gaps/duplicates",
            "rainfall_mm": "daily accumulated rainfall, mm (IMD RF25, 0.25deg native, AOI overlap-weighted mean of 4 cells)",
            "maximum_temperature_c": "daily maximum temperature, degC (IMD MaxT, 1.0deg native, single AOI-overlapping cell 19.5N/72.5E)",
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
        "source_files": {col: str(path) for col, (_, path) in sources.items()},
        "expected_calendar": {
            "start": start,
            "end": end,
            "n_days": int(len(calendar)),
            "note": "constructed explicitly from the requested range (leap-year aware), "
                    "never inferred from the sources — the sources are compared against it",
        },
        "date_alignment_method": (
            "REINDEX onto the explicit expected calendar (not an inner join): a date a source "
            "lacks is preserved as a visible NaN rather than dropped, so genuine source-data "
            "gaps remain auditable. No forward-fill, back-fill, interpolation, or fabrication. "
            "Deliberately different from build_mumbai_climate_daily.py's intersection rule — "
            "see this module's docstring."
        ),
        "coverage_by_variable": coverage,
        "n_rows": int(len(df)),
        "date_range": [str(calendar[0].date()), str(calendar[-1].date())],
        "n_complete_rows": int((~incomplete_mask).sum()),
        "n_incomplete_rows": int(incomplete_mask.sum()),
        "missing_values_by_column": missing_counts,
        "incomplete_dates": missing_detail,
        "value_statistics": stats,
    })

    return {
        "status": "prepared",
        "output": str(out_path),
        "metadata_path": str(meta_path),
        "n_rows": int(len(df)),
        "n_unique_dates": int(df["date"].nunique()),
        "date_range": [str(calendar[0].date()), str(calendar[-1].date())],
        "n_duplicate_dates": int(df["date"].duplicated().sum()),
        "n_complete_rows": int((~incomplete_mask).sum()),
        "n_incomplete_rows": int(incomplete_mask.sum()),
        "missing_values_by_column": missing_counts,
        "incomplete_dates": missing_detail,
        "value_statistics": stats,
        "coverage_by_variable": coverage,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
