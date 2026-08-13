"""Generic, source-agnostic data-quality checks.

Detection only, per Phase 2 scope — no automatic "fixing" beyond what a
caller explicitly chooses to do with the results. Unusual values are
flagged, not removed (extreme rainfall may be a real event, not an
error).
"""
import numpy as np


def missing_value_report(array, nodata=None) -> dict:
    arr = np.asarray(array, dtype="float64")
    total = arr.size
    missing_mask = np.isnan(arr)
    if nodata is not None:
        missing_mask = missing_mask | np.isclose(arr, nodata)
    missing = int(missing_mask.sum())
    return {
        "total_cells": int(total),
        "missing_cells": missing,
        "missing_pct": round(100 * missing / total, 3) if total else None,
    }


def detect_duplicate_timestamps(timestamps) -> list:
    seen = set()
    dupes = []
    for t in timestamps:
        if t in seen:
            dupes.append(t)
        seen.add(t)
    return dupes


def flag_outliers_iqr(values, k: float = 1.5):
    """Boolean mask of values outside k*IQR. Flags 'unusual' — caller
    decides whether that means invalid; this function never removes data.
    """
    arr = np.asarray(values, dtype="float64")
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=bool)
    q1, q3 = np.percentile(valid, [25, 75])
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return (arr < lower) | (arr > upper)


def invalid_coordinates(lon, lat) -> list:
    bad = []
    for i, (x, y) in enumerate(zip(lon, lat)):
        if x is None or y is None or not (-180 <= x <= 180) or not (-90 <= y <= 90):
            bad.append(i)
    return bad
