"""Rainfall distribution profiling and training-readiness assessment.

Read-only analysis. Nothing here trains, writes, or acquires anything.

Exists because rainfall is not an ordinary regression target: in Greater
Mumbai it is a near-binary, monsoon-driven process where most days are
exactly zero and a handful carry >100mm. Two failure modes follow, and
both produce excellent-looking metrics from a worthless model:

  1. A window dominated by dry days makes MAE/RMSE meaningless — a
     constant "0.0mm" predictor scores near-perfectly, and any model
     ties it. The number is not wrong, it just measures nothing.
  2. A CHRONOLOGICAL split (required here — see ml/split.py) places the
     test window at the end of the record. Mumbai's year ends dry, so a
     calendar-aligned split of a single year lands the test window in
     November-December, which had zero wet days in real 2024 data.

So "enough observations" (ml.dataset.MIN_OBSERVATIONS) is necessary but
nowhere near sufficient for rainfall. `assess_training_readiness()` is
the extra gate: it checks that each split actually contains rain to
learn from and be judged on, and refuses rather than producing a
confident, meaningless score.
"""
import numpy as np
import pandas as pd

# A day counts as "wet" above the standard trace threshold. Below this,
# values are drizzle/measurement noise, not a rainfall event to forecast.
WET_DAY_THRESHOLD_MM = 0.1

# Minimum wet days a split needs to be meaningful. Rationale, not
# arbitrary: the TEST window must contain enough real rain events that
# error metrics measure rainfall skill rather than the model's ability
# to output zero (~20 wet days is roughly three weeks of events). The
# TRAIN window must contain at least one substantial monsoon period —
# Mumbai's 2024 monsoon alone carried >100 wet days, so 60 is a
# deliberately permissive floor, not a target.
MIN_WET_DAYS_TEST = 20
MIN_WET_DAYS_TRAIN = 60


def rainfall_distribution(series: pd.Series) -> dict:
    """Distribution summary for a daily rainfall series (mm).

    Reports the zero mass and the positive tail separately — a combined
    mean/median hides both, since the median of a Mumbai rainfall year
    is exactly 0.0mm while the wet-day mean is >20mm.
    """
    values = pd.Series(series).astype("float64")
    if values.empty:
        raise ValueError("cannot profile an empty rainfall series")

    wet = values[values > WET_DAY_THRESHOLD_MM]
    return {
        "n_days": int(len(values)),
        "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
        "n_wet_days": int(len(wet)),
        "n_dry_days": int(len(values) - len(wet)),
        "dry_day_fraction": round(float((len(values) - len(wet)) / len(values)), 4),
        "mean_mm": round(float(values.mean()), 4),
        "median_mm": round(float(values.median()), 4),
        "max_mm": round(float(values.max()), 4),
        "total_mm": round(float(values.sum()), 2),
        "wet_day_mean_mm": round(float(wet.mean()), 4) if len(wet) else None,
        "wet_day_median_mm": round(float(wet.median()), 4) if len(wet) else None,
        "quantiles_mm": {f"q{int(q * 100)}": round(float(values.quantile(q)), 4)
                         for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
        "skew_note": (
            "zero-inflated and right-skewed; the median is uninformative on its own. "
            "log1p is the first transformation to try if residuals end up dominated by "
            "extreme days — not applied by default, since raw mm keeps MAE/RMSE directly "
            "comparable with the naive persistence baseline in the same physical unit"
        ),
    }


def monthly_rainfall_summary(series: pd.Series) -> dict:
    """Per-month totals and wet-day counts — how the seasonal (monsoon
    vs. dry) structure is actually verified rather than assumed.
    """
    values = pd.Series(series).astype("float64")
    if not isinstance(values.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")

    grouped = values.groupby(values.index.to_period("M"))
    return {
        str(month): {
            "total_mm": round(float(group.sum()), 2),
            "n_wet_days": int((group > WET_DAY_THRESHOLD_MM).sum()),
            "max_mm": round(float(group.max()), 4),
        }
        for month, group in grouped
    }


def assess_training_readiness(series: pd.Series, train_frac: float = 0.7, val_frac: float = 0.15) -> dict:
    """Would a chronological split of this rainfall series yield a
    scientifically meaningful experiment?

    Applies the same proportions and ordering as ml.split.chronological_split
    so the verdict describes the split that would actually be trained on,
    then checks each window for real rain. Returns a verdict dict; never
    raises for a data-quality answer and never trains.
    """
    values = pd.Series(series).astype("float64")
    if not isinstance(values.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")

    n = len(values)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    if train_end < 1 or val_end - train_end < 1 or n - val_end < 1:
        return {
            "ready": False,
            "reason": f"{n} observations cannot form a non-empty chronological "
                      f"train/val/test split at train_frac={train_frac}, val_frac={val_frac}",
            "n_days": n,
        }

    splits = {
        "train": values.iloc[:train_end],
        "val": values.iloc[train_end:val_end],
        "test": values.iloc[val_end:],
    }
    split_report = {
        name: {
            "date_range": [str(part.index.min().date()), str(part.index.max().date())],
            "n_days": int(len(part)),
            "n_wet_days": int((part > WET_DAY_THRESHOLD_MM).sum()),
            "total_mm": round(float(part.sum()), 2),
            "max_mm": round(float(part.max()), 4),
        }
        for name, part in splits.items()
    }

    failures = []
    if split_report["test"]["n_wet_days"] < MIN_WET_DAYS_TEST:
        failures.append(
            f"test window {split_report['test']['date_range'][0]}..{split_report['test']['date_range'][1]} "
            f"has {split_report['test']['n_wet_days']} wet day(s), below the {MIN_WET_DAYS_TEST} needed for "
            "error metrics to measure rainfall skill rather than the ability to predict zero"
        )
    if split_report["train"]["n_wet_days"] < MIN_WET_DAYS_TRAIN:
        failures.append(
            f"train window {split_report['train']['date_range'][0]}..{split_report['train']['date_range'][1]} "
            f"has {split_report['train']['n_wet_days']} wet day(s), below the {MIN_WET_DAYS_TRAIN} needed to "
            "cover at least one substantial monsoon period"
        )

    return {
        "ready": not failures,
        "reason": "; ".join(failures) if failures else "each split contains enough real rain events",
        "n_days": n,
        "splits": split_report,
        "thresholds": {
            "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
            "min_wet_days_train": MIN_WET_DAYS_TRAIN,
            "min_wet_days_test": MIN_WET_DAYS_TEST,
        },
    }
