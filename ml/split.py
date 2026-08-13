"""Chronological (time-aware) train/val/test split.

Climate time series are autocorrelated — a random split would leak
future information into training via adjacent/nearby days. Splits stay
strictly ordered: train is the oldest segment, val the middle, test the
most recent, with no shuffling.
"""
import pandas as pd

from ml.exceptions import DataUnavailableError


def chronological_split(frame: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15) -> tuple:
    if not (0 < train_frac < 1) or not (0 < val_frac < 1) or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must each be in (0, 1) and sum to < 1")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("frame must be sorted chronologically before splitting")

    n = len(frame)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    if train_end < 1 or val_end - train_end < 1 or n - val_end < 1:
        raise DataUnavailableError(
            f"{n} observations is not enough for a non-empty chronological "
            f"train/val/test split at train_frac={train_frac}, val_frac={val_frac}"
        )

    return frame.iloc[:train_end], frame.iloc[train_end:val_end], frame.iloc[val_end:]
