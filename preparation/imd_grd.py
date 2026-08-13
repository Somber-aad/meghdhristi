"""Generic reader for IMD's gridded .GRD binary format.

Format verified two independent ways (see docs/DATA_SOURCES.md, and the
inspection recorded for Maxtemp_MaxT_2024.GRD): Fortran unformatted,
direct-access records (FORM='UNFORMATTED', ACCESS='DIRECT',
RECL=n_lat*n_lon*4) — i.e. sequential (n_days, n_lat, n_lon) blocks of
little-endian float32 with NO header, footer, or per-record markers
(direct-access Fortran I/O does not add the 4-byte control words
sequential-access I/O would). Cross-checked against IMD's official
product page and against the real file's own geographic/statistical
structure (missing-value pattern and temperature gradient both match
real Indian geography under this exact layout).

Deliberately generic — not tied to any specific year, variable, or grid
size — so it's reusable for other IMD .GRD products (min temperature,
rainfall) once their own real files exist and their own specific
dimensions are verified the same way. Never guesses a layout: the
caller must supply verified n_days/n_lat/n_lon: mismatched file size is
treated as a fatal error, not silently reshaped.
"""
from pathlib import Path

import numpy as np


def read_grd(path: Path, n_days: int, n_lat: int, n_lon: int,
             missing_value: float = 99.9, dtype: str = "<f4") -> np.ndarray:
    """Returns an (n_days, n_lat, n_lon) array with `missing_value`
    cells converted to NaN. Raises ValueError if the file size doesn't
    exactly match the expected layout — never reshapes a guessed
    subset or pads/truncates.
    """
    itemsize = np.dtype(dtype).itemsize
    expected_bytes = n_days * n_lat * n_lon * itemsize
    actual_bytes = Path(path).stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path}: size {actual_bytes} bytes does not match the expected "
            f"{expected_bytes} bytes for {n_days} days x {n_lat}x{n_lon} grid "
            f"({dtype}) — refusing to guess a different layout"
        )

    flat = np.fromfile(path, dtype=dtype)
    arr = flat.reshape(n_days, n_lat, n_lon)
    return np.where(np.isclose(arr, missing_value), np.nan, arr)
