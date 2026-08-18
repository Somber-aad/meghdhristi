"""ERA5-Land (Copernicus CDS) — free humidity/temperature fallback.

`acquire()` below is the original single-shot generic-ingestion stub
(unchanged) — kept for `ingestion.cli era5_land_humidity` /
`ingestion.base.run_all()`, which have no notion of "which month."

The real, month-parameterized acquisition logic (Phase 4 historical
expansion) lives in the second half of this file and is driven by
`ingestion.historical`, not `ingestion.base`. `DATASET_ID` and the
request field names were verified live against the CDS catalogue/process
schema (not guessed) — see docs/DEVELOPMENT_LOG.md's historical
acquisition entry. Bbox/variable-name constants are intentionally
reused from `preparation.pipelines.prepare_era5_land_humidity` (single
source of truth) rather than re-declared, since docs/DATA_SOURCES.md
requires every additional month to use parameters "kept identical to
the three already acquired."
"""
import calendar
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from preparation.pipelines.prepare_era5_land_humidity import (
    NATIVE_GRID_RESOLUTION_DEG,
    REQUESTED_BBOX,
    REQUIRED_VARS,
    _validation_issues as _preparation_validation_issues,
)


def acquire(cfg: dict, raw_dir: Path) -> dict:
    auth_env_var = cfg.get("auth_env_var")
    api_key = os.environ.get(auth_env_var) if auth_env_var else None

    if not api_key:
        return {
            "status": "blocked",
            "local_path": None,
            "details": (
                f"AUTH_REQUIRED: set {auth_env_var} in .env. Free self-service "
                "account: https://cds.climate.copernicus.eu"
            ),
        }

    return {
        "status": "blocked",
        "local_path": None,
        "details": (
            "Credential present but ERA5-Land download logic is not yet "
            "implemented — requires the `cdsapi` package (not yet added, per "
            "the no-unused-dependencies rule) and verification against the live "
            "CDS API using a real key. Flag for follow-up once available."
        ),
    }


# ---------------------------------------------------------------------------
# Historical (month-parameterized) acquisition — real cdsapi request.
#
# Verified live (2026-08-14) against the CDS catalogue/process schema rather
# than guessed: collection id "reanalysis-era5-land" resolves to a dataset
# titled "ERA5-Land hourly data from 1950 to present" — an exact match for
# config/data_sources/era5_land_humidity.yaml's dataset_name. The process
# form's accepted request fields are exactly: variable, year, month, day,
# time, area, data_format, download_format.
# ---------------------------------------------------------------------------

DATASET_ID = "reanalysis-era5-land"

# Order matches REQUIRED_VARS = ("t2m", "d2m") from the preparation module —
# both confirmed present in the live process schema's `variable` enum. This
# remains the default for build_request()/validate_month_file() so every
# existing caller (and the current t2m+d2m humidity pathway) is unaffected.
CDS_VARIABLES = ["2m_temperature", "2m_dewpoint_temperature"]

# ---------------------------------------------------------------------------
# Historical RAW ACQUISITION variable set — deliberately broader than
# CDS_VARIABLES/REQUIRED_VARS above.
#
# CDS_VARIABLES/REQUIRED_VARS describe what the CURRENT humidity/temperature
# ML pathway consumes. HISTORICAL_ERA5_LAND_VARIABLES describes what the
# project's historical ERA5-Land RAW CORPUS is meant to hold — all 8
# variables already present in the 2006-2010 and 2012-2016 batches
# (confirmed by scripts/audit_era5_land.py / audit_era5_land_2006_2010.py),
# so future feature-selection work doesn't force a re-acquisition. Which
# subset of these 8 actually becomes an XGBoost/ML feature is a separate,
# later decision — this constant only governs what gets acquired and
# preserved on disk.
# ---------------------------------------------------------------------------
CANON_TO_SHORT = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "total_precipitation": "tp",
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "surface_pressure": "sp",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
}
SHORT_TO_CANON = {v: k for k, v in CANON_TO_SHORT.items()}
HISTORICAL_ERA5_LAND_VARIABLES = list(CANON_TO_SHORT)  # all 8, canonical CDS names

# CDS rejects a single request for all 8 variables at once — confirmed by
# the teammate-acquired era5_land_2012_2016 batch, whose sidecars record a
# "6+2 variable split" strategy for exactly this reason (see each month's
# request_metadata). Reused here as the canonical grouping so every new
# acquisition path splits the same way.
HISTORICAL_VARIABLES_GROUP_A = [
    "2m_temperature", "2m_dewpoint_temperature", "total_precipitation",
    "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "surface_pressure",
]
HISTORICAL_VARIABLES_GROUP_B = ["10m_u_component_of_wind", "10m_v_component_of_wind"]

# Units as actually returned by CDS for each short variable name (verified
# against the real files acquired by the 2012-2016/2006-2010 batches), used
# only by the generic (non-default) branch of validate_month_file() below —
# the original t2m/d2m-only validation path is untouched.
EXPECTED_UNITS_BY_SHORT = {
    "t2m": "K", "d2m": "K", "tp": "m",
    "swvl1": "m**3 m**-3", "swvl2": "m**3 m**-3",
    "sp": "Pa", "u10": "m s**-1", "v10": "m s**-1",
}

RAW_FILENAME_TEMPLATE = "era5_land_{year:04d}_{month:02d}.nc"


def raw_filename(year: int, month: int) -> str:
    return RAW_FILENAME_TEMPLATE.format(year=year, month=month)


def expected_hourly_count(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1] * 24


def build_request(year: int, month: int, variables: list = None) -> dict:
    """The exact CDS request for one calendar month — area/format identical
    to the three already-acquired months (docs/DATA_SOURCES.md's
    "Historical Expansion Plan" requires this for the months to stay
    combinable by `run_multi_month()`). `day`/`time` cover the real number
    of days in the requested month (leap-February aware) and all 24 hours.

    `variables` (canonical CDS names, e.g. HISTORICAL_ERA5_LAND_VARIABLES or
    a subset of it for a supplemental request) defaults to CDS_VARIABLES —
    every existing caller is unaffected unless it opts in.
    """
    n_days = calendar.monthrange(year, month)[1]
    return {
        "variable": list(variables) if variables else list(CDS_VARIABLES),
        "year": f"{year:04d}",
        "month": f"{month:02d}",
        "day": [f"{d:02d}" for d in range(1, n_days + 1)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [
            REQUESTED_BBOX["north"], REQUESTED_BBOX["west"],
            REQUESTED_BBOX["south"], REQUESTED_BBOX["east"],
        ],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def _generic_validation_issues(ds, expected_short_vars: list) -> list:
    """Variable-set-agnostic counterpart to
    `preparation.pipelines.prepare_era5_land_humidity._validation_issues`
    (which is hardcoded to REQUIRED_VARS=("t2m","d2m") and a "K" units
    check). Used only when `validate_month_file()` is asked to validate a
    request whose variables differ from the default t2m/d2m pair — e.g. a
    supplemental request for the other 6 historical-corpus variables, whose
    real CDS units are not all "K" (see EXPECTED_UNITS_BY_SHORT). Applies
    the same category of checks (presence/units, duplicate timestamps,
    internal hourly gaps, coordinate range), just parameterized.
    """
    issues = []
    for var in expected_short_vars:
        if var not in ds.data_vars:
            issues.append(f"expected variable '{var}' not found in dataset")
            continue
        units = ds[var].attrs.get("units")
        expected_units = EXPECTED_UNITS_BY_SHORT.get(var)
        if expected_units and units != expected_units:
            issues.append(f"unexpected units for {var}: {units!r} (expected {expected_units!r})")

    times = ds["valid_time"].values
    if len(times) != len(set(times)):
        issues.append("duplicate timestamps in valid_time")
    else:
        expected = pd.date_range(times.min(), times.max(), freq="h")
        if len(times) != len(expected):
            issues.append(
                f"gaps in hourly time series: {len(times)} timestamps present, "
                f"{len(expected)} expected for a continuous hourly record"
            )

    lat, lon = ds["latitude"].values, ds["longitude"].values
    if not ((-90 <= lat) & (lat <= 90)).all() or not ((-180 <= lon) & (lon <= 180)).all():
        issues.append("out-of-range latitude/longitude coordinates")

    return issues


def validate_month_file(path: Path, year: int, month: int, expected_vars: list = None) -> dict:
    """Validates a downloaded (or on-disk) monthly file actually belongs to
    `year`/`month` and is complete — never trusts the filename alone (an
    earlier real Feb/Mar 2024 filename/content mismatch is exactly why, see
    docs/DEVELOPMENT_LOG.md). Reuses the exact units/duplicate/gap/
    coordinate checks `preparation.pipelines.prepare_era5_land_humidity`
    already applies (`_validation_issues`), and adds the acquisition-time
    checks that module doesn't need: does the content's calendar month
    match what was requested, and does the returned grid cover the
    requested bbox. Returns {"valid": bool, "reason": str | None}.

    `expected_vars` (canonical CDS names actually requested, e.g. a subset
    of HISTORICAL_ERA5_LAND_VARIABLES) defaults to None, which preserves the
    exact original t2m/d2m-only validation path byte-for-byte. Passing an
    explicit list switches to `_generic_validation_issues()` for the
    presence/units check (needed because the shared humidity-pipeline
    validator hardcodes REQUIRED_VARS + a "K"-only units check) while
    keeping every other check identical.
    """
    expected_short = [CANON_TO_SHORT[v] for v in expected_vars] if expected_vars else list(REQUIRED_VARS)
    use_default_path = expected_short == list(REQUIRED_VARS)

    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return {"valid": False, "reason": "file missing or empty"}

    try:
        ds = xr.open_dataset(path)
    except Exception as exc:
        return {"valid": False, "reason": f"file is not readable as NetCDF: {exc}"}

    issues = []
    try:
        if use_default_path:
            issues.extend(_preparation_validation_issues(ds))
        else:
            issues.extend(_generic_validation_issues(ds, expected_short))

        if "valid_time" not in ds.variables and "valid_time" not in ds.coords:
            issues.append("expected coordinate 'valid_time' not found in dataset")
        else:
            times = pd.DatetimeIndex(ds["valid_time"].values)
            requested_period = pd.Period(f"{year:04d}-{month:02d}", freq="M")
            mismatched = times[times.to_period("M") != requested_period]
            if len(mismatched) > 0:
                issues.append(
                    f"{len(mismatched)} of {len(times)} timestamp(s) fall outside "
                    f"the requested {requested_period} (e.g. {mismatched[0]}) — "
                    "filename/content mismatch"
                )
            else:
                expected_count = expected_hourly_count(year, month)
                if len(times) != expected_count:
                    issues.append(
                        f"{len(times)} hourly timestamps present, {expected_count} "
                        f"expected for {requested_period} "
                        f"({calendar.monthrange(year, month)[1]} days x 24 hours)"
                    )

        if "latitude" in ds and "longitude" in ds:
            lat, lon = ds["latitude"].values, ds["longitude"].values
            covers = (
                len(lat) > 0 and len(lon) > 0
                and lat.max() >= REQUESTED_BBOX["south"] and lat.min() <= REQUESTED_BBOX["north"]
                and lon.max() >= REQUESTED_BBOX["west"] and lon.min() <= REQUESTED_BBOX["east"]
            )
            if not covers:
                issues.append(
                    f"returned grid ({lat.min() if len(lat) else 'n/a'}-{lat.max() if len(lat) else 'n/a'}N, "
                    f"{lon.min() if len(lon) else 'n/a'}-{lon.max() if len(lon) else 'n/a'}E) does not "
                    f"cover the requested bbox {REQUESTED_BBOX}"
                )
        else:
            issues.append("expected coordinates 'latitude'/'longitude' not found")

        for var in expected_short:
            if var in ds.data_vars and bool(np.isnan(ds[var].values).all()):
                issues.append(f"variable '{var}' contains no actual data (all NaN)")
    finally:
        ds.close()

    if issues:
        return {"valid": False, "reason": "; ".join(issues)}
    return {"valid": True, "reason": None}


def source_file_metadata(path: Path) -> dict:
    """Facts read directly from a validated file — mirrors the
    `source_file_metadata` block already established in
    data/raw/era5_land_humidity/era5_land_2024_01.json.
    """
    ds = xr.open_dataset(path)
    try:
        times = pd.DatetimeIndex(ds["valid_time"].values)
        lat, lon = ds["latitude"].values, ds["longitude"].values
        data_variables = {}
        for var in REQUIRED_VARS:
            if var in ds.data_vars:
                attrs = ds[var].attrs
                data_variables[var] = {
                    "long_name": attrs.get("long_name"),
                    "units": attrs.get("units"),
                    "GRIB_dataType": attrs.get("GRIB_dataType"),
                    "GRIB_typeOfLevel": attrs.get("GRIB_typeOfLevel"),
                }
        expected = pd.date_range(times.min(), times.max(), freq="h") if len(times) else times
        return {
            "_note": "Every field in this block was read directly from the downloaded NetCDF file itself.",
            "dimensions": {k: int(v) for k, v in ds.sizes.items()},
            "data_variables": data_variables,
            "latitude_values_deg": [float(v) for v in lat],
            "longitude_values_deg": [float(v) for v in lon],
            "spatial_resolution_deg": NATIVE_GRID_RESOLUTION_DEG,
            "actual_bounding_box": {
                "north": float(lat.max()), "south": float(lat.min()),
                "west": float(lon.min()), "east": float(lon.max()),
            } if len(lat) and len(lon) else None,
            "time_coverage_start": str(times.min()) if len(times) else None,
            "time_coverage_end": str(times.max()) if len(times) else None,
            "n_timestamps": int(len(times)),
            "n_unique_days": int(times.normalize().nunique()) if len(times) else 0,
            "temporal_frequency": "hourly",
            "duplicate_timestamps": int(len(times) - len(times.unique())),
            "gap_count": int(len(expected) - len(times)) if len(times) else None,
            "conventions": ds.attrs.get("Conventions") or ds.attrs.get("conventions"),
            "institution": ds.attrs.get("institution"),
            "file_size_bytes": path.stat().st_size,
        }
    finally:
        ds.close()
