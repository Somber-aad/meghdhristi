"""Processes the real ERA5-Land hourly 2m temperature/dewpoint NetCDF
(data/raw/era5_land_humidity/) into two daily AOI-level time series:
temperature (approved variable, real ERA5-Land fallback per
docs/DATA_SOURCES.md) and humidity (approved variable, derived).
Dewpoint itself is not an approved variable and is not published as its
own dataset — it's an intermediate only, used to derive humidity.

Grid: native ERA5-Land ~0.1deg (~11km) regular lat/lon, read via
xarray. The Greater Mumbai AOI (475 km^2) is small relative to a cell,
so no new ML grid is created here — the AOI value at each timestep is
an overlap-area-weighted mean of the native grid cells that actually
intersect the AOI polygon (preparation/netcdf_clip.py), excluding
ERA5-Land's ocean-masked (NaN) cells.
"""
import re
from pathlib import Path

import pandas as pd
import xarray as xr

from ingestion.metadata import write_metadata
from preparation.boundary import load_boundary
from preparation.netcdf_clip import aoi_weighted_mean, cell_overlap_weights, cell_validity
from preparation.temporal import align_to_daily
from preparation.units import kelvin_to_celsius, relative_humidity_from_dewpoint

RAW_DIR = Path("data/raw/era5_land_humidity")
RAW_PATH = RAW_DIR / "era5_land_2024_01.nc"
BOUNDARY_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")
OUT_DIR = Path("data/processed/timeseries")

# Discovery glob for monthly raw files. Filenames are used ONLY to find
# candidate files — never to determine a file's period or its ordering,
# both of which come from each file's own verified timestamps (an
# earlier filename/content mismatch on the Feb/Mar 2024 files is exactly
# why; see docs/DEVELOPMENT_LOG.md). Replaces a hardcoded 3-file list so
# the same pipeline scales to the eventual ~120-month history without
# edits per acquired month.
RAW_FILENAME_GLOB = "era5_land_*.nc"

# The pre-2023 historical batches (era5_land_<start>_<end>/raw/<year>/) were
# manually acquired into a nested layout instead of RAW_FILENAME_GLOB's flat
# one. Matches only a bare "<year>_<month>.nc" base file per month — "_partN"
# files are deliberately excluded here: they are incomplete/superseded
# fragments of a month already covered by its base file (confirmed by
# scripts/audit_era5_land.py / audit_era5_land_2006_2010.py), not additional
# distinct months, so including them would just hand run_multi_month() a
# duplicate to reject rather than a real file to combine.
NESTED_BATCH_GLOB = "era5_land_*_*/raw/*/*.nc"
NESTED_BASE_FILENAME_RE = re.compile(r"^\d{4}_\d{2}\.nc$")

REQUESTED_BBOX = {"north": 19.3, "south": 18.9, "west": 72.7, "east": 73.0}
NATIVE_GRID_RESOLUTION_DEG = 0.1
REQUIRED_VARS = ("t2m", "d2m")


def discover_raw_files(raw_dir: Path = RAW_DIR) -> list:
    """Every candidate monthly ERA5-Land NetCDF currently on disk — both the
    flat `era5_land_<YYYY>_<MM>.nc` files directly under `raw_dir` and the
    nested historical-batch layout's base monthly files (see
    NESTED_BATCH_GLOB). Naturally ignores `.json` sidecars, `test/` fixture
    files, and other datasets sharing the directory (RF25_*.nc,
    Maxtemp_*.GRD, ...) since none of those match either glob.

    Sorted by filename purely for stable, reproducible output — the
    actual chronological ordering is redone in `run_multi_month()` from
    each file's verified timestamps, never from these names. A month
    covered by more than one batch (e.g. 2006, present in both
    era5_land_2001_2006 and era5_land_2006_2010) is intentionally NOT
    deduplicated here — `run_multi_month()` already fails loudly on
    duplicate timestamps rather than silently picking one, which is the
    correct behavior until that overlap is resolved by acquisition, not
    by discovery.
    """
    if not raw_dir.exists():
        return []
    flat = raw_dir.glob(RAW_FILENAME_GLOB)
    nested = (p for p in raw_dir.glob(NESTED_BATCH_GLOB) if NESTED_BASE_FILENAME_RE.match(p.name))
    return sorted(set(flat) | set(nested))


def sidecar_path(raw_path: Path) -> Path:
    """The per-raw-file metadata sidecar (`<name>.json`) written at
    acquisition time — one per raw file, recording source-vs-project
    provenance (see docs/DEVELOPMENT_LOG.md). Association is by exact
    stem, so a sidecar can never drift onto the wrong month's file.
    """
    return raw_path.with_suffix(".json")


def missing_months(covered: list) -> list:
    """Calendar months absent from `covered` between its own earliest and
    latest month, as 'YYYY-MM' strings.

    Reports gaps WITHIN the observed span only — it cannot know how far
    back a not-yet-acquired history is meant to reach, and inventing an
    expected start would be fabricating a requirement the data can't
    support. Absence is reported, never filled.
    """
    if not covered:
        return []
    periods = sorted({pd.Period(m, freq="M") for m in covered})
    expected = pd.period_range(periods[0], periods[-1], freq="M")
    return [str(p) for p in expected if p not in set(periods)]


def _validation_issues(ds: xr.Dataset) -> list:
    """Returns a list of problem descriptions (empty if none). Mirrors
    preparation/boundary.py's validate_geometries() shape: detection
    only, caller decides what to do (here: report `blocked`, never
    silently repair).
    """
    issues = []

    for var in REQUIRED_VARS:
        if var not in ds.data_vars:
            issues.append(f"expected variable '{var}' not found in dataset")
            continue
        units = ds[var].attrs.get("units")
        if units != "K":
            issues.append(f"unexpected units for {var}: {units!r} (expected 'K')")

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


def _load_and_clip(raw_path: Path, boundary_path: Path) -> dict:
    """Validates and AOI-clips one raw file. Returns either
    `{"status": "ok", "t2m_hourly_c": ..., "d2m_hourly_c": ..., "weights": ..., "validity": ...}`
    or a `pending`/`blocked` status dict — the caller decides what to do
    with a non-`ok` status (single-file `run()` returns it as-is; multi-
    month `run_multi_month()` tags it with the offending filename).
    """
    if not raw_path.exists():
        return {"status": "pending", "reason": f"raw input not found: {raw_path}"}
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    ds = xr.open_dataset(raw_path)
    try:
        issues = _validation_issues(ds)
        if issues:
            return {"status": "blocked", "reason": f"validation failed: {'; '.join(issues)}"}

        boundary = load_boundary(boundary_path)
        aoi_polygon = boundary.union_all()

        weights = cell_overlap_weights(
            ds["latitude"].values, ds["longitude"].values, aoi_polygon,
            NATIVE_GRID_RESOLUTION_DEG, NATIVE_GRID_RESOLUTION_DEG,
        )
        if not weights:
            return {"status": "blocked", "reason": "no ERA5-Land grid cell overlaps the Greater Mumbai AOI"}

        t2m_hourly_k = aoi_weighted_mean(ds["t2m"], weights)
        d2m_hourly_k = aoi_weighted_mean(ds["d2m"], weights)
        validity = cell_validity(ds["t2m"], weights)
    finally:
        ds.close()

    return {
        "status": "ok",
        "t2m_hourly_c": kelvin_to_celsius(t2m_hourly_k),
        "d2m_hourly_c": kelvin_to_celsius(d2m_hourly_k),
        "weights": weights,
        "validity": validity,
    }


def run(raw_path: Path = RAW_PATH, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR) -> dict:
    result = _load_and_clip(raw_path, boundary_path)
    if result["status"] != "ok":
        return result

    provenance_extra = {"raw_input_path": str(raw_path)}
    return _finalize_and_write(
        result["t2m_hourly_c"], result["d2m_hourly_c"], result["weights"], result["validity"],
        boundary_path, out_dir, provenance_extra,
    )


def run_multi_month(raw_paths: list = None, boundary_path: Path = BOUNDARY_PATH, out_dir: Path = OUT_DIR,
                     raw_dir: Path = RAW_DIR) -> dict:
    """Combines multiple monthly ERA5-Land raw files into one continuous
    AOI-level hourly series before daily aggregation, rather than
    processing each month in isolation. Each file is validated and
    clipped independently (same checks as `run()`); the files are then
    ordered by their own verified first timestamp (not filename or
    argument order, which are not trusted), and the combined hourly
    index is checked for duplicate timestamps and gaps at the month
    boundaries — a real gap/overlap blocks the whole run rather than
    silently producing a spliced series. Writes to the same
    `temperature.csv`/`humidity.csv` the ml/ dataset contract reads, so
    more real months directly extend the trainable dataset.
    """
    raw_paths = list(raw_paths) if raw_paths else discover_raw_files(raw_dir)
    if not raw_paths:
        return {
            "status": "pending",
            "reason": f"no ERA5-Land raw files matching {RAW_FILENAME_GLOB!r} found in {raw_dir}",
        }
    if not boundary_path.exists():
        return {"status": "pending", "reason": f"canonical AOI not found: {boundary_path}"}

    per_file = []
    for raw_path in raw_paths:
        result = _load_and_clip(raw_path, boundary_path)
        if result["status"] != "ok":
            if result["status"] == "blocked":
                result = {**result, "reason": f"{raw_path.name}: {result['reason']}"}
            else:
                result = {**result, "reason": f"{raw_path.name}: {result.get('reason', '')}"}
            return result
        per_file.append((raw_path, result))

    # Order by each file's own verified first timestamp — never assume
    # filename or argument order reflects chronology.
    per_file.sort(key=lambda item: item[1]["t2m_hourly_c"].index.min())

    first_weights = per_file[0][1]["weights"]
    first_validity = per_file[0][1]["validity"]
    for raw_path, result in per_file[1:]:
        if set(result["weights"].keys()) != set(first_weights.keys()):
            return {
                "status": "blocked",
                "reason": f"{raw_path.name}: AOI-overlapping grid cells differ from "
                          f"{per_file[0][0].name} — months are not on a consistent grid",
            }

    t2m_hourly_c = pd.concat([r["t2m_hourly_c"] for _, r in per_file]).sort_index()
    d2m_hourly_c = pd.concat([r["d2m_hourly_c"] for _, r in per_file]).sort_index()

    dupes = t2m_hourly_c.index[t2m_hourly_c.index.duplicated()]
    if len(dupes) > 0:
        return {
            "status": "blocked",
            "reason": f"duplicate timestamps across combined months (e.g. {list(dupes[:3])}) — "
                      "months overlap, refusing to silently pick one",
        }

    # Each file's period comes from its own verified timestamps, never
    # its filename. A month absent from the middle of the acquired span
    # is reported as that specific missing month — at ~120 months a bare
    # hour-count mismatch would be undiagnosable — and never filled.
    covered_months = sorted({str(p) for _, r in per_file
                             for p in r["t2m_hourly_c"].index.to_period("M").unique()})
    absent = missing_months(covered_months)
    if absent:
        return {
            "status": "blocked",
            "reason": f"missing month(s) within the acquired span {covered_months[0]}..{covered_months[-1]}: "
                      f"{absent} — not fabricated or interpolated; acquire the missing month(s) "
                      "(see docs/DATA_SOURCES.md) and re-run",
            "months_covered": covered_months,
            "months_missing": absent,
        }

    expected = pd.date_range(t2m_hourly_c.index.min(), t2m_hourly_c.index.max(), freq="h")
    if len(t2m_hourly_c) != len(expected):
        return {
            "status": "blocked",
            "reason": f"gap(s) in combined hourly series: {len(t2m_hourly_c)} timestamps present, "
                      f"{len(expected)} expected for continuous hourly coverage from "
                      f"{t2m_hourly_c.index.min()} to {t2m_hourly_c.index.max()} "
                      "(all calendar months present, so this is a within-month gap)",
            "months_covered": covered_months,
        }

    sidecars = {p.name: (str(sidecar_path(p)) if sidecar_path(p).exists() else None) for p, _ in per_file}
    provenance_extra = {
        "raw_input_paths": [str(p) for p, _ in per_file],
        "source_months": covered_months,
        "n_source_months": len(covered_months),
        "raw_file_metadata_sidecars": sidecars,
        "raw_files_without_metadata_sidecar": sorted(n for n, s in sidecars.items() if s is None),
        "combined_months_verification": (
            f"{len(per_file)} files discovered, ordered by verified first timestamp (not filename), "
            "concatenated, and checked for duplicate timestamps, absent calendar months, and "
            "hourly gaps across month boundaries — none found"
        ),
    }
    return _finalize_and_write(t2m_hourly_c, d2m_hourly_c, first_weights, first_validity, boundary_path, out_dir, provenance_extra)


def _finalize_and_write(t2m_hourly_c: pd.Series, d2m_hourly_c: pd.Series, weights: dict, validity: dict,
                         boundary_path: Path, out_dir: Path, provenance_extra: dict) -> dict:
    t2m_daily_c = align_to_daily(t2m_hourly_c, method="mean")
    d2m_daily_c = align_to_daily(d2m_hourly_c, method="mean")

    if not t2m_daily_c.index.equals(d2m_daily_c.index):
        # An internal invariant, not a data-quality issue: both series
        # are resampled from the same hourly valid_time index, so this
        # would indicate a bug, not bad input — fail loudly.
        raise AssertionError("temperature and dewpoint daily series are not aligned on the same dates")

    humidity_daily = pd.Series(
        [relative_humidity_from_dewpoint(t, d) for t, d in zip(t2m_daily_c, d2m_daily_c)],
        index=t2m_daily_c.index, name="humidity",
    )

    if humidity_daily.isna().any() or not humidity_daily.between(0, 100).all():
        return {
            "status": "blocked",
            "reason": "derived humidity failed validation (NaN or outside the physical [0, 100]% range) — "
                      "not written; check t2m/d2m plausibility upstream",
        }

    out_dir.mkdir(parents=True, exist_ok=True)

    provenance_common = {
        "source": "ECMWF / Copernicus Climate Data Store (CDS) — ERA5-Land hourly",
        "requested_bbox": REQUESTED_BBOX,
        "native_grid_resolution_deg": NATIVE_GRID_RESOLUTION_DEG,
        "aoi_clip_method": (
            "overlap-area-weighted mean of native ERA5-Land grid cells intersecting "
            "the Greater Mumbai boundary; ocean-masked (NaN) cells excluded and "
            "remaining weights renormalized"
        ),
        "aoi_cells_considered": {
            f"{lat},{lon}": {
                "geometric_overlap_fraction": round(w, 4),
                "fraction_of_timesteps_with_data": round(validity[(lat, lon)], 4),
            }
            for (lat, lon), w in weights.items()
        },
        "aoi_cells_note": (
            "cells with fraction_of_timesteps_with_data == 0.0 are ERA5-Land's "
            "ocean-masked (NaN) points — excluded from every timestep's mean, "
            "with the remaining land cells' weights renormalized; see "
            "preparation.netcdf_clip.aoi_weighted_mean"
        ),
        "boundary_path": str(boundary_path),
        **provenance_extra,
    }

    temperature_path = out_dir / "temperature.csv"
    _write_series_csv(t2m_daily_c, temperature_path)
    write_metadata(Path(str(temperature_path) + ".meta.json"), {
        "dataset_id": "temperature",
        "variable": "temperature",
        "unit_of_measure": "degC",
        "transformations": [
            "hourly t2m (K), AOI-weighted mean over native ERA5-Land grid cells intersecting Greater Mumbai",
            "converted K -> degC",
            "aggregated hourly -> daily mean",
        ],
        **provenance_common,
        "n_days": len(t2m_daily_c),
        "date_range": [str(t2m_daily_c.index.min().date()), str(t2m_daily_c.index.max().date())],
    })

    humidity_path = out_dir / "humidity.csv"
    _write_series_csv(humidity_daily, humidity_path)
    write_metadata(Path(str(humidity_path) + ".meta.json"), {
        "dataset_id": "humidity",
        "variable": "humidity",
        "unit_of_measure": "percent (relative humidity)",
        "transformations": [
            "hourly t2m/d2m (K), AOI-weighted mean over native ERA5-Land grid cells intersecting Greater Mumbai",
            "converted K -> degC",
            "aggregated hourly -> daily mean (t2m, d2m separately)",
            "derived daily RH via Magnus-Tetens (preparation.units.relative_humidity_from_dewpoint)",
        ],
        **provenance_common,
        "n_days": len(humidity_daily),
        "date_range": [str(humidity_daily.index.min().date()), str(humidity_daily.index.max().date())],
    })

    return {
        "status": "prepared",
        "outputs": {"temperature": str(temperature_path), "humidity": str(humidity_path)},
        "n_days": len(humidity_daily),
        "date_range": [str(humidity_daily.index.min().date()), str(humidity_daily.index.max().date())],
    }


def _write_series_csv(series: pd.Series, path: Path) -> None:
    pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()}).to_csv(path, index=False)


if __name__ == "__main__":
    import json

    print(json.dumps(run_multi_month(), indent=2, default=str))
