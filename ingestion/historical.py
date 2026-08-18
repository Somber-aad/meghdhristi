"""Reusable, resumable historical acquisition orchestration.

Phase 4's immediate need is 21 ERA5-Land months (2023-01..2024-04..12)
plus 2 IMD years (rainfall/MaxT 2023), but this module is deliberately
date-range-driven rather than a one-off 23-file script: the same
`run_historical_acquisition(start, end)` call handles 2015-01..2026-12
without a code change (see docs/ROADMAP.md's "Historical Data Depth").

Reuses rather than redesigns the existing architecture:
- `ingestion.providers.era5_land_humidity` for the CDS request/validation
  (added alongside this module — see that file's docstring).
- `ingestion.providers.imd_rainfall` / `imd_max_temperature` for the
  discovered IMD form endpoints.
- `preparation.pipelines.prepare_era5_land_humidity.RAW_DIR` as the single
  raw-file location every IMD/ERA5-Land file already lives in.
- The existing `era5_land_<YYYY>_<MM>.nc` / `RF25_ind<YYYY>_rfp25.nc` /
  `Maxtemp_MaxT_<YYYY>.GRD` naming conventions, so files this module
  downloads are indistinguishable from — and immediately usable by —
  `preparation.pipelines.prepare_era5_land_humidity.discover_raw_files()`.

Concurrency is CDS-specific (`CDS_CONCURRENCY`, default 3) because CDS
requests are queued server-side jobs; IMD's per-year form download is a
single small HTTP POST, so IMD acquisition is sequential — introducing a
thread pool there would add complexity without a real bottleneck to fix.
"""
import calendar
import os
import time
import uuid
from pathlib import Path

import pandas as pd

from ingestion.metadata import write_metadata
from ingestion.providers import era5_land_humidity as era5
from ingestion.providers import imd_max_temperature as imd_maxt
from ingestion.providers import imd_rainfall as imd_rain
from preparation.pipelines.prepare_era5_land_humidity import RAW_DIR as DEFAULT_RAW_DIR
from preparation.pipelines.prepare_era5_land_humidity import sidecar_path as era5_sidecar_path

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 30


def month_range(start: str, end: str) -> list:
    """`(year, month)` tuples for every calendar month from `start` to
    `end` inclusive, both "YYYY-MM". The one place a date range is turned
    into concrete months — scales from 2023-01..2024-12 (21 months) to
    2015-01..2026-12 (144 months) by construction, no per-month code.
    """
    start_p = pd.Period(start, freq="M")
    end_p = pd.Period(end, freq="M")
    if end_p < start_p:
        raise ValueError(f"end {end!r} is before start {start!r}")
    return [(p.year, p.month) for p in pd.period_range(start_p, end_p, freq="M")]


def _fmt_month(year_month: tuple) -> str:
    year, month = year_month
    return f"{year:04d}-{month:02d}"


# ---------------------------------------------------------------------------
# CDS authentication (Part 2) — harmless, no data request submitted.
# ---------------------------------------------------------------------------

def check_cds_authentication(client=None) -> dict:
    """Verifies the CDS client can authenticate using the caller's
    %USERPROFILE%\\.cdsapirc, without submitting any data request.
    Never returns or logs the API key.
    """
    try:
        import cdsapi
        client = client or cdsapi.Client(quiet=True, progress=False)
        client.client.check_authentication()
        return {"ok": True, "reason": None}
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# ERA5-Land: discovery/classification + download-and-validate + concurrency.
# ---------------------------------------------------------------------------

def classify_era5_month(year: int, month: int, raw_dir: Path) -> dict:
    """VALID (file exists and its content genuinely matches the requested
    month) / MISSING (no file at the conventional path) / INVALID (a file
    exists but failed validation — e.g. filename/content mismatch, an
    incomplete download, or wrong spatial coverage).
    """
    path = Path(raw_dir) / era5.raw_filename(year, month)
    if not path.exists():
        return {"status": "missing", "reason": None}
    result = era5.validate_month_file(path, year, month)
    return {"status": "valid" if result["valid"] else "invalid", "reason": result["reason"]}


def variables_present_in_file(path: Path) -> set:
    """Canonical variable names (era5.HISTORICAL_ERA5_LAND_VARIABLES subset)
    actually found in an existing raw file — used to compute exactly which
    of the 8 historical-corpus variables a given month still needs, rather
    than treating a month as a single valid/missing unit.
    """
    import xarray as xr
    ds = xr.open_dataset(path, decode_timedelta=False)
    try:
        return {era5.SHORT_TO_CANON[v] for v in ds.data_vars if v in era5.SHORT_TO_CANON}
    finally:
        ds.close()


def discover_era5_status(start: str, end: str, raw_dir: Path = None) -> dict:
    raw_dir = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
    return {ym: classify_era5_month(ym[0], ym[1], raw_dir) for ym in month_range(start, end)}


def _dataset_description(variables: list) -> str:
    names = ", ".join(variables)
    return f"ERA5-Land hourly ({names})"


def _write_era5_month_sidecar(final_path: Path, year: int, month: int, request: dict, request_id,
                               variables: list = None, extra: dict = None) -> None:
    source_meta = era5.source_file_metadata(final_path)
    period = f"{year:04d}-{month:02d}"
    variables = variables or list(era5.CDS_VARIABLES)
    record = {
        "raw_filename": final_path.name,
        "metadata_json_created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "metadata_json_generated_by": "ingestion.historical (automated cdsapi acquisition)",
        "source_file_metadata": source_meta,
        "project_metadata": {
            "_note": "Curated by the project (config/data_sources/era5_land_humidity.yaml, docs/DATA_SOURCES.md), not read from the file.",
            "source_id": "era5_land_humidity",
            "provider": "ECMWF / Copernicus Climate Data Store (CDS)",
            "dataset": _dataset_description(variables),
            "source_type": "reanalysis",
            "variables": list(variables),
            "data_format": "NetCDF",
            "requested_bounding_box": request["area"],
            "acquisition_method": (
                f"Automated via ingestion.historical / cdsapi (collection_id={era5.DATASET_ID!r}) — "
                "a real CDS API request was submitted and downloaded, not a manual web-form download."
            ),
            "cds_request": request,
            "cds_request_id": request_id,
        },
        "year": year,
        "month": month,
        "filename_convention_period": period,
        "filename_content_match": True,
        "provenance_notes": (
            "Downloaded via the real cdsapi/ECMWF Data Stores API using the project's verified "
            "reanalysis-era5-land request schema. The request parameters and request ID above are "
            "real values returned by the CDS API for this download, not invented."
        ),
    }
    if extra:
        record.update(extra)
    write_metadata(era5_sidecar_path(final_path), record)


def download_and_validate_era5_month(year: int, month: int, raw_dir: Path, client,
                                      max_retries: int = DEFAULT_MAX_RETRIES,
                                      retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
                                      sleep_fn=time.sleep, variables: list = None) -> dict:
    """Downloads, validates, and atomically installs one month. Each call
    owns a unique temp filename and a unique final filename (its own
    year/month) — concurrent calls for different months can never collide.
    A month that fails validation after all retries is left un-downloaded
    (the previous file, if any, is untouched) and reported, never silently
    accepted.

    `variables` (canonical CDS names) defaults to era5.CDS_VARIABLES
    (t2m+d2m) — every existing caller is unaffected. Pass
    era5.HISTORICAL_ERA5_LAND_VARIABLES (or a subset) to request the
    broader historical-corpus set instead. This function always targets
    the conventional `era5.raw_filename(year, month)` path and refuses to
    run if that path is already occupied — see
    `download_and_validate_supplemental_variables()` for adding variables
    to a month that already has a file.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    final_path = raw_dir / era5.raw_filename(year, month)
    tmp_path = raw_dir / f".tmp_{era5.raw_filename(year, month)}.{uuid.uuid4().hex}.part"

    last_error = None
    for attempt in range(1, max_retries + 1):
        request = era5.build_request(year, month, variables=variables)
        try:
            remote = client.client.submit(era5.DATASET_ID, request)
            request_id = remote.request_id
            remote.download(str(tmp_path))

            validation = era5.validate_month_file(tmp_path, year, month, expected_vars=variables)
            if not validation["valid"]:
                last_error = validation["reason"]
                tmp_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    sleep_fn(retry_backoff_seconds * attempt)
                    continue
                return {"status": "invalid", "reason": last_error, "path": None}

            if final_path.exists():
                # Another process/call installed it while we were downloading.
                tmp_path.unlink(missing_ok=True)
                return {"status": "skipped", "path": str(final_path),
                        "reason": f"{final_path.name} appeared during download — not overwritten"}
            os.replace(tmp_path, final_path)
            _write_era5_month_sidecar(final_path, year, month, request, request_id, variables=variables)
            return {"status": "downloaded", "reason": None, "path": str(final_path), "request_id": request_id}

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_fn(retry_backoff_seconds * attempt)
                continue
            return {"status": "failed", "reason": last_error, "path": None}

    return {"status": "failed", "reason": last_error or "unknown error", "path": None}


def download_and_validate_supplemental_variables(year: int, month: int, raw_dir: Path, client,
                                                   missing_variables: list,
                                                   max_retries: int = DEFAULT_MAX_RETRIES,
                                                   retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
                                                   sleep_fn=time.sleep, existing_path: Path = None) -> dict:
    """Adds `missing_variables` (canonical CDS names) to a month that
    already has a valid raw file, WITHOUT ever overwriting the existing
    file until the merge is verified. The existing file's current
    variables are never re-requested or re-downloaded.

    `existing_path` defaults to the conventional flat
    `raw_dir/era5.raw_filename(year, month)` location. Pass it explicitly
    to supplement a file living in one of the nested historical-batch
    directories instead (e.g. era5_land_2001_2006/raw/2001/2001_01.nc,
    which is missing wind) — the merge happens IN PLACE at that path, so
    the file never moves and its existing 6 variables are preserved
    exactly, only the 2 missing ones are added.

    Flow: download only the missing variables to a throwaway temp file ->
    validate them -> open both datasets, merge in memory, write the
    merged result to a second temp file -> validate the merge covers
    every variable the original file had plus the new ones -> atomically
    replace the original. Any failure at any step leaves the original
    file untouched.
    """
    import xarray as xr

    raw_dir = Path(raw_dir)
    final_path = Path(existing_path) if existing_path is not None else raw_dir / era5.raw_filename(year, month)
    if not final_path.exists():
        return {"status": "failed", "reason": f"no existing file to supplement at {final_path}", "path": None}

    original_vars = variables_present_in_file(final_path)
    new_vars = [v for v in missing_variables if v not in original_vars]
    if not new_vars:
        return {"status": "skipped", "path": str(final_path),
                "reason": "requested variables already present in the existing file"}

    # Scratch files live next to final_path (not necessarily raw_dir, when
    # existing_path points into a nested batch dir) so the final os.replace
    # is a same-directory atomic rename.
    scratch_dir = final_path.parent
    dl_tmp_path = scratch_dir / f".tmp_supp_{era5.raw_filename(year, month)}.{uuid.uuid4().hex}.part"
    merge_tmp_path = scratch_dir / f".tmp_merged_{era5.raw_filename(year, month)}.{uuid.uuid4().hex}.part"

    last_error = None
    for attempt in range(1, max_retries + 1):
        request = era5.build_request(year, month, variables=new_vars)
        try:
            remote = client.client.submit(era5.DATASET_ID, request)
            request_id = remote.request_id
            remote.download(str(dl_tmp_path))

            validation = era5.validate_month_file(dl_tmp_path, year, month, expected_vars=new_vars)
            if not validation["valid"]:
                last_error = validation["reason"]
                dl_tmp_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    sleep_fn(retry_backoff_seconds * attempt)
                    continue
                return {"status": "invalid", "reason": last_error, "path": None}

            ds_existing = xr.open_dataset(final_path, decode_timedelta=False).load()
            ds_new = xr.open_dataset(dl_tmp_path, decode_timedelta=False).load()
            ds_existing.close()
            ds_new.close()
            dl_tmp_path.unlink(missing_ok=True)

            try:
                merged = xr.merge([ds_existing, ds_new], join="exact", combine_attrs="override")
            except Exception as exc:
                return {"status": "invalid", "path": None,
                        "reason": f"merge failed (coordinates/time likely mismatch between existing file and "
                                  f"new download): {type(exc).__name__}: {exc}"}

            merged.to_netcdf(merge_tmp_path)
            merged.close()

            merge_validation = era5.validate_month_file(
                merge_tmp_path, year, month,
                expected_vars=list(original_vars) + new_vars,
            )
            if not merge_validation["valid"]:
                merge_tmp_path.unlink(missing_ok=True)
                return {"status": "invalid", "path": None,
                        "reason": f"merged file failed validation, original left untouched: {merge_validation['reason']}"}

            os.replace(merge_tmp_path, final_path)
            _write_era5_month_sidecar(
                final_path, year, month, request, request_id,
                variables=sorted(set(original_vars) | set(new_vars)),
                extra={
                    "supplemental_acquisition": {
                        "supplemented_at": pd.Timestamp.now(tz="UTC").isoformat(),
                        "variables_already_present_before_this_run": sorted(original_vars),
                        "variables_added_this_run": sorted(new_vars),
                        "note": "Existing variables were not re-downloaded; only the listed new variables "
                                "were requested from CDS and merged into the pre-existing file.",
                    },
                },
            )
            return {"status": "downloaded", "reason": None, "path": str(final_path),
                    "request_id": request_id, "variables_added": sorted(new_vars)}

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            dl_tmp_path.unlink(missing_ok=True)
            merge_tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_fn(retry_backoff_seconds * attempt)
                continue
            return {"status": "failed", "reason": last_error, "path": None}

    return {"status": "failed", "reason": last_error or "unknown error", "path": None}


def run_era5_land_historical(start: str, end: str, raw_dir: Path = None, client=None,
                              concurrency: int = None, max_retries: int = DEFAULT_MAX_RETRIES,
                              retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS) -> dict:
    """Discovers what's actually missing/invalid for [start, end], then
    downloads only those months with `concurrency` workers at a time
    (default from CDS_CONCURRENCY, else 3 — deliberately not "as many as
    possible"; see docs/DECISIONS.md's no-blind-bulk-download precedent).
    Already-valid months (including the pre-existing real 2024-01..03
    files) are skipped, never re-requested.
    """
    import concurrent.futures as cf

    raw_dir = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
    if concurrency is None:
        concurrency = int(os.environ.get("CDS_CONCURRENCY", 3))
    concurrency = max(1, concurrency)

    months = month_range(start, end)
    status = {ym: classify_era5_month(ym[0], ym[1], raw_dir) for ym in months}

    already_valid = sorted(ym for ym, s in status.items() if s["status"] == "valid")
    to_download = sorted(ym for ym, s in status.items() if s["status"] in ("missing", "invalid"))

    results = {}
    if to_download:
        owned_client = client is None
        if owned_client:
            import cdsapi
            client = cdsapi.Client(quiet=True, progress=False)

        with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
            future_map = {
                pool.submit(
                    download_and_validate_era5_month, y, m, raw_dir, client,
                    max_retries, retry_backoff_seconds,
                ): (y, m)
                for (y, m) in to_download
            }
            for future in cf.as_completed(future_map):
                ym = future_map[future]
                try:
                    results[ym] = future.result()
                except Exception as exc:
                    results[ym] = {"status": "failed", "reason": f"unhandled exception: {exc}", "path": None}

    downloaded = sorted(ym for ym, r in results.items() if r["status"] == "downloaded")
    failed = {ym: r["reason"] for ym, r in results.items() if r["status"] == "failed"}
    still_invalid = {ym: r["reason"] for ym, r in results.items() if r["status"] == "invalid"}

    return {
        "requested": f"{start} -> {end}",
        "months_requested": len(months),
        "concurrency": concurrency,
        "already_valid": [_fmt_month(ym) for ym in already_valid],
        "missing_before": [_fmt_month(ym) for ym in to_download if status[ym]["status"] == "missing"],
        "invalid_before": {_fmt_month(ym): status[ym]["reason"] for ym in to_download if status[ym]["status"] == "invalid"},
        "downloaded": [_fmt_month(ym) for ym in downloaded],
        "failed": {_fmt_month(ym): reason for ym, reason in failed.items()},
        "still_invalid_after_retry": {_fmt_month(ym): reason for ym, reason in still_invalid.items()},
    }


# ---------------------------------------------------------------------------
# IMD: per-year discovery + sequential download-and-validate.
# ---------------------------------------------------------------------------

_IMD_SOURCES = {"imd_rainfall": imd_rain, "imd_max_temperature": imd_maxt}


def classify_imd_year(source_id: str, year: int, raw_dir: Path) -> dict:
    source = _IMD_SOURCES[source_id]
    path = Path(raw_dir) / source.raw_filename(year)
    if not path.exists():
        return {"status": "missing", "reason": None}
    result = source.validate_year_file(path, year)
    return {"status": "valid" if result["valid"] else "invalid", "reason": result["reason"]}


def _write_imd_year_sidecar(source_id: str, source, final_path: Path, year: int, http_info: dict) -> None:
    record = {
        "raw_filename": final_path.name,
        "metadata_json_created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "metadata_json_generated_by": "ingestion.historical (automated form-POST acquisition)",
        "source_file_metadata": {
            "_note": "Read from the real HTTP response at download time.",
            **http_info,
            "file_size_bytes": final_path.stat().st_size,
        },
        "project_metadata": {
            "source_id": source_id,
            "provider": "India Meteorological Department (IMD), Pune",
            "source_url": source.SOURCE_URL,
            "acquisition_method": (
                f"Automated: POST {{'{source.FORM_FIELD}': '{year}'}} to {source.FORM_URL} "
                "(real HTML form endpoint, discovered by inspecting the official product page's "
                "HTML — not a guessed URL). No login/API key required."
            ),
        },
        "year": year,
        "filename_content_match": True,
        "provenance_notes": (
            "No IMD-issued request/transaction ID is exposed by this endpoint; none is invented here. "
            "HTTP response facts above were read directly from the real download, never assumed."
        ),
    }
    write_metadata(Path(str(final_path) + ".json"), record)


def download_and_validate_imd_year(source_id: str, year: int, raw_dir: Path,
                                    max_retries: int = DEFAULT_MAX_RETRIES,
                                    retry_backoff_seconds: float = 10,
                                    sleep_fn=time.sleep) -> dict:
    source = _IMD_SOURCES[source_id]
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    final_path = raw_dir / source.raw_filename(year)
    tmp_path = raw_dir / f".tmp_{source.raw_filename(year)}.{uuid.uuid4().hex}.part"

    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            http_info = source.download_year(year, tmp_path)
            validation = source.validate_year_file(tmp_path, year)
            if not validation["valid"]:
                last_error = validation["reason"]
                tmp_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    sleep_fn(retry_backoff_seconds * attempt)
                    continue
                return {"status": "invalid", "reason": last_error, "path": None}

            os.replace(tmp_path, final_path)
            _write_imd_year_sidecar(source_id, source, final_path, year, http_info)
            return {"status": "downloaded", "reason": None, "path": str(final_path)}

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_fn(retry_backoff_seconds * attempt)
                continue
            return {"status": "failed", "reason": last_error, "path": None}

    return {"status": "failed", "reason": last_error or "unknown error", "path": None}


def run_imd_historical(years: list, raw_dir: Path = None,
                        max_retries: int = DEFAULT_MAX_RETRIES,
                        retry_backoff_seconds: float = 10) -> dict:
    raw_dir = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
    report = {}
    for source_id in _IMD_SOURCES:
        per_year = {}
        for year in sorted(set(years)):
            status = classify_imd_year(source_id, year, raw_dir)
            if status["status"] == "valid":
                per_year[str(year)] = {"status": "valid", "action": "skip", "reason": None}
                continue
            result = download_and_validate_imd_year(source_id, year, raw_dir, max_retries, retry_backoff_seconds)
            per_year[str(year)] = {
                "status": result["status"],
                "action": "downloaded" if result["status"] == "downloaded" else "none",
                "reason": result["reason"],
                "previously": status["status"],
            }
        report[source_id] = per_year
    return report


# ---------------------------------------------------------------------------
# Top-level entry point + CLI-facing report formatting.
# ---------------------------------------------------------------------------

def run_historical_acquisition(start: str, end: str, raw_dir: Path = None,
                                concurrency: int = None, imd_years: list = None,
                                max_retries: int = DEFAULT_MAX_RETRIES,
                                retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS) -> dict:
    report = {"requested": f"{start} -> {end}"}

    auth = check_cds_authentication()
    report["cds_auth"] = auth
    if auth["ok"]:
        report["era5_land"] = run_era5_land_historical(
            start, end, raw_dir=raw_dir, concurrency=concurrency,
            max_retries=max_retries, retry_backoff_seconds=retry_backoff_seconds,
        )
    else:
        report["era5_land"] = {"status": "aborted", "reason": f"CDS authentication check failed: {auth['reason']}"}

    years = imd_years if imd_years is not None else sorted({y for y, _m in month_range(start, end)})
    report["imd"] = run_imd_historical(years, raw_dir=raw_dir, max_retries=max_retries)

    return report


def print_historical_report(report: dict) -> None:
    era5_r = report.get("era5_land", {})
    print("ERA5-Land acquisition")
    print("-" * 22)
    print(f"Requested: {report['requested']}")
    if era5_r.get("status") == "aborted":
        print(f"ABORTED: {era5_r['reason']}")
    else:
        print(f"Already valid: {len(era5_r.get('already_valid', []))}")
        n_missing = len(era5_r.get("missing_before", [])) + len(era5_r.get("invalid_before", {}))
        print(f"Missing/invalid: {n_missing}")
        print(f"Downloaded: {len(era5_r.get('downloaded', []))}")
        print(f"Failed: {len(era5_r.get('failed', {}))}")
        print(f"Still invalid after retry: {len(era5_r.get('still_invalid_after_retry', {}))}")
        if era5_r.get("failed"):
            for ym, reason in era5_r["failed"].items():
                print(f"  FAILED {ym}: {reason}")
        if era5_r.get("still_invalid_after_retry"):
            for ym, reason in era5_r["still_invalid_after_retry"].items():
                print(f"  INVALID {ym}: {reason}")

    print()
    print("IMD acquisition")
    print("-" * 16)
    for source_id, per_year in report.get("imd", {}).items():
        for year, info in sorted(per_year.items()):
            print(f"{source_id} {year}: {info['status']} ({info['action']})" + (f" — {info['reason']}" if info.get("reason") else ""))
