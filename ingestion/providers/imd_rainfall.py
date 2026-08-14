"""IMD RF25 0.25x0.25deg daily gridded rainfall — per-year acquisition.

docs/DATA_SOURCES.md previously recorded IMD's per-year download URL as
"unconfirmed" — that was accurate for the earlier dev sandbox, which
could not reach imdpune.gov.in at all. On this machine the site IS
reachable, and reading the real product page's HTML (not just its
rendered text) found a plain, unauthenticated HTML form:

    <form name="RF25" action="RF25.php" method="post">
      <select name="RF25">...<option value="2023">2023</option>...</select>

POSTing `RF25=<year>` to RF25.php returns that year's NetCDF directly
(verified live, headers only: `Content-Disposition: attachment;
filename=RF25/ind2023_rfp25.nc`). No login, no API key. Uses stdlib
`urllib` per docs/DECISIONS.md, not `requests`.
"""
import calendar
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from preparation.pipelines.prepare_imd_rainfall import DATA_VAR, LAT_NAME, LON_NAME, UNIT

SOURCE_URL = "https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html"
FORM_URL = "https://www.imdpune.gov.in/cmpg/Griddata/RF25.php"
FORM_FIELD = "RF25"
RAW_FILENAME_TEMPLATE = "RF25_ind{year:04d}_rfp25.nc"
REQUEST_TIMEOUT_SECONDS = 180


def raw_filename(year: int) -> str:
    return RAW_FILENAME_TEMPLATE.format(year=year)


def download_year(year: int, target_path: Path) -> dict:
    """POSTs the year to the real IMD form endpoint and writes the raw
    response body to `target_path`. Returns the real (not invented) HTTP
    response facts for provenance.
    """
    data = urllib.parse.urlencode({FORM_FIELD: str(year)}).encode("ascii")
    request = urllib.request.Request(FORM_URL, data=data, method="POST")
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        body = response.read()
        http_status = response.status
        content_disposition = response.headers.get("Content-Disposition")
        content_type = response.headers.get("Content-Type")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(body)

    return {
        "url": FORM_URL,
        "http_status": http_status,
        "content_disposition": content_disposition,
        "content_type": content_type,
        "bytes_downloaded": len(body),
    }


def validate_year_file(path: Path, year: int) -> dict:
    """Reuses the exact structural rules preparation.pipelines.prepare_imd_rainfall
    already trusts for the 2024 file (variable name, units, coordinate
    ranges), plus acquisition-time checks: does the file's own TIME
    coordinate actually span the requested calendar year (leap-year aware,
    never assumes 365/366), and is there real (non-all-missing) data.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return {"valid": False, "reason": "file missing or empty"}

    try:
        ds = xr.open_dataset(path)
    except Exception as exc:
        return {"valid": False, "reason": f"file is not readable as NetCDF: {exc}"}

    issues = []
    try:
        if DATA_VAR not in ds.data_vars:
            issues.append(f"expected variable '{DATA_VAR}' not found")
        else:
            units = ds[DATA_VAR].attrs.get("units")
            if units != UNIT:
                issues.append(f"unexpected units for {DATA_VAR}: {units!r} (expected {UNIT!r})")

        if "TIME" not in ds.variables and "TIME" not in ds.coords:
            issues.append("expected coordinate 'TIME' not found")
        else:
            times = pd.DatetimeIndex(ds["TIME"].values)
            if len(times) != len(times.unique()):
                issues.append("duplicate timestamps in TIME")

            out_of_year = times[times.year != year]
            if len(out_of_year) > 0:
                issues.append(
                    f"{len(out_of_year)} of {len(times)} timestamp(s) fall outside "
                    f"calendar year {year} (e.g. {out_of_year[0]}) — filename/content mismatch"
                )
            else:
                expected_days = 366 if calendar.isleap(year) else 365
                if len(times) != expected_days:
                    issues.append(
                        f"{len(times)} daily records present, {expected_days} expected for {year}"
                    )
                elif len(times) and (times.min() != pd.Timestamp(year, 1, 1) or times.max() != pd.Timestamp(year, 12, 31)):
                    issues.append(
                        f"date range {times.min().date()}..{times.max().date()} does not span "
                        f"the full year {year}"
                    )

        if LAT_NAME in ds.coords and LON_NAME in ds.coords:
            lat, lon = ds[LAT_NAME].values, ds[LON_NAME].values
            if not ((-90 <= lat) & (lat <= 90)).all() or not ((-180 <= lon) & (lon <= 180)).all():
                issues.append("out-of-range latitude/longitude coordinates")
        else:
            issues.append(f"expected coordinates '{LAT_NAME}'/'{LON_NAME}' not found")

        if DATA_VAR in ds.data_vars and bool(np.isnan(ds[DATA_VAR].values).all()):
            issues.append(f"variable '{DATA_VAR}' contains no actual data (all NaN/missing)")
    finally:
        ds.close()

    if issues:
        return {"valid": False, "reason": "; ".join(issues)}
    return {"valid": True, "reason": None}
