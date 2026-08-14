"""IMD 1.0deg gridded daily MAXIMUM temperature (.GRD) — per-year acquisition.

Real download mechanism discovered the same way as imd_rainfall.py: the
official product page's raw HTML has a plain, unauthenticated form

    <form name="rain" action="maxtemp.php" method="post">
      <select name="maxtemp">...<option value="2023">2023</option>...</select>

POSTing `maxtemp=<year>` to maxtemp.php returns that year's .GRD binary
directly (verified live, headers only: `Content-Disposition: attachment;
filename=Maxtemp/MaxT_2023.GRD`). No login, no API key. Uses stdlib
`urllib` per docs/DECISIONS.md, not `requests`.
"""
import calendar
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from preparation.imd_grd import read_grd
from preparation.pipelines.prepare_imd_max_temperature import DTYPE, MISSING_VALUE, N_LAT, N_LON

SOURCE_URL = "https://www.imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html"
FORM_URL = "https://www.imdpune.gov.in/cmpg/Griddata/maxtemp.php"
FORM_FIELD = "maxtemp"
RAW_FILENAME_TEMPLATE = "Maxtemp_MaxT_{year:04d}.GRD"
REQUEST_TIMEOUT_SECONDS = 60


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
    """Reuses preparation.imd_grd.read_grd's exact byte-size verification
    (raises rather than guesses a layout on mismatch) with the requested
    year's real day count (leap-year aware — never assumes 366), plus a
    basic "contains real data" check.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return {"valid": False, "reason": "file missing or empty"}

    n_days = 366 if calendar.isleap(year) else 365
    try:
        arr = read_grd(path, n_days, N_LAT, N_LON, MISSING_VALUE, DTYPE)
    except ValueError as exc:
        return {"valid": False, "reason": str(exc)}

    if bool(np.isnan(arr).all()):
        return {"valid": False, "reason": "file contains no actual data (all missing/NaN)"}
    return {"valid": True, "reason": None}
