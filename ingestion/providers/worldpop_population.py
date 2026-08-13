"""Population exposure via WorldPop (free, no auth) — reachability/format
check only.

The full India raster is 500MB-1.8GB depending on variant; per the
project's data-scope rule (no blind large downloads), this verifies the
source is live and the file is genuinely a (Big)TIFF via an HTTP Range
request instead of downloading it.

CORRECTION (Phase 2): the server advertises `Accept-Ranges: bytes` but
does not actually serve partial content — it returns HTTP 200 with the
full body regardless of the Range header (confirmed with curl and with
rasterio/GDAL's vsicurl probe, which refuses the connection outright).
So this check only proves reachability + format, not that a windowed
remote read is possible — it isn't, for this server. A full download is
required to get real Mumbai-area pixels; that has not been done pending
an explicit size/bandwidth decision. See docs/DATA_SOURCES.md.
"""
import urllib.request
from pathlib import Path

from ingestion.exceptions import SourceUnreachableError
from ingestion.validation import validate_tiff_signature


def acquire(cfg: dict, raw_dir: Path) -> dict:
    url = cfg["request"]["base_url"]

    request = urllib.request.Request(url, headers={"Range": "bytes=0-15"})
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            head = resp.read(16)
    except Exception as exc:
        raise SourceUnreachableError(f"Could not reach WorldPop: {exc}") from exc

    validate_tiff_signature(head)

    out_dir = raw_dir / cfg["output"]["raw_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    note_path = out_dir / "SOURCE_VERIFIED_NOT_DOWNLOADED.txt"
    note_path.write_text(
        "Full raster intentionally not downloaded (500MB-1.8GB; see the "
        "project's data-scope rule against blind large downloads in "
        "docs/DATA_SOURCES.md). Reachability and (Big)TIFF signature confirmed "
        f"against:\n{url}\n\n"
        "NOTE (confirmed Phase 2): despite advertising 'Accept-Ranges: bytes', "
        "this server does not honor partial Range requests (always returns "
        "HTTP 200 with the full body) — rasterio/GDAL's vsicurl probe refuses "
        "the connection outright. A windowed remote clip-to-Mumbai read is NOT "
        "possible against this endpoint; only a full download would get real "
        "pixels, and that has not been done.\n",
        encoding="utf-8",
    )

    return {
        "status": "verified_only",
        "local_path": note_path,
        "crs": "EPSG:4326",
        "details": (
            "Source reachable, valid (Big)TIFF signature confirmed; full "
            "download NOT possible via windowed/range read (server doesn't "
            "honor Range requests despite advertising support) and has not "
            "been done as a full 500MB-1.8GB download either."
        ),
    }
