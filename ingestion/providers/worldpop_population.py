"""Population exposure via WorldPop (free, no auth).

The full India raster is 500MB-1.8GB depending on variant. `acquire()`
below is the original Phase 1/2 reachability/format check only (verifies
the source is live and the file is genuinely a (Big)TIFF via an HTTP
Range request instead of downloading it) — kept unchanged so it remains
usable as a cheap connectivity probe.

CORRECTION (Phase 2): the server advertises `Accept-Ranges: bytes` but
does not actually serve partial content — it returns HTTP 200 with the
full body regardless of the Range header (confirmed with curl and with
rasterio/GDAL's vsicurl probe, which refuses the connection outright).
So this check only proves reachability + format, not that a windowed
remote read is possible — it isn't, for this server. A full download is
required to get real Mumbai-area pixels.

`download_full_raster()` (new) performs that full download, per the
explicit size/bandwidth decision recorded when this acquisition task was
scoped. Since the server never returns 206 Partial Content (verified
above), a byte-range resume of a partial file is not possible against
this endpoint — "resumable" here means idempotent: a completed, size-
verified download is never re-fetched, and any partial/interrupted
attempt is restarted from zero rather than trusted.
"""
import urllib.request
from pathlib import Path

from ingestion.exceptions import SourceUnreachableError, ValidationError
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


def download_full_raster(cfg: dict, raw_dir: Path, chunk_size: int = 8 * 1024 * 1024) -> dict:
    """Download the full WorldPop raster to data/raw/worldpop_population/.

    Idempotent/resumable-safe rather than true byte-range resumable (the
    server does not honor Range requests — see module docstring):
    - if a prior download already completed and its size matches the
      server's advertised Content-Length, it is left in place and
      re-used, not re-fetched.
    - otherwise, download streams to a `.part` temp file and is only
      moved to the final path after both the byte count and TIFF
      signature are verified — a crash/interrupt mid-download leaves
      only the `.part` file, never a corrupt "final" raster.
    """
    url = cfg["request"]["base_url"]
    out_dir = raw_dir / cfg["output"]["raw_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "ind_ppp_2020_constrained.tif"
    part_path = out_dir / "ind_ppp_2020_constrained.tif.part"

    try:
        head_req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head_req, timeout=30) as resp:
            expected_size = int(resp.headers.get("Content-Length", 0))
    except Exception as exc:
        raise SourceUnreachableError(f"Could not reach WorldPop: {exc}") from exc

    if expected_size <= 0:
        raise ValidationError("WorldPop did not report a usable Content-Length")

    if final_path.exists() and final_path.stat().st_size == expected_size:
        with open(final_path, "rb") as f:
            validate_tiff_signature(f.read(16))
        return {
            "status": "downloaded",
            "local_path": final_path,
            "crs": "EPSG:4326",
            "details": (
                f"Already downloaded and size-verified ({expected_size} bytes); "
                "re-used without re-fetching."
            ),
        }

    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out:
            downloaded = 0
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
    except Exception as exc:
        raise SourceUnreachableError(f"Download failed: {exc}") from exc

    if downloaded != expected_size:
        raise ValidationError(
            f"Downloaded {downloaded} bytes, expected {expected_size} — "
            f"incomplete download left at {part_path} for inspection, not moved into place"
        )

    with open(part_path, "rb") as f:
        validate_tiff_signature(f.read(16))

    part_path.replace(final_path)

    return {
        "status": "downloaded",
        "local_path": final_path,
        "crs": "EPSG:4326",
        "details": f"Full raster downloaded and verified ({expected_size} bytes).",
    }
